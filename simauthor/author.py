"""The authoring loop: select a program, revise it, run it, score it, keep it.

Everything is saved in the run folder, so a run can stop and resume at any time.
"""

import json
import math
import os
import shutil
import time
import zlib
from datetime import datetime

from . import tree
from .initialize import contract, initialize
from .library import MechanismLibrary, extract
from .llm import ProviderError
from .prompts import render
from .evaluator import InvalidOutput
from .runner import candidate_path, extract_code, looks_like_program, next_candidate_index, run_program
from .tree import save_json

_STATS = ("requested_authoring_attempts", "completed_authoring_attempts", "resumed_completed_attempts",
          "valid_evaluated_candidates", "invalid_code_attempts", "script_execution_failures",
          "output_contract_violations", "invalid_signal_attempts")


class TraceLogger:
    """Appends one JSON line per event (model calls include the prompt and the reply)."""

    def __init__(self, path: str):
        self.path = path

    def log(self, **entry) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps({"timestamp": datetime.now().isoformat(), **entry}, default=str) + "\n")


class Authoring:
    def __init__(self, run_dir: str, condition: str, blueprint: str, evaluator, ref_dir: str, client, *,
                 num_samples: int = 100, c_puct: float = 0.25, min_delta: float = 0.02, web_search: bool = False):
        self.run_dir = os.path.abspath(run_dir)
        self.condition, self.blueprint, self.ev, self.ref_dir = condition, blueprint, evaluator, ref_dir
        self.client, self.num_samples, self.c_puct = client, num_samples, c_puct
        self.min_delta, self.web_search = min_delta, web_search

        self.cand_dir = os.path.join(self.run_dir, "candidates")
        self.gen_dir = os.path.join(self.run_dir, "generated")
        self.tree_path = os.path.join(self.run_dir, "tree.json")
        self.stats_path = os.path.join(self.run_dir, "run_stats.json")
        for d in (self.cand_dir, self.gen_dir, os.path.join(self.run_dir, "logs")):
            os.makedirs(d, exist_ok=True)
        self.trace = TraceLogger(os.path.join(self.run_dir, "logs", f"trace_{datetime.now():%Y%m%d_%H%M%S}.jsonl"))
        self.library = MechanismLibrary(os.path.join(self.run_dir, "mechanism_library.json"), island=evaluator.name)
        self.contract = contract(evaluator, self.gen_dir, num_samples)
        self.stats = dict.fromkeys(_STATS, 0)
        if os.path.exists(self.stats_path):
            old = json.load(open(self.stats_path))
            self.stats.update({k: old[k] for k in _STATS if isinstance(old.get(k), int)})
        self.nodes, meta = tree.load(self.tree_path)
        if self.nodes and meta.get("num_samples", num_samples) != num_samples:
            raise RuntimeError(f"{self.run_dir} was run with num_samples={meta['num_samples']}; "
                               f"it cannot continue with {num_samples}.")

    # ── the loop ─────────────────────────────────────────────────────────

    def run(self, total_attempts: int) -> dict:
        """Continue until the run has *total_attempts* attempts in all. Ctrl-C stops safely."""
        self.stats["requested_authoring_attempts"] = total_attempts
        if not self.nodes:
            self._start()
        done = self.stats["completed_authoring_attempts"]
        self.stats["resumed_completed_attempts"] = done
        if done:
            print(f"  Continuing from attempt {done + 1} to {total_attempts}.")
        durations = []
        while self.stats["completed_authoring_attempts"] < total_attempts:
            i = self.stats["completed_authoring_attempts"]
            eta = ""
            if durations:
                left = sum(durations) / len(durations) * (total_attempts - i)
                eta = f" · ~{left / 60:.0f} min left" if left >= 90 else f" · ~{left:.0f} s left"
            print(f"\n--- Authoring attempt {i + 1}/{total_attempts}{eta} ---")
            t0 = time.time()
            self._counted = False
            self._attempt(i)
            self._count()
            durations.append(time.time() - t0)
        b = tree.best(self.nodes)
        return {"attempts": self.stats["completed_authoring_attempts"], "best_score": b["score"],
                "best_script": candidate_path(self.cand_dir, b["script_idx"]), "nodes": len(self.nodes)}

    def _count(self) -> None:
        """Record one finished attempt (once), and save the counters."""
        if not self._counted:
            self._counted = True
            self.stats["completed_authoring_attempts"] += 1
            save_json(self.stats_path, self.stats)

    def _fail(self, key: str, message: str) -> None:
        self.stats[key] += 1
        self.trace.log(agent="orchestrator", step="discarded", reason=key, message=message)
        print(f"  {message}")

    # ── S(0) ─────────────────────────────────────────────────────────────

    def _start(self) -> None:
        script = candidate_path(self.cand_dir, 0)
        print(f"  Evaluating S(0): {script}")
        fb, err = self._run_and_score(script)
        if fb is None:
            raise RuntimeError(f"S(0) failed: {err}")
        self.nodes = [tree.root(fb.score, fb.report)]
        self._figure(self.nodes[0])
        self._save_tree()
        self.trace.log(agent="orchestrator", step="cold_start", child_idx=0, score=fb.score)
        print(f"  S(0) score = {fb.score:.4f}")

    # ── one attempt ──────────────────────────────────────────────────────

    def _attempt(self, i: int) -> None:
        parent = tree.select(self.nodes, self.c_puct)
        parent_code = open(candidate_path(self.cand_dir, parent["script_idx"])).read()
        print(f"  Parent: script_{parent['script_idx']:03d}.py  score={parent['score']:.4f}  visits={parent['visits']}")

        code = self._revise(parent, parent_code, i)
        if not looks_like_program(code):
            return self._fail("invalid_code_attempts", "The reply contained no complete Python program.")

        idx = next_candidate_index(self.cand_dir)
        path = candidate_path(self.cand_dir, idx)
        with open(path, "w") as f:
            f.write(code)
        print(f"  Saved: candidates/script_{idx:03d}.py ({len(code)} chars)")
        fb, err = self._run_and_score(path)
        if fb is None:
            return self._fail(err[0], err[1])

        delta = fb.score - parent["score"]
        print(f"  score={fb.score:.4f}  delta={delta:+.4f}")
        child = tree.add_child(self.nodes, parent, idx, fb.score, fb.report)
        self.stats["valid_evaluated_candidates"] += 1
        self._figure(child)
        self._save_tree()
        self._count()
        self.trace.log(agent="orchestrator", step="iteration", iteration=i, parent_idx=parent["script_idx"],
                       child_idx=idx, score=fb.score, delta=delta)

        if delta >= self.min_delta:
            print(f"  Naming the improvement (delta={delta:.4f})...")
            try:
                m = extract(parent_code, code, delta, idx, self.client, self.trace)
            except ProviderError as e:
                print(f"  Skipped: {e}")
                m = None
            if m:
                self.library.add(m)
                print(f"  Mechanism added: {m.name}")

    def _revise(self, parent: dict, parent_code: str, i: int) -> str:
        """One model call: the revised program, or '' if the reply had none."""
        png = parent.get("visual_feedback_path") or ""
        send_image = bool(png and os.path.exists(png) and self.client.supports_images)
        prompt = render("refine.md",
                        condition_name=self.condition, signal_modality=self.ev.signal, blueprint=self.blueprint,
                        parent_idx=parent["script_idx"], parent_code=parent_code,
                        feedback_report=parent.get("report", ""),
                        modality_specification=self.contract, mechanism_context=self.library.prompt_section())
        if send_image:
            prompt += ("\n\n## VISUAL EVIDENCE\nThe attached figure shows representative real reference samples and "
                       "samples produced by the current simulator. Use this visual evidence together with the "
                       "scientific blueprint and the quantitative discrepancy report when diagnosing the simulator. "
                       "Do not optimize solely for visual resemblance.\n")
        print(f"  Revising with {self.client.model_name} ({len(prompt):,} chars)...")
        reply = self.client.generate(prompt, temperature=0.3, max_tokens=65536,
                                     images=[png] if send_image else None, web_search=self.web_search)
        self.trace.log(agent="refiner", step="refine", iteration=i, parent_idx=parent["script_idx"],
                       prompt=prompt, response=reply, image=png if send_image else "")
        return extract_code(reply)

    def _run_and_score(self, script: str):
        """Run *script* and score its outputs: (Feedback, None) or (None, (stats_key, message))."""
        run = run_program(script, self.gen_dir, self.num_samples, self.ev.file_ext)
        if not run.ok:
            key = "script_execution_failures" if run.error.startswith("The program failed") \
                else "output_contract_violations"
            return None, (key, run.error + " Discarded.")
        try:
            fb = self.ev.analyze(self.ref_dir, self.gen_dir)
        except InvalidOutput as e:
            return None, ("invalid_signal_attempts", f"The outputs could not be evaluated: {e}. Discarded.")
        valid = fb.metadata.get("n_valid_generated", run.count)
        if not isinstance(fb.score, (int, float)) or not math.isfinite(fb.score) or valid < 3:
            return None, ("invalid_signal_attempts", f"The outputs could not be scored ({fb.summary}). Discarded.")
        fb.score = float(fb.score)
        return fb, None

    def _figure(self, node: dict) -> None:
        if not self.client.supports_images:      # the model could not see it
            return
        vis = os.path.join(self.run_dir, "visual")
        os.makedirs(vis, exist_ok=True)
        png = os.path.join(vis, f"node_{node['script_idx']:03d}.png")
        seed = zlib.crc32(os.path.basename(self.run_dir).encode()) + node["script_idx"]
        try:
            if self.ev.figure(self.ref_dir, self.gen_dir, png, seed):
                node["visual_feedback_path"] = png
        except Exception as e:
            print(f"  (figure skipped: {e})")

    def _save_tree(self) -> None:
        tree.save(self.tree_path, self.nodes, {
            "condition": self.condition, "signal_modality": self.ev.signal, "island": self.ev.name,
            "num_samples": self.num_samples, "report_mode": "full", "select_mode": "puct",
            "search_algorithm": tree.ALGORITHM})


def author(out: str, condition: str, ref_dir: str, evaluator, client, attempts: int = 20, *,
           num_samples: int = 100, blueprint_text: str = None, no_blueprint: bool = False,
           c_puct: float = 0.25, min_delta: float = 0.02, web_search: bool = False) -> dict:
    """The authoring `simauthor run` performs: blueprint and S(0) in out/initialization, the search in out/run.

    Calling it again continues where it stopped (the run's own settings must stay the same). Unlike the
    CLI it writes no run_config.json, so `simauthor run --resume` cannot continue it, and token use stays
    in client.usage.

        from simauthor import author, create_client, load_evaluator
        author("runs/as", "Aortic stenosis", "my_wavs/", load_evaluator("audio"), create_client("deepseek-v4-pro"))
    """
    init_dir, run_dir = os.path.join(out, "initialization"), os.path.join(out, "run")
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    trace = TraceLogger(os.path.join(run_dir, "logs", "initialization.jsonl"))
    blueprint = initialize(init_dir, condition, evaluator, client, num_samples=num_samples,
                           blueprint_text=blueprint_text, no_blueprint=no_blueprint, web_search=web_search,
                           trace=trace)
    root = candidate_path(os.path.join(run_dir, "candidates"), 0)
    if not os.path.exists(root):
        os.makedirs(os.path.dirname(root), exist_ok=True)
        shutil.copy(os.path.join(init_dir, "script_000.py"), root)
    return Authoring(run_dir, condition, blueprint, evaluator, ref_dir, client, num_samples=num_samples,
                  c_puct=c_puct, min_delta=min_delta, web_search=web_search).run(attempts)
