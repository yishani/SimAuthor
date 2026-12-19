"""The scientific blueprint and the first simulator, S(0).

Saved parts are reused, so a retry only redoes what failed.
"""

import json
import os
from datetime import datetime
from pathlib import Path

from .prompts import render
from .runner import extract_code, looks_like_program, run_program

# The paper's blueprint ablation (Appendix I): the condition and signal, nothing else.
STUB_BLUEPRINT = ("Generate synthetic {signal} signals for the clinical condition {condition}. Aim to produce "
                  "realistic samples that resemble reference recordings of this condition. Improve the simulator "
                  "iteratively.\n")

# Added to every evaluator's contract so a program can be re-pointed and re-sized later
# (by `simauthor generate`). Not part of the paper's prompts.
_HANDLES = ("\n- Define the output folder once as a top-level constant `OUTPUT_DIR = \"...\"` and the number of "
            "records as a top-level constant `N_SAMPLES = ...`.")


def contract(evaluator, output_dir: str, num_samples: int) -> str:
    """The output contract shown to the model: the evaluator's text plus SimAuthor's two handles."""
    return evaluator.contract.format(output_dir=output_dir.rstrip("/\\"), num_samples=num_samples) + _HANDLES


def initialize(out_dir: str, condition: str, evaluator, client, *, num_samples: int = 100,
               blueprint_text: str = None, no_blueprint: bool = False, web_search: bool = False,
               tries: int = 3, trace=None) -> str:
    """Write scientific_blueprint.md and script_000.py to *out_dir*; return the blueprint.

    Whatever already exists there is reused, so calling it again after a
    failure only redoes what failed. S(0) gets up to *tries* model calls.
    """
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    bp_path, root_path, gen_dir = out / "scientific_blueprint.md", out / "script_000.py", str(out / "generated")
    log = trace.log if trace else (lambda **_: None)

    if bp_path.is_file():
        blueprint = bp_path.read_text()
    elif blueprint_text or no_blueprint:
        blueprint = blueprint_text or STUB_BLUEPRINT.format(signal=evaluator.signal, condition=condition)
    else:
        print("  Writing the scientific blueprint...")
        prompt = render("blueprint.md", condition_name=condition, signal_modality=evaluator.signal,
                        modality_specification=evaluator.knowledge or f"Describe the properties of {evaluator.signal} "
                        "signals that distinguish this condition.")
        blueprint = client.generate(prompt, temperature=0.2, max_tokens=16384, web_search=web_search)
        log(agent="initialization", step="blueprint", prompt=prompt, response=blueprint)
        if len(blueprint) < 1500:
            print(f"  Warning: the blueprint is short ({len(blueprint)} characters); it may be incomplete.")
    bp_path.write_text(blueprint)

    if root_path.is_file():
        return blueprint
    prompt = render("root.md", condition_name=condition, signal_modality=evaluator.signal, num_samples=num_samples,
                    modality_specification=contract(evaluator, gen_dir, num_samples))
    for attempt in range(1, tries + 1):
        print(f"  Writing the first simulator S(0) (try {attempt}/{tries})...")
        reply = client.generate(prompt, temperature=0.3, max_tokens=65536, web_search=web_search)
        log(agent="initialization", step="root", attempt=attempt, prompt=prompt, response=reply)
        code = extract_code(reply)
        if not looks_like_program(code):
            print("  The reply contained no complete Python program.")
            continue
        tmp = out / f"failed_script_000_try{attempt}.py"
        tmp.write_text(code)
        run = run_program(str(tmp), gen_dir, num_samples, evaluator.file_ext)
        if run.ok:
            os.replace(tmp, root_path)
            (out / "initialization_config.json").write_text(json.dumps({
                "condition_name": condition, "signal": evaluator.signal, "evaluator": evaluator.name,
                "num_samples": num_samples, "model_name": client.model_name, "root_tries": attempt,
                "blueprint_mode": "file" if blueprint_text else "stub" if no_blueprint else "generated",
                "created_at": datetime.now().isoformat()}, indent=2))
            return blueprint
        print(f"  {run.error.splitlines()[0]} Kept for inspection: {tmp.name}")
    raise RuntimeError(f"S(0) did not work in {tries} tries; the programs are kept in {out}.")
