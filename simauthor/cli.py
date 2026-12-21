"""The `simauthor` command: run, generate, check and evaluate.

Every command takes --evaluator FILE.py to use your own evaluator.
"""

import argparse
import json
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

from .llm import DEFAULT_MODEL

QUICK, FULL = 20, 100          # attempts: a first look / the paper's budget


# ── shared helpers ───────────────────────────────────────────────────────

def _evaluator(path):
    from .evaluator import load_evaluator
    try:
        return load_evaluator(path)
    except (OSError, ValueError) as e:
        sys.exit(f"--evaluator {path}: {e}")


def _references(ev, ref) -> None:
    if not Path(ref).is_dir():
        sys.exit(f"--ref {ref}: no such folder.")
    n = len(ev.files(ref))
    if n < 3:
        sys.exit(f"--ref {ref}: found {n} {ev.file_ext} files; at least 3 are needed (20 or more work better).")


def _client(model):
    from .llm import MissingAPIKeyError, create_client
    try:
        return create_client(model)
    except MissingAPIKeyError as e:
        sys.exit(str(e))
    except ImportError as e:
        sys.exit(f"{e}\n  The model backends are an optional extra: pip install \"simauthor[llm]\"")


def _usage(client, run_dir: Path) -> None:
    u = client.usage
    if not u["calls"]:
        return
    path = run_dir / "usage.json"
    total = json.loads(path.read_text()) if path.is_file() else {}
    for k in u:
        total[k] = total.get(k, 0) + u[k]
    total["model"] = client.model_name
    path.write_text(json.dumps(total, indent=2))
    print(f"  Model use this session: {u['calls']} calls, {u['input_tokens']:,} input + {u['output_tokens']:,} "
          f"output tokens, {u['seconds'] / 60:.1f} min waiting on the model.\n"
          f"  Run total in {path}; multiply by your provider's prices for the cost.")


def _best_script(run_dir: Path) -> Path:
    from . import tree
    from .runner import candidate_path
    nodes, _ = tree.load(str(run_dir / "tree.json"))
    if not nodes:
        sys.exit(f"{run_dir}: no evaluated programs yet.")
    b = tree.best(nodes)
    print(f"Best program of {run_dir.parent}: script_{b['script_idx']:03d}.py (score {b['score']:.4f})")
    return Path(candidate_path(str(run_dir / "candidates"), b["script_idx"]))


# ── run ──────────────────────────────────────────────────────────────────

# Settings stored in run/run_config.json; `--resume` reads them back.
_KEEP = ("condition", "ref", "evaluator", "model", "num_samples", "blueprint", "no_blueprint", "c_puct",
         "min_delta", "web_search")


def cmd_run(args):
    from .llm import ProviderError
    from .author import author

    if args.resume:
        out = Path(args.resume)
        cfg_path = out / "run" / "run_config.json"
        if not cfg_path.is_file():
            sys.exit(f"--resume {out}: no run there ({cfg_path} is missing).")
        cfg = json.loads(cfg_path.read_text())
        for k in _KEEP:
            if k == "model" and args.model:
                continue                                   # a run may continue with another model
            setattr(args, k, cfg.get(k, getattr(args, k)))
        if args.iterations is None and not args.quick:
            args.iterations = cfg.get("iterations", FULL)
    else:
        missing = [f"--{k}" for k in ("condition", "ref", "evaluator", "out") if not getattr(args, k)]
        if missing:
            sys.exit(f"simauthor run needs {', '.join(missing)} (or --resume DIR to continue a run).")
        out = Path(args.out)
        if (out / "run" / "run_config.json").is_file():
            sys.exit(f"{out} already holds a run. Continue it with: simauthor run --resume {shlex.quote(str(out))} "
                     f"--iterations N   (or choose a new --out)")
    if args.blueprint and args.no_blueprint:
        sys.exit("Give --blueprint FILE or --no-blueprint, not both.")
    if args.blueprint and not Path(args.blueprint).is_file():
        sys.exit(f"--blueprint {args.blueprint}: no such file.")
    args.model = args.model or DEFAULT_MODEL
    args.iterations = args.iterations or (QUICK if args.quick else FULL)
    ev = _evaluator(args.evaluator)
    _references(ev, args.ref)
    try:                                                    # are the reference recordings readable?
        ev.analyze(args.ref, args.ref)
    except Exception as e:
        sys.exit(f"--ref {args.ref}: the evaluator cannot use these recordings: {e}")
    client = _client(args.model)                            # fail now if the key is missing
    run_dir = out / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {k: getattr(args, k) for k in _KEEP}
    cfg.update(ref=str(Path(args.ref).resolve()), iterations=args.iterations,
               evaluator=str(Path(args.evaluator).resolve()) if args.evaluator.endswith(".py") else args.evaluator,
               blueprint=str(Path(args.blueprint).resolve()) if args.blueprint else None)
    (run_dir / "run_config.json").write_text(json.dumps(cfg, indent=2))

    print(f"SimAuthor: {args.condition!r}, {ev.signal} ({ev.name} evaluator, {len(ev.files(args.ref))} reference "
          f"recordings), up to {args.iterations} attempts with {args.model}.\n"
          f"  Each attempt is one model call, one program run and one evaluation. Ctrl-C stops safely.")
    resume = f"simauthor run --resume {shlex.quote(str(out))} --iterations {args.iterations}"
    try:
        result = author(str(out), args.condition, args.ref, ev, client, args.iterations,
                        num_samples=args.num_samples, no_blueprint=args.no_blueprint,
                        blueprint_text=Path(args.blueprint).read_text() if args.blueprint else None,
                        c_puct=args.c_puct, min_delta=args.min_delta, web_search=args.web_search)
    except (KeyboardInterrupt, ProviderError, RuntimeError) as e:
        print(f"\n{'Stopped.' if isinstance(e, KeyboardInterrupt) else f'Stopped: {e}'}\n"
              f"Everything so far is saved in {out}.")
        if (run_dir / "tree.json").is_file():
            _best_script(run_dir)
        print(f"To continue: {resume}")
        _usage(client, run_dir)
        sys.exit(130 if isinstance(e, KeyboardInterrupt) else 1)

    print(f"\nDone: {result['attempts']} attempts, {result['nodes']} programs kept."
          f"\n  Best score {result['best_score']:.4f}: {result['best_script']}")
    _usage(client, run_dir)
    nxt = next(n for n in (QUICK, 50, FULL, result["attempts"] + 50) if n > result["attempts"])
    print(f"Sample from it:    simauthor generate {shlex.quote(str(out))} -n 100\n"
          f"Keep improving it: simauthor run --resume {shlex.quote(str(out))} --iterations {nxt}")


# ── generate ─────────────────────────────────────────────────────────────

def cmd_generate(args):
    from .runner import patch_output_dir, patch_sample_count, run_script
    target = Path(args.target)
    if target.suffix == ".py" and target.is_file():
        src, name = target, target.stem
    elif (target / "run" / "tree.json").is_file():
        src, name = _best_script(target / "run"), target.resolve().name
    else:
        sys.exit(f"{args.target}: not a run folder (from `simauthor run --out`) or a .py simulator.")
    out = Path(args.out or f"samples/{name}").resolve()
    if out.is_dir() and any(out.iterdir()):
        sys.exit(f"{out} is not empty; choose a new --out (or empty it) so old and new records do not mix.")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / src.name
        shutil.copy(src, script)
        if not patch_output_dir(str(script), str(out)):
            sys.exit(f"{src} has no top-level OUTPUT_DIR = \"...\" line, so its output folder cannot be set.")
        if args.num_samples is not None and not patch_sample_count(str(script), args.num_samples):
            print(f"Note: {src.name} has no N_SAMPLES = <number> line; it writes its own number of records.")
        print(f"Running {src} -> {out}")
        ok, stdout, stderr = run_script(str(script), str(out), timeout=args.timeout)
    if not ok:
        sys.exit(f"The simulator failed:\n{stderr[-3000:]}")
    print(f"Wrote {sum(1 for p in out.iterdir() if p.is_file())} files to {out}")


# ── evaluate / check ─────────────────────────────────────────────────────

def cmd_evaluate(args):
    from .evaluator import InvalidOutput
    ev = _evaluator(args.evaluator)
    _references(ev, args.ref)
    try:
        fb = ev.analyze(args.ref, args.gen)
    except (InvalidOutput, ValueError) as e:
        sys.exit(f"Cannot evaluate: {e}")
    if args.json:
        print(json.dumps({"evaluator": ev.name, "score": fb.score, "summary": fb.summary, "report": fb.report}, indent=2))
    else:
        print(fb.report or fb.summary)
        print(f"\nscore ({ev.name}) = {fb.score:.4f}")


def _baseline(ev, ref: Path, out: Path, n: int) -> bool:
    """n plain sine records in the reference's own format; False if the format is unknown."""
    import numpy as np
    out.mkdir()
    first = ev.files(str(ref))[0]
    if ev.file_ext.lower() == ".wav":
        from scipy.io import wavfile
        sr, _ = wavfile.read(first)
        t = np.arange(int(sr * 10)) / sr
        for i in range(n):
            wavfile.write(out / f"baseline_{i:03d}.wav", sr, (0.5 * np.sin(2 * np.pi * (200 + i) * t)).astype(np.float32))
        return True
    if ev.file_ext.lower() == ".npy":
        shape = np.load(first).shape
        t = np.linspace(0, 10, shape[0])
        for i in range(n):
            y = np.sin(2 * np.pi * (1.1 + .05 * i) * t)
            np.save(out / f"baseline_{i:03d}.npy", np.broadcast_to(y.reshape((-1,) + (1,) * (len(shape) - 1)), shape)
                    .astype(np.float32))
        return True
    return False


def cmd_check(args):
    import time
    ev = _evaluator(args.evaluator)
    ref = Path(args.ref)
    files = ev.files(args.ref)
    if len(files) < 6:
        sys.exit(f"{ref}: found {len(files)} {ev.file_ext} files; the check needs at least 6.")
    with tempfile.TemporaryDirectory() as tmp:
        a, b, base = Path(tmp, "a"), Path(tmp, "b"), Path(tmp, "baseline")
        a.mkdir(); b.mkdir()
        for i, f in enumerate(files):
            shutil.copy(f, (a if i % 2 == 0 else b) / f.name)
        t0 = time.time()
        s_half = ev.analyze(str(a), str(b)).score
        secs = time.time() - t0
        has_base = _baseline(ev, ref, base, len(files) // 2)
        fb_base = ev.analyze(str(ref), str(base)) if has_base else None
    print(f"Evaluator: {ev.name}   reference: {ref} ({len(files)} records)\n")
    print(f"  real vs real (two halves of the reference)   score = {s_half:.3f}   want: high")
    if fb_base:
        print(f"  real vs a plain sine baseline                score = {fb_base.score:.3f}   want: low")
    print(f"  one evaluation took {secs:.1f} s (a 20-attempt run evaluates about 20 times)\n")
    print(f"  Read run scores against {s_half:.2f}: a simulator indistinguishable from these recordings would\n"
          f"  score about that with this evaluator (scales differ between evaluators).\n")
    if not fb_base:
        print(f"(No sine baseline for {ev.file_ext} files; compare a deliberately bad set yourself with `simauthor evaluate`.)")
        return
    if fb_base.score <= s_half - 0.2 and s_half >= 3 * max(fb_base.score, 1e-6):
        print("OK: the evaluator clearly separates real recordings from a trivial simulator. Its report on the baseline:\n")
    else:
        print("Warning: real vs real is not clearly above the baseline, so the search may not tell better programs\n"
              "from worse ones. Common causes: few or very mixed reference recordings (different lengths, rates or\n"
              "conditions), or features that do not change with the condition. Its report on the baseline:\n")
    print((fb_base.report or fb_base.summary)[:3000])


# ── parser ───────────────────────────────────────────────────────────────

def build_parser():
    ap = argparse.ArgumentParser(prog="simauthor", description="SimAuthor: from a few dozen recordings to a simulator "
                                                               "you can read and run.")
    sub = ap.add_subparsers(dest="command", required=True)
    evaluator = dict(metavar="NAME|FILE.py", help="what 'close to real' means: a built-in evaluator (audio) "
                                                  "or your own file; see simauthor/evaluators/")

    p = sub.add_parser("run", help="write and improve a simulator for a condition")
    p.add_argument("--condition", help='what to simulate, e.g. "Aortic stenosis"')
    p.add_argument("--ref", help="folder of real recordings")
    p.add_argument("--out", help="folder for this run")
    p.add_argument("--resume", metavar="DIR", help="continue the run in DIR with its own settings")
    p.add_argument("--evaluator", **evaluator)
    p.add_argument("--model", help=f"default {DEFAULT_MODEL}; deepseek-v4-pro, any OpenAI-compatible model, or mock")
    p.add_argument("--quick", action="store_true", help=f"{QUICK} attempts (default {FULL}, as in the paper)")
    p.add_argument("--iterations", type=int, help="total attempts for the run, counting earlier sessions")
    p.add_argument("--num-samples", type=int, default=100, help="records each program writes per evaluation")
    p.add_argument("--blueprint", metavar="NOTES.md", help="your own description of the condition and its "
                   "signal, used instead of the one the model writes")
    p.add_argument("--no-blueprint", action="store_true", help="no blueprint at all, only the condition name "
                                                               "(the paper's ablation)")
    p.add_argument("--web-search", action="store_true", help="let Gemini search the web while writing")
    adv = p.add_argument_group("search settings (paper defaults)")
    adv.add_argument("--c-puct", type=float, default=0.25, help="exploration weight")
    adv.add_argument("--min-delta", type=float, default=0.02, help="score gain that adds a mechanism")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("generate", help="run a simulator (no API key needed)")
    p.add_argument("target", help="a run folder (its best program) or a .py simulator")
    p.add_argument("-n", "--num-samples", type=int, help="number of records (default: the program's own)")
    p.add_argument("--out", help="output folder (default samples/<name>)")
    p.add_argument("--timeout", type=int, default=1800, help="seconds")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("check", help="check that an evaluator separates real recordings from a trivial simulator")
    p.add_argument("--ref", required=True, help="folder of real recordings")
    p.add_argument("--evaluator", required=True, **evaluator)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("evaluate", help="score a folder of recordings against the reference")
    p.add_argument("--ref", required=True, help="folder of real recordings")
    p.add_argument("--gen", required=True, help="folder of recordings to score")
    p.add_argument("--evaluator", required=True, **evaluator)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_evaluate)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
