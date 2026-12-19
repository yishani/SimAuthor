"""Core behaviour of the simauthor package, offline (mock model, no API key).

    pip install -e ".[audio,llm]" pytest
    pytest -q

A reference set is made with the released AS simulator; short searches run
with the mock model, are resumed, and are sampled from.
"""
import json
import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

SIMAUTHOR = [sys.executable, "-m", "simauthor.cli"]
AS = Path(__file__).resolve().parents[1] / "paper" / "simulators" / "AS" / "authored.py"   # the released AS simulator


def sh(*args, cwd=None, check=True, env=None):
    r = subprocess.run([*SIMAUTHOR, *map(str, args)], cwd=cwd, capture_output=True, text=True, env=env)
    if check and r.returncode != 0:
        raise AssertionError(f"simauthor {' '.join(map(str, args))} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r


@pytest.fixture(scope="session")
def as_ref(tmp_path_factory):
    """24 heart sounds from the released AS simulator, used as a reference set."""
    out = tmp_path_factory.mktemp("as_ref")
    sh("generate", AS, "-n", 24, "--out", out)
    return out


# ── released simulator, evaluator, check ─────────────────────────────────

def test_generate_as_writes_wavs(as_ref):
    files = sorted(as_ref.glob("*.wav"))
    assert len(files) == 24
    sr, x = wavfile.read(files[0])
    assert sr == 16000 and len(x) == 160000


def test_evaluate_self_is_high(as_ref):
    score = json.loads(sh("evaluate", "--evaluator", "audio", "--ref", as_ref, "--gen", as_ref, "--json").stdout)["score"]
    assert 0.5 < score <= 1.0


def test_check_separates_real_from_sine(as_ref):
    assert "OK:" in sh("check", "--evaluator", "audio", "--ref", as_ref).stdout


def test_uppercase_wav_is_read(as_ref, tmp_path):
    for f in sorted(as_ref.glob("*.wav"))[:4]:
        (tmp_path / f.name.replace(".wav", ".WAV")).write_bytes(f.read_bytes())
    score = json.loads(sh("evaluate", "--evaluator", "audio", "--ref", tmp_path, "--gen", tmp_path, "--json").stdout)["score"]
    assert score > 0


# ── the authoring loop, end to end with the mock model ───────────────────

def test_run_resume_generate(as_ref, tmp_path):
    out = tmp_path / "2024_as"                       # starts with digits: once broke path patching
    sh("run", "--evaluator", "audio", "--condition", "Aortic stenosis", "--ref", as_ref, "--out", out, "--model", "mock",
       "--iterations", 3, "--num-samples", 4, cwd=tmp_path)
    tree = json.loads((out / "run" / "tree.json").read_text())
    assert len(tree["nodes"]) == 4 and all(math.isfinite(n["score"]) for n in tree["nodes"])
    assert json.loads((out / "run" / "run_stats.json").read_text())["completed_authoring_attempts"] == 3
    assert json.loads((out / "run" / "usage.json").read_text())["calls"] >= 4

    r = sh("run", "--evaluator", "audio", "--condition", "X", "--ref", as_ref, "--out", out, "--model", "mock", cwd=tmp_path, check=False)
    assert r.returncode != 0 and "--resume" in r.stdout + r.stderr

    sh("run", "--resume", out, "--iterations", 5, cwd=tmp_path)
    assert len(json.loads((out / "run" / "tree.json").read_text())["nodes"]) == 6

    samples = tmp_path / "samples"
    sh("generate", out, "-n", 2, "--out", samples, cwd=tmp_path)
    assert len(list(samples.glob("*.wav"))) == 2


def test_custom_evaluator_new_signal(tmp_path):
    """A new signal type (.npy records) is just an evaluator file."""
    ref = tmp_path / "ref"
    ref.mkdir()
    for i in range(6):
        np.save(ref / f"r{i}.npy", np.sin(np.linspace(0, 20 + i, 1250)).astype(np.float32))
    ev = tmp_path / "my_eval.py"
    ev.write_text(textwrap.dedent('''
        import numpy as np
        from simauthor import Evaluator, Feedback

        class StdEvaluator(Evaluator):
            signal = "toy 1-D signal"
            file_ext = ".npy"
            contract = "- Each record: a 1-D NumPy array.\\n- Generate exactly {num_samples} records; save them to `{output_dir}/` as .npy."

            def analyze(self, reference_dir, generated_dir):
                s = lambda d: np.mean([np.std(np.load(f)) for f in self.files(d)])
                gap = abs(s(reference_dir) - s(generated_dir))
                return Feedback(float(np.exp(-gap)), f"std gap {gap:.3f}")
    '''))
    out = tmp_path / "toy"
    sh("check", "--ref", ref, "--evaluator", ev)
    sh("run", "--condition", "Toy", "--ref", ref, "--evaluator", ev, "--out", out, "--model", "mock",
       "--iterations", 2, "--num-samples", 3, "--no-blueprint", cwd=tmp_path)
    tree = json.loads((out / "run" / "tree.json").read_text())
    assert tree["island"] == "my_eval" and len(tree["nodes"]) == 3


def test_nan_scores_are_discarded(as_ref, tmp_path):
    ev = tmp_path / "nan_eval.py"
    ev.write_text("from simauthor import Evaluator, Feedback\n\nclass NaN(Evaluator):\n"
                  "    contract = '- File format: WAV, resample to 16000 Hz. Generate exactly {num_samples} to `{output_dir}/`.'\n"
                  "    def analyze(self, r, g):\n        return Feedback(float('nan'), 'nan')\n")
    r = sh("run", "--condition", "X", "--ref", as_ref, "--evaluator", ev, "--out", tmp_path / "o", "--model", "mock",
           "--iterations", 1, "--num-samples", 3, "--no-blueprint", cwd=tmp_path, check=False)
    assert r.returncode != 0 and "Traceback" not in r.stderr and "could not be scored" in r.stdout + r.stderr


def test_missing_key_is_a_clear_message(as_ref, tmp_path):
    env = {k: v for k, v in os.environ.items() if "KEY" not in k}
    r = sh("run", "--evaluator", "audio", "--condition", "X", "--ref", as_ref, "--out", tmp_path / "o", cwd=tmp_path, env=env, check=False)
    assert r.returncode != 0 and "Traceback" not in r.stderr and "GEMINI_API_KEY" in r.stdout + r.stderr


def test_bad_reference_folder_stops_early(tmp_path):
    r = sh("run", "--evaluator", "audio", "--condition", "X", "--ref", tmp_path, "--out", tmp_path / "o", "--model", "mock", check=False)
    assert r.returncode != 0 and "at least 3" in r.stdout + r.stderr


# ── pieces ───────────────────────────────────────────────────────────────

def test_prompt_values_keep_their_braces():
    from simauthor.prompts import render
    code = 'd = {"a": 1}\nprint(f"{d}")'
    assert code in render("refine.md", condition_name="c", signal_modality="s", blueprint="b", parent_idx=1,
                          parent_code=code, feedback_report="r", modality_specification="m", mechanism_context="")


def test_output_dir_patch(tmp_path):
    from simauthor.runner import patch_output_dir
    script = tmp_path / "s.py"
    script.write_text('import os\nOUTPUT_DIR = "x"\nos.makedirs(OUTPUT_DIR, exist_ok=True)\nf(output_dir="keep")\n')
    target = str(tmp_path / "2024_vsd" / r"\x90")
    assert patch_output_dir(str(script), target)
    ns = {"f": lambda **k: None}
    exec(compile(script.read_text(), str(script), "exec"), ns)
    assert ns["OUTPUT_DIR"].rstrip("/\\") == target and 'output_dir="keep"' in script.read_text()
    script.write_text("print(1)\n")
    assert not patch_output_dir(str(script), target)


def test_extract_code_variants():
    from simauthor.runner import extract_code
    body = "x = 1\n" * 50
    assert extract_code(f"<think>```python\nnope\n```</think>Here:\n```py\n{body}```") == body.strip()
    assert extract_code(f"```\n{body}```") == body.strip()
    assert extract_code(f"```Python\nshort\n```\n```python\n{body}```") == body.strip()


def test_secrets_are_not_passed_to_programs(tmp_path):
    from simauthor.runner import run_script
    script = tmp_path / "s.py"
    script.write_text("import os\nprint(sorted(k for k in os.environ if 'KEY' in k), os.getcwd())\n")
    os.environ["SIMAUTHOR_TEST_API_KEY"] = "secret"
    try:
        ok, out, _ = run_script(str(script), str(tmp_path / "w"))
    finally:
        del os.environ["SIMAUTHOR_TEST_API_KEY"]
    assert ok and "SIMAUTHOR_TEST_API_KEY" not in out and out.strip().endswith("w")


def test_timeout_kills_the_program(tmp_path):
    from simauthor.runner import run_script
    script = tmp_path / "s.py"
    script.write_text("import time\ntime.sleep(30)\n")
    ok, _, err = run_script(str(script), str(tmp_path), timeout=1)
    assert not ok and "timed out" in err


def test_selection():
    from simauthor import tree
    nodes = [tree.root(0.2, "")]
    tree.add_child(nodes, nodes[0], 1, 0.5, "")
    tree.add_child(nodes, nodes[1], 2, 0.4, "")
    assert nodes[0]["visits"] == 2 and nodes[1]["visits"] == 2 and nodes[2]["visits"] == 1
    assert tree.rank_scores(nodes) == [0.0, 1.0, 0.5]


def test_own_blueprint_is_used(as_ref, tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("# My notes\nA diamond-shaped systolic murmur between S1 and S2.\n")
    out = tmp_path / "o"
    sh("run", "--evaluator", "audio", "--condition", "Aortic stenosis", "--ref", as_ref, "--out", out, "--model", "mock",
       "--iterations", 1, "--num-samples", 3, "--blueprint", notes, cwd=tmp_path)
    assert (out / "initialization" / "scientific_blueprint.md").read_text() == notes.read_text()
    trace = next((out / "run" / "logs").glob("trace_*.jsonl")).read_text()
    assert "diamond-shaped systolic murmur" in trace


# ── regressions from the code review ─────────────────────────────────────

def test_patch_keeps_path_objects_and_comments(tmp_path):
    from simauthor.runner import patch_output_dir, patch_sample_count
    script = tmp_path / "s.py"
    script.write_text('from pathlib import Path\nOUTPUT_DIR = Path("samples")\nOUTPUT_DIR.mkdir(exist_ok=True)\n'
                      'N_SAMPLES = 100  # count\nprint(len(str(OUTPUT_DIR)), N_SAMPLES)\n')
    assert patch_output_dir(str(script), str(tmp_path / "out")) and patch_sample_count(str(script), 7)
    ns = {}
    exec(compile(script.read_text(), str(script), "exec"), ns)
    assert str(ns["OUTPUT_DIR"]) == str(tmp_path / "out") and ns["N_SAMPLES"] == 7 and "# count" in script.read_text()


def test_interrupt_kills_the_program(tmp_path):
    """Ctrl-C while a program runs must not leave it (or its children) running."""
    import signal
    import time
    pidfile = tmp_path / "pid"
    prog = tmp_path / "prog.py"
    prog.write_text(f"import os, subprocess, time\nopen({str(pidfile)!r}, 'w').write(str(os.getpid()))\n"
                    "subprocess.Popen(['sleep', '30']); time.sleep(30)\n")
    driver = subprocess.Popen([sys.executable, "-c", f"from simauthor.runner import run_script; "
                               f"run_script({str(prog)!r}, {str(tmp_path)!r})"])
    for _ in range(100):
        if pidfile.exists() and pidfile.read_text():
            break
        time.sleep(0.05)
    driver.send_signal(signal.SIGINT)
    driver.wait(timeout=10)
    pid = int(pidfile.read_text())
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_unreadable_outputs_are_discarded_not_fatal(as_ref, tmp_path):
    ev = tmp_path / "picky.py"
    ev.write_text("from simauthor import InvalidOutput, Feedback\nfrom simauthor.evaluators.audio import MFCCEvaluator\n\n"
                  "class Picky(MFCCEvaluator):\n    def analyze(self, r, g):\n"
                  "        if r == g:\n            return Feedback(1.0, 'same')\n"
                  "        raise InvalidOutput('unreadable on purpose')\n")
    r = sh("run", "--condition", "X", "--ref", as_ref, "--evaluator", ev, "--out", tmp_path / "o", "--model", "mock",
           "--iterations", 1, "--num-samples", 3, "--no-blueprint", cwd=tmp_path, check=False)
    assert "Traceback" not in r.stderr and "could not be evaluated: unreadable on purpose" in r.stdout + r.stderr


def test_unreadable_reference_stops_before_any_model_call(tmp_path):
    for i in range(4):
        (tmp_path / f"bad{i}.wav").write_bytes(b"not audio")
    r = sh("run", "--evaluator", "audio", "--condition", "X", "--ref", tmp_path, "--out", tmp_path / "o", "--model", "mock", check=False)
    assert r.returncode != 0 and "cannot use these recordings" in r.stdout + r.stderr
    assert not (tmp_path / "o" / "initialization").exists()


def test_generate_refuses_to_mix_batches(tmp_path):
    out = tmp_path / "s"
    sh("generate", AS, "-n", 2, "--out", out)
    r = sh("generate", AS, "-n", 1, "--out", out, check=False)
    assert r.returncode != 0 and "not empty" in r.stdout + r.stderr and len(list(out.glob("*.wav"))) == 2


def test_python_entry_point(as_ref, tmp_path):
    from simauthor import author, create_client, load_evaluator
    result = author(str(tmp_path / "py"), "Aortic stenosis", str(as_ref), load_evaluator("audio"), create_client("mock"),
                    2, num_samples=3, no_blueprint=True)
    assert result["attempts"] == 2 and Path(result["best_script"]).is_file()
    assert "root" in (tmp_path / "py" / "run" / "logs" / "initialization.jsonl").read_text()   # S(0) call is traced


def test_env_file_ignores_trailing_comments(tmp_path, monkeypatch):
    from simauthor.llm import _key
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=            # default backend\n")
    assert _key("GEMINI_API_KEY") is None                     # an empty value with a comment is no key
    (tmp_path / ".env").write_text('export GEMINI_API_KEY="abc123"  # mine\n')
    assert _key("GEMINI_API_KEY") == "abc123"
