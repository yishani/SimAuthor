"""Running model-written programs: extract, point at an output folder, run, check.

Programs run without your API keys and with a timeout. This is not a sandbox;
use a container or VM if you need one.
"""

import ast
import os
import re
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


# ── Pulling code out of a model reply ────────────────────────────────────

_FENCE = re.compile(r"```[ \t]*(?:python|py|python3)?[ \t]*\n(.*?)(?:```|\Z)", re.S | re.I)
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def extract_code(text: str) -> str:
    """The longest fenced Python block in *text* ('' if there is none).

    Accepts ```python, ```py and bare ``` fences in any case, ignores
    <think>...</think> sections, and falls back to the whole reply when it
    has no fence but parses as Python.
    """
    text = _THINK.sub("", text or "")
    blocks = [b.strip() for b in _FENCE.findall(text)]
    if blocks:
        return max(blocks, key=len)
    try:
        compile(text, "<reply>", "exec")
        return text.strip()
    except SyntaxError:
        return ""


def looks_like_program(code: str) -> bool:
    """A cheap sanity check before running: valid Python of a reasonable size."""
    if len(code) < 200:
        return False
    try:
        compile(code, "<candidate>", "exec")
        return True
    except SyntaxError:
        return False


# ── Pointing a program at its output folder and sample count ─────────────

_DIR_NAMES = {"OUTPUT_DIR", "output_dir", "OUT_DIR", "out_dir"}
_COUNT_NAMES = {"N_SAMPLES", "NUM_SAMPLES", "num_samples", "n_samples"}


def _assignments(tree, names):
    """(target name, value node) of every ``name = value`` / ``name: T = value`` in the program."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        else:
            continue
        for t in targets:
            name = t.id if isinstance(t, ast.Name) else t.attr if isinstance(t, ast.Attribute) else None
            if name in names:
                yield node.value


def _replace(code: str, edits: list) -> str:
    """Apply (value node, new source) edits; AST offsets are UTF-8 byte columns."""
    lines = code.encode().splitlines(keepends=True)
    for node, text in sorted(edits, key=lambda e: (e[0].lineno, e[0].col_offset), reverse=True):
        first, last = node.lineno - 1, node.end_lineno - 1
        head, tail = lines[first][:node.col_offset], lines[last][node.end_col_offset:]
        lines[first:last + 1] = [head + text.encode() + tail]
    return b"".join(lines).decode()


def patch_output_dir(script: str, target_dir: str) -> bool:
    """Point every ``OUTPUT_DIR = "..."`` (or ``= Path("...")``) in the program at *target_dir*.

    A Path stays a Path. Returns False if the program has no such assignment
    (or does not parse); such a program cannot be redirected.
    """
    code = Path(script).read_text()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    value = target_dir if target_dir.endswith(os.sep) else target_dir + os.sep   # f"{OUTPUT_DIR}x.wav" still works
    edits = []
    for v in _assignments(tree, _DIR_NAMES):
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            edits.append((v, repr(value)))
        elif isinstance(v, ast.Call) and len(v.args) == 1 and isinstance(v.args[0], ast.Constant) \
                and isinstance(v.args[0].value, str):
            edits.append((v.args[0], repr(value)))                             # Path("x") -> Path("<target>/")
    if edits:
        Path(script).write_text(_replace(code, edits))
    return bool(edits)


def patch_sample_count(script: str, n: int) -> bool:
    """Set every ``N_SAMPLES = <integer>`` style assignment to *n*. False if there is none."""
    code = Path(script).read_text()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    edits = [(v, str(n)) for v in _assignments(tree, _COUNT_NAMES)
             if isinstance(v, ast.Constant) and type(v.value) is int]
    if edits:
        Path(script).write_text(_replace(code, edits))
    return bool(edits)


# ── Running a program ────────────────────────────────────────────────────

_SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.I)


def run_script(script: str, workdir: str, timeout: int = 600) -> tuple:
    """Run *script* inside *workdir* with secrets removed from its environment.

    Returns ``(ok, stdout, stderr)``. On a timeout, Ctrl-C or any other
    interruption, the program and every process it started are killed first.
    """
    env = {k: v for k, v in os.environ.items() if not _SECRET.search(k)}
    os.makedirs(workdir, exist_ok=True)
    kwargs = dict(cwd=workdir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if os.name == "posix":
        kwargs["start_new_session"] = True
    proc = subprocess.Popen([sys.executable, os.path.abspath(script)], **kwargs)
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode == 0, out, err
    except subprocess.TimeoutExpired:
        _kill(proc)
        return False, "", f"Script timed out after {timeout} s"
    except BaseException:
        _kill(proc)
        raise


def _kill(proc) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except ProcessLookupError:
        pass
    proc.communicate()


@dataclass
class Run:
    ok: bool          # ran without error and wrote exactly the expected number of records
    count: int        # records written
    error: str        # why not ok


def run_program(script: str, out_dir: str, num_samples: int, ext: str, timeout: int = 600) -> Run:
    """Point *script* at an empty *out_dir* and *num_samples*, run it, and check what it wrote."""
    patch_output_dir(script, out_dir)
    patch_sample_count(script, num_samples)
    fresh_dir(out_dir)
    ok, _, err = run_script(script, out_dir, timeout)
    n = count_outputs(out_dir, ext)
    if not ok:
        return Run(False, n, f"The program failed:\n{err[-1500:]}")
    if n != num_samples:
        return Run(False, n, f"The program wrote {n} {ext} files, not {num_samples}.")
    return Run(True, n, "")


def fresh_dir(path: str) -> None:
    """Empty *path* (a folder SimAuthor owns) and recreate it."""
    if os.path.lexists(path):
        if os.path.islink(path) or not os.path.isdir(path):
            os.remove(path)
        else:
            shutil.rmtree(path)
    os.makedirs(path)


def count_outputs(folder: str, ext: str) -> int:
    """Number of files with extension *ext* (any case) in *folder*."""
    if not os.path.isdir(folder):
        return 0
    ext = ext.lower()
    return sum(1 for f in os.listdir(folder)
               if f.lower().endswith(ext) and os.path.isfile(os.path.join(folder, f)))


# ── Candidate files ──────────────────────────────────────────────────────

def candidate_path(candidates_dir: str, idx: int) -> str:
    return os.path.join(candidates_dir, f"script_{idx:03d}.py")


def next_candidate_index(candidates_dir: str) -> int:
    nums = [int(m.group(1)) for f in os.listdir(candidates_dir)
            if (m := re.match(r"script_(\d+)\.py$", f))] if os.path.isdir(candidates_dir) else []
    return max(nums) + 1 if nums else 1
