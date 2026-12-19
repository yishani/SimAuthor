"""The evaluator: what "close to the real recordings" means.

An evaluator returns a score in [0, 1] (which program to revise next) and a
report (how to revise it). It also defines the signal type, so a new signal is
one new evaluator file. Raise InvalidOutput when outputs cannot be judged.
"""

import importlib.util
import inspect
from dataclasses import dataclass, field
from pathlib import Path


class InvalidOutput(Exception):
    """The generated records cannot be evaluated (the message says why)."""


@dataclass
class Feedback:
    score: float                     # in [0, 1]; higher = closer to the real recordings
    report: str = ""                 # markdown shown to the model: what differs and by how much
    summary: str = ""                # one line for logs
    metadata: dict = field(default_factory=dict)   # stored, never shown to the model


class Evaluator:
    """Base class. Subclasses set the class attributes and implement ``analyze``."""

    name = ""                 # recorded in tree.json; defaults to the class or file name
    signal = "audio"          # a few words, used in prompts ("heart-sound audio", "two-lead ECG")
    file_ext = ".wav"         # what the simulator writes, and what the evaluator reads
    #: Output contract shown to the model. {num_samples} and {output_dir} are filled in.
    contract = "- Generate exactly {num_samples} records and save them to `{output_dir}/`."
    #: Optional: which properties the scientific blueprint should describe for this signal.
    knowledge = ""

    def analyze(self, reference_dir: str, generated_dir: str) -> Feedback:
        raise NotImplementedError

    def figure(self, reference_dir: str, generated_dir: str, png_path: str, seed: int) -> bool:
        """Optional: draw real vs generated examples to *png_path* for the model. Return True if drawn."""
        return False

    def files(self, folder: str) -> list:
        """The records in *folder* this evaluator reads (extension matched in any case)."""
        ext = self.file_ext.lower()
        return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() == ext) \
            if Path(folder).is_dir() else []


BUILT_IN = Path(__file__).parent / "evaluators"      # audio.py: replace it with your own


def load_evaluator(spec: str) -> Evaluator:
    """A built-in evaluator by name ("audio") or one from your own Python file.

    The file must define exactly one Evaluator subclass.
    """
    path = Path(spec)
    if path.suffix != ".py":
        path = BUILT_IN / f"{spec}.py"
        if not path.is_file():
            names = sorted(p.stem for p in BUILT_IN.glob("*.py") if p.stem not in ("__init__", "template"))
            raise ValueError(f"no built-in evaluator named {spec!r} (built-in: {', '.join(names)}); "
                             f"or give the path of your own .py file")
    spec_ = importlib.util.spec_from_file_location(f"simauthor_evaluator_{path.stem}", path)
    if spec_ is None or spec_.loader is None:
        raise ValueError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(module)
    classes = [c for _, c in inspect.getmembers(module, inspect.isclass)
               if issubclass(c, Evaluator) and c is not Evaluator and c.__module__ == module.__name__]
    if len(classes) != 1:
        raise ValueError(f"{path} must define exactly one Evaluator subclass, found {[c.__name__ for c in classes]}")
    ev = classes[0]()
    ev.name = ev.name or path.stem
    return ev
