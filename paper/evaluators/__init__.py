"""
paper/evaluators — the paper's ECG and PPG evaluators (frozen)
===============================================================
ECGFounder (12-lead ECG embeddings), PaPaGei (PPG embeddings) and PPG
morphology, as used for the AF, LQT and WPW results. They use the pre-release
interface (SearchFeedbackAgent.analyze -> SearchFeedback) and are kept here
so the paper's scripts run; the simauthor package ships only the audio
evaluator. To use one with `simauthor run`, wrap it in a simauthor.Evaluator
subclass (see examples/ppg_evaluator.py).
"""

from .base import SearchFeedback, SearchFeedbackAgent  # noqa: F401
from .registry import create_feedback, register_feedback  # noqa: F401
from . import representation as _rep  # noqa: F401  (registers ECGFounder, PaPaGei)
from . import signal as _sig  # noqa: F401           (registers PPG morphology)
