"""SimAuthor: from a few dozen recordings to a simulator you can read and run.

An LLM writes a simulator program, SimAuthor runs it and compares its outputs
with real recordings, and the LLM revises it. `author()` does all of this in
one call; docs/ARCHITECTURE.md is a tour of the files.
"""

__version__ = "1.1.0"

from .evaluator import Evaluator, Feedback, InvalidOutput, load_evaluator  # noqa: F401,E402
from .initialize import initialize  # noqa: F401,E402
from .llm import create_client  # noqa: F401,E402
from .author import Authoring, author  # noqa: F401,E402
