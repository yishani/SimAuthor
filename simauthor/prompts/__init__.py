"""The prompt templates, as plain markdown with {placeholders}. Edit them freely."""

from pathlib import Path

_DIR = Path(__file__).parent


def render(name: str, **values) -> str:
    """Fill template *name* (e.g. "refine.md"). Values are inserted verbatim."""
    return (_DIR / name).read_text().format(**values)
