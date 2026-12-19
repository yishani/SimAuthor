"""The mechanism library: improving edits, named and shown to later revisions."""

import difflib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Optional

from .prompts import render
from .tree import save_json


def _name(raw: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9_]", "_", raw.strip().lower())).strip("_")[:60]


@dataclass
class Mechanism:
    name: str
    mechanism: str                 # one sentence
    code_snippet: str
    source_node: int
    delta: float                   # score gain; stored, never shown to the model
    observation_count: int = 1
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    island: str = ""


class MechanismLibrary:
    def __init__(self, path: str, island: str = ""):
        self.path, self.island = path, island
        self.mechanisms = []
        if os.path.exists(path):
            fields = Mechanism.__dataclass_fields__
            self.mechanisms = [Mechanism(**{k: v for k, v in d.items() if k in fields})
                               for d in json.load(open(path))]

    def add(self, m: Mechanism) -> None:
        m.name, m.island = _name(m.name), self.island
        for old in self.mechanisms:
            if old.name == m.name:
                old.observation_count += 1
                old.delta = max(old.delta, m.delta)
                old.timestamp = m.timestamp
                break
        else:
            self.mechanisms.append(m)
        save_json(self.path, [asdict(x) for x in self.mechanisms])

    def prompt_section(self, max_entries: int = 8) -> str:
        if not self.mechanisms:
            return ""
        lines = ["## Reusable Mechanisms",
                 "These candidate mechanisms were observed in previously improved simulator transitions.  "
                 "Reuse or adapt them only when relevant to the current discrepancy report and parent simulator.", ""]
        for m in self.mechanisms[-max_entries:]:
            lines.append(f"- `{m.name}`: {m.mechanism}" + (f" (`{m.code_snippet}`)" if m.code_snippet else ""))
        return "\n".join(lines)


def extract(parent_code: str, child_code: str, delta: float, node: int, client, trace=None) -> Optional[Mechanism]:
    """Ask the model to name the change from parent to child. None if the reply is unusable."""
    diff = list(difflib.unified_diff(parent_code.splitlines(keepends=True), child_code.splitlines(keepends=True),
                                     fromfile="parent", tofile="child"))
    if len(diff) > 200:
        diff = diff[:200] + ["... (diff truncated)\n"]
    prompt = render("mechanism.md", diff="".join(diff))
    text = client.generate(prompt, temperature=0.0, max_tokens=8192)
    if trace:
        trace.log(agent="mechanism_library", node=node, prompt=prompt, response=text)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {k: (re.search(rf'"{k}"\s*:\s*"([^"]*)"', text) or [None, ""])[1]
                for k in ("name", "mechanism", "code_snippet")}
    name, desc = _name(str(data.get("name", ""))), re.sub(r"\s+", " ", str(data.get("mechanism", ""))).strip()
    if not name or not desc:
        return None
    snippet = re.sub(r"\s+", " ", str(data.get("code_snippet", ""))).strip()[:200]
    return Mechanism(name, desc, snippet, node, round(delta, 5))
