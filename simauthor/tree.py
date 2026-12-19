"""Which program to revise next: flat PUCT over score ranks.

Every program stays eligible; rarely revised ones get an exploration bonus.
"""

import json
import math
import os
from datetime import datetime

ALGORITHM = "era_rank_flat_puct"   # label stored in tree.json


def rank_scores(nodes: list) -> list:
    """Scores turned into ranks in [0, 1] (average rank for ties; one node -> 0.5)."""
    n = len(nodes)
    if n == 1:
        return [0.5]
    order = sorted(range(n), key=lambda i: nodes[i]["score"])
    ranks, i = [0.0] * n, 0
    while i < n:
        j = i
        while j < n and nodes[order[j]]["score"] == nodes[order[i]]["score"]:
            j += 1
        for k in range(i, j):
            ranks[order[k]] = (i + j - 1) / 2 / (n - 1)
        i = j
    return ranks


def select(nodes: list, c_puct: float) -> dict:
    """The node to revise next. Ties: higher score, then lower index."""
    ranks = rank_scores(nodes)
    total = max(sum(nd["visits"] for nd in nodes), 1)
    bonus = lambda nd: c_puct * (1 / len(nodes)) * math.sqrt(total) / (1 + nd["visits"])
    return max(zip(ranks, nodes), key=lambda rn: (rn[0] + bonus(rn[1]), rn[1]["score"], -rn[1]["script_idx"]))[1]


def add_child(nodes: list, parent: dict, script_idx: int, score: float, report: str) -> dict:
    """Append a node and add one visit to it and each of its ancestors."""
    by_idx = {nd["script_idx"]: nd for nd in nodes}
    child = {"script_idx": script_idx, "score": score, "visits": 0,
             "parent": parent["script_idx"], "report": report}
    nodes.append(child)
    node = child
    while node is not None:
        node["visits"] += 1
        node = by_idx.get(node["parent"]) if node["parent"] is not None else None
    return child


def root(score: float, report: str) -> dict:
    return {"script_idx": 0, "score": score, "visits": 0, "parent": None, "report": report}


def best(nodes: list) -> dict:
    return max(nodes, key=lambda nd: nd["score"])


def load(path: str) -> tuple:
    """(nodes, metadata) from tree.json, or ([], {}) if there is none yet."""
    if not os.path.exists(path):
        return [], {}
    data = json.load(open(path))
    nodes = data.pop("nodes", [])
    if not nodes:
        raise ValueError(f"{path} has no nodes; delete it to start the search again.")
    return nodes, data


def save(path: str, nodes: list, metadata: dict) -> None:
    save_json(path, dict(metadata, nodes=nodes, updated=datetime.now().isoformat()))


def save_json(path: str, data) -> None:
    """Write JSON atomically: a crash never leaves a half-written file."""
    with open(f"{path}.tmp", "w") as f:
        json.dump(data, f, indent=2)
    os.replace(f"{path}.tmp", path)
