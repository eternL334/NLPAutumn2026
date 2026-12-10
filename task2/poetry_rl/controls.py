"""Check whether each of four reward components ranks its eight annotated pairs."""

import json
from pathlib import Path

from .reward import score_batch

CONTROLS = Path(__file__).resolve().parents[1] / "data" / "controls.jsonl"


def run_controls(accentizer, judge, reward_version="v1"):
    examples = [json.loads(line) for line in CONTROLS.read_text(encoding="utf-8").splitlines() if line.strip()]
    cases = []
    for item in examples:
        topics = [item["topic"], item["topic"]]
        kwargs = {}
        if reward_version == "v4" and item["dimension"] in ("M", "H"):
            kwargs["forms"] = [(item["metre"], item["scheme"])] * 2
        good, bad = score_batch(topics, [item["better"], item["worse"]], accentizer, judge,
                                reward_version=reward_version, **kwargs)
        dim = item["dimension"]
        cases.append({"id": item["id"], "dimension": dim, "better": good[dim], "worse": bad[dim],
                      "passed": good[dim] > bad[dim]})
    dimensions = {}
    for dim in ("M", "H", "T", "C"):
        group = [case for case in cases if case["dimension"] == dim]
        wins = sum(case["passed"] for case in group)
        dimensions[dim] = {"wins": wins, "total": len(group), "passed": len(group) == 8 and wins >= 6}
    return {"passed": all(item["passed"] for item in dimensions.values()),
            "dimensions": dimensions, "cases": cases}
