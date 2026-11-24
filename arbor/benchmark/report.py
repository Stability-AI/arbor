"""Control Score and summary tables.

Per object, Ctrl = harmonic mean of its applicable terms:
  hull recall, avoid depth score (objects with an avoid volume only), PR, volume.
Any term <= 0 makes Ctrl 0. Touch is not part of Ctrl; it is reported as "touch respected".
The split score is the mean over objects; the 95% CI is a 10,000-sample bootstrap over objects (seed 0).
"""

from __future__ import annotations

import json
from typing import Sequence

import numpy as np


def harmonic_mean(xs: Sequence[float]) -> float:
    return 0.0 if any(x <= 0 for x in xs) else len(xs) / sum(1.0 / x for x in xs)


def control_score(row: dict) -> float:
    terms = [row["hull"]] + ([row["avoid"]] if row.get("avoid") is not None else []) + [row["pr"], row["volume"]]
    return harmonic_mean(terms)


def bootstrap_ci(x: Sequence[float], n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize(rows: Sequence[dict], split: str = "") -> dict:
    """rows: per-object dicts with hull, pr, volume, optional avoid / avoid_respected / touch_respected."""
    for r in rows:
        r["ctrl"] = control_score(r)
    mean = lambda k: float(np.mean([r[k] for r in rows]))  # noqa: E731
    av = [r for r in rows if r.get("avoid") is not None]
    tc = [r for r in rows if r.get("touch_respected") is not None]
    return {
        "split": split, "n": len(rows),
        "ctrl": mean("ctrl"), "ctrl_ci95": list(bootstrap_ci([r["ctrl"] for r in rows])),
        "hull": mean("hull"), "pr": mean("pr"), "volume": mean("volume"),
        "avoid": float(np.mean([r["avoid"] for r in av])) if av else None, "n_avoid": len(av),
        "avoid_respected": float(np.mean([bool(r["avoid_respected"]) for r in av])) if av else None,
        "touch_respected": float(np.mean([bool(r["touch_respected"]) for r in tc])) if tc else None, "n_touch": len(tc),
    }


def _f(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def markdown_table(summaries: Sequence[dict]) -> str:
    head = ("| split | n | Ctrl [95% CI] | Hull | Avoid (n) | PR | Vol | avoid respected | touch respected (n) |\n"
            "|---|---|---|---|---|---|---|---|---|")
    lines = [head]
    for s in summaries:
        ci = s["ctrl_ci95"]
        lines.append(
            f"| {s['split']} | {s['n']} | {_f(s['ctrl'])} [{_f(ci[0])}, {_f(ci[1])}] | {_f(s['hull'])} | "
            f"{_f(s['avoid'])} ({s['n_avoid']}) | {_f(s['pr'])} | {_f(s['volume'])} | {_f(s['avoid_respected'])} | "
            f"{_f(s['touch_respected'])} ({s['n_touch']}) |")
    return "\n".join(lines)


def write_json(path, summaries: Sequence[dict], rows_by_split: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"summary": list(summaries), "per_object": rows_by_split}, f, indent=1)
