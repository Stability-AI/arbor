"""Benchmark samples.

Each split is a folder with ``samples.jsonl`` (one object per line) and one sub-folder of constraint
meshes per object. All meshes are in the object frame used by Arbor (z-up, object inside [-0.5, 0.5]^3).

samples.jsonl fields:
  id               Toys4k sha256 of the source object
  category         Toys4k category
  prompt           text prompt
  seed             per-object generation seed used for the paper numbers
  hull             [mesh]            surfaces the object should cover
  labels           [{mesh, text}]    part labels (label-only regions, not added to the hull geometry),
                                     in the order the paper run used them
  avoidance        [mesh]            volumes the object must stay out of
  touch            [mesh]            patches the object should reach
  touch_forbidden  [mesh | null]     per touch patch: region beyond the patch the object must not cross
                                     (auto split only; the manual split has none)
  gt               {toys4k_file_identifier, solid_voxels_r64}
                   solid_voxels_r64 is the ground-truth solid voxel count used by the volume term,
                   so the volume term needs no ground-truth mesh.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

BENCHMARK_ROOT = Path(__file__).resolve().parents[2] / "benchmark"
SPLITS = ("manual", "auto")


@dataclass(frozen=True)
class Label:
    mesh: Path
    text: str


@dataclass(frozen=True)
class Sample:
    id: str
    category: str
    prompt: str
    seed: int
    hull: tuple[Path, ...]
    labels: tuple[Label, ...]
    avoidance: tuple[Path, ...]
    touch: tuple[Path, ...]
    touch_forbidden: tuple[Path | None, ...]
    gt_solid_voxels_r64: int
    gt_file_identifier: str

    @property
    def has_avoidance(self) -> bool:
        return len(self.avoidance) > 0

    @property
    def has_touch(self) -> bool:
        return len(self.touch) > 0


def split_dir(split: str | Path) -> Path:
    """'manual' / 'auto' (bundled data) or a path to a folder with samples.jsonl."""
    p = Path(split)
    if str(split) in SPLITS and not p.exists():
        p = BENCHMARK_ROOT / str(split)
    if not (p / "samples.jsonl").is_file():
        raise FileNotFoundError(f"No samples.jsonl in {p}")
    return p


def load_samples(split: str | Path) -> list[Sample]:
    root = split_dir(split)
    out: list[Sample] = []
    with open(root / "samples.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            r = lambda p: (root / p) if p else None  # noqa: E731
            touch = tuple(r(p) for p in d.get("touch", []))
            forb = tuple(r(p) for p in d.get("touch_forbidden", [None] * len(touch)))
            if len(forb) != len(touch):
                raise ValueError(f"{d['id']}: touch_forbidden must have one entry per touch mesh")
            out.append(Sample(
                id=d["id"], category=d.get("category", ""), prompt=d["prompt"], seed=int(d["seed"]),
                hull=tuple(r(p) for p in d["hull"]),
                labels=tuple(Label(r(x["mesh"]), str(x["text"])) for x in d.get("labels", [])),
                avoidance=tuple(r(p) for p in d.get("avoidance", [])),
                touch=touch, touch_forbidden=forb,
                gt_solid_voxels_r64=int(d["gt"]["solid_voxels_r64"]),
                gt_file_identifier=str(d["gt"].get("toys4k_file_identifier", "")),
            ))
    return out
