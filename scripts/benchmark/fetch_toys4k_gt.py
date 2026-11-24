#!/usr/bin/env python
"""Rebuild the benchmark's ground-truth meshes from Toys4k (design placeholder; not needed for scoring).

Status: the ground-truth meshes are not shipped (Toys4k licence still to be checked). Scoring does not
need them: the only ground-truth quantity the main-table metrics use is the solid voxel count of the
volume term, which is stored per object in samples.jsonl (gt.solid_voxels_r64).

What the ground truth is
------------------------
Each benchmark object is one Toys4k asset (samples.jsonl: gt.toys4k_file_identifier, e.g.
"pig/pig_013/pig_013.blend"; id = sha256 of that file). Its ground-truth mesh is the asset exported
by the TRELLIS dataset toolkit render step (Blender 3.0.1, dataset_toolkits/blender_script/render.py
with --save_mesh), in the same frame as the constraint meshes:

1. Open the .blend, delete invisible objects.
2. Normalise the scene: parent all root objects to one empty; scale = 1 / max(bbox_max - bbox_min)
   over all mesh vertices in world space; apply; then translate by -(bbox_min + bbox_max) / 2.
   The object then fits [-0.5, 0.5]^3 with its longest side exactly 1, centred at the origin.
3. Unhide all objects, convert to meshes, triangulate, export PLY with Blender's default axes
   (forward Y, up Z: no axis change, z-up).

TRELLIS writes the applied scale and offset to transforms.json next to mesh.ply, which is a quick
consistency check of a rebuilt mesh.

Known caveat (manual split): for 6 manual objects the paper's ground-truth file was a partial export of
the asset (only the hull part): ids starting 07caa3a2, 2d5d7072, 69c920c4, 8314de5c, 8a941e90, a22ed5da.
The stored solid_voxels_r64 are the values the paper used; a full rebuild will not reproduce them for
those 6 objects (it will for the others).

Usage (design)
--------------
  python scripts/benchmark/fetch_toys4k_gt.py --toys4k-root /data/toys4k --blender /opt/blender-3.0.1/blender \
      --out benchmark/_gt
  -> benchmark/_gt/<id>/mesh.ply, then checks solid_voxels_r64 against samples.jsonl.

Only the verification step (--check, on meshes you rebuilt yourself) is implemented here.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from arbor.benchmark import data, metrics  # noqa: E402

PARTIAL_GT = {"07caa3a2", "2d5d7072", "69c920c4", "8314de5c", "8a941e90", "a22ed5da"}


def check(gt_dir: Path, splits) -> None:
    for split in splits:
        for s in data.load_samples(split):
            p = gt_dir / s.id / "mesh.ply"
            if not p.is_file():
                print(f"{split} {s.id[:8]} missing {p}")
                continue
            n = int(metrics.solid_voxels(metrics.read_mesh(p)).sum())
            tag = "ok" if n == s.gt_solid_voxels_r64 else ("partial-GT object, expected" if s.id[:8] in PARTIAL_GT else "MISMATCH")
            print(f"{split} {s.id[:8]} solid_voxels_r64 rebuilt {n} stored {s.gt_solid_voxels_r64} {tag}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--toys4k-root", default="")
    ap.add_argument("--blender", default="")
    ap.add_argument("--out", default="benchmark/_gt")
    ap.add_argument("--check", action="store_true", help="verify meshes already in --out against samples.jsonl")
    ap.add_argument("--splits", nargs="+", default=list(data.SPLITS))
    a = ap.parse_args()
    if a.check:
        check(Path(a.out), a.splits)
        return
    raise SystemExit("Rebuilding from Toys4k is not implemented yet (licence pending); see the module docstring "
                     "for the exact recipe. Scoring does not need ground-truth meshes.")


if __name__ == "__main__":
    main()
