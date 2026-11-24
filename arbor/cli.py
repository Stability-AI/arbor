"""``arbor-generate``: one object from a prompt and constraint meshes."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .pipeline import DEFAULT_MODEL_REPO, ArborPipeline, ConstraintSet, PartLabel


def _label(value: str) -> PartLabel:
    text, sep, mesh = value.partition("=")
    if not sep or not text or not mesh:
        raise argparse.ArgumentTypeError("--label expects TEXT=MESH, e.g. --label seat=parts/seat.ply")
    return PartLabel(Path(mesh), text)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate a 3D object from a prompt and constraint meshes.")
    p.add_argument("--prompt", required=True)
    p.add_argument("--hull", action="append", required=True, help="Mesh the object should cover (repeatable).")
    p.add_argument("--avoid", action="append", default=[], help="Volume the object must stay out of (repeatable).")
    p.add_argument("--touch", action="append", default=[], help="Patch the object should reach (repeatable).")
    p.add_argument("--label", action="append", default=[], type=_label, help="Part label TEXT=MESH (up to 3).")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default=DEFAULT_MODEL_REPO, help="Hugging Face repo id or local model folder.")
    p.add_argument("--no-texture", action="store_true", help="Skip the textured GLB; write mesh.ply only.")
    p.add_argument("--token-grid", choices=["extent", "fixed"], default="extent",
                   help="Constraint-token position normalisation (see ArborPipeline.run).")
    p.add_argument("--device", default="cuda")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    constraints = ConstraintSet(hull=args.hull, avoidance=args.avoid, touch=args.touch, labels=args.label)
    result = ArborPipeline(args.model, device=args.device).run(
        prompt=args.prompt, constraints=constraints, output_dir=args.output_dir, seed=args.seed,
        texture=not args.no_texture, token_grid=args.token_grid,
    )
    for w in result.warnings:
        print(f"warning: {w}")
    print(f"mesh: {result.mesh_path or '-'}")
    print(f"glb:  {result.glb_path or '-'}")
    print(f"info: {result.info_path}")
    return 2 if result.empty else 0


if __name__ == "__main__":
    raise SystemExit(main())
