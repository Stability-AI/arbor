from __future__ import annotations

import argparse
import json
from pathlib import Path

from arbor import ArborPipeline, ConstraintSet


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one curated Arbor manual example.")
    parser.add_argument("--example", default="bus_013", choices=["bus_013", "chair_080", "piano_038", "sink_015"])
    parser.add_argument("--output-root", default="outputs/manual_examples")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--model-dir", default="artifacts/model")
    parser.add_argument("--model-repo", default="StabilityLabs/arbor")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    manifest = json.loads((repo_root / "examples" / "manual_examples.json").read_text(encoding="utf-8"))
    spec = manifest[args.example]
    constraint_dir = repo_root / spec["constraints_dir"]
    constraints = ConstraintSet(
        hull=(constraint_dir / spec["hull"],),
        avoidance=tuple(constraint_dir / name for name in spec.get("avoidance", [])),
        touch=tuple(constraint_dir / name for name in spec.get("touch", [])),
        source_mesh=constraint_dir / spec["source_mesh"] if spec.get("source_mesh") else None,
    )
    pipeline = ArborPipeline(model_dir=args.model_dir, model_repo=args.model_repo, device=args.device, download=not args.no_download)
    result = pipeline.run(prompt=spec["prompt"], constraints=constraints, output_dir=Path(args.output_root) / args.example, seed=args.seed, steps=args.steps)
    print(f"example={args.example}")
    print(f"output_dir={result.output_dir}")
    print(f"mesh={result.mesh_path or ''}")
    print(f"info={result.info_path}")
    print("status=empty" if result.empty else "status=success")
    return 2 if result.empty else 0


if __name__ == "__main__":
    raise SystemExit(main())
