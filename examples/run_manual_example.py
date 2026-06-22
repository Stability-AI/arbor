from __future__ import annotations

import argparse
import json
from pathlib import Path

from arbor import ArborPipeline, ConstraintSet


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one curated Arbor manual example.")
    parser.add_argument("--example", default="bus_013", choices=["bus_013", "chair_080", "piano_038", "sink_015"])
    parser.add_argument("--output-root", default="outputs/manual_examples")
    parser.add_argument("--seed", type=int, default=None, help="Override the curated seed from examples/manual_examples.json.")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--model-dir", default="artifacts/model")
    parser.add_argument("--model-repo", default="StabilityLabs/arbor")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--evaluate", action="store_true", help="Run public condition metrics and render panel after generation.")
    parser.add_argument("--eval-output-root", default="", help="Optional root for evaluation outputs. Defaults to <example output>/evaluation.")
    parser.add_argument("--eval-resolution", type=int, default=64)
    parser.add_argument("--eval-no-render", action="store_true")
    parser.add_argument("--eval-save-gif", action="store_true")
    parser.add_argument("--eval-gif-duration-ms", type=int, default=150)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    manifest = json.loads((repo_root / "examples" / "manual_examples.json").read_text(encoding="utf-8"))
    spec = manifest[args.example]
    seed = int(args.seed if args.seed is not None else spec.get("seed", 1))
    constraint_dir = repo_root / spec["constraints_dir"]
    constraints = ConstraintSet(
        hull=(constraint_dir / spec["hull"],),
        avoidance=tuple(constraint_dir / name for name in spec.get("avoidance", [])),
        touch=tuple(constraint_dir / name for name in spec.get("touch", [])),
        source_mesh=constraint_dir / spec["source_mesh"] if spec.get("source_mesh") else None,
    )
    pipeline = ArborPipeline(model_dir=args.model_dir, model_repo=args.model_repo, device=args.device, download=not args.no_download)
    result = pipeline.run(prompt=spec["prompt"], constraints=constraints, output_dir=Path(args.output_root) / args.example, seed=seed, steps=args.steps)
    print(f"example={args.example}")
    print(f"seed={seed}")
    print(f"output_dir={result.output_dir}")
    print(f"mesh={result.mesh_path or ''}")
    print(f"info={result.info_path}")
    print("status=empty" if result.empty else "status=success")
    if args.evaluate and result.mesh_path is not None:
        from arbor.evaluation import evaluate_prediction

        eval_output_dir = (Path(args.eval_output_root) / args.example) if args.eval_output_root else (result.output_dir / "evaluation")
        eval_result = evaluate_prediction(
            prediction_mesh=result.mesh_path,
            hull=constraints.hull,
            avoidance=constraints.avoidance,
            touch=constraints.touch,
            source_mesh=constraints.source_mesh,
            sparse_structure=result.sparse_structure_path,
            output_dir=eval_output_dir,
            resolution=args.eval_resolution,
            seed=seed,
            render=not args.eval_no_render,
            title=f"Arbor {args.example} condition evaluation",
            save_gif=args.eval_save_gif,
            gif_duration_ms=args.eval_gif_duration_ms,
        )
        print(f"evaluation_dir={eval_result.output_dir}")
        print(f"metrics={eval_result.metrics_path}")
        if eval_result.panel_path:
            print(f"panel={eval_result.panel_path}")
    return 2 if result.empty else 0


if __name__ == "__main__":
    raise SystemExit(main())
