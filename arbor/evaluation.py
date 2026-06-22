
"""Command line evaluation and rendering for public Arbor outputs."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class EvaluationResult:
    output_dir: Path
    metrics_path: Path
    flat_metrics_path: Path
    panel_path: Path | None
    gif_path: Path | None
    metrics: dict[str, Any]


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path


def _paths(values: Sequence[str] | None) -> tuple[Path, ...]:
    return tuple(Path(value).expanduser().resolve() for value in (values or []))


def evaluate_prediction(
    *,
    prediction_mesh: str | Path,
    hull: Sequence[str | Path],
    avoidance: Sequence[str | Path] = (),
    touch: Sequence[str | Path] = (),
    touch_forbidden: Sequence[str | Path] = (),
    source_mesh: str | Path | None = None,
    sparse_structure: str | Path | None = None,
    output_dir: str | Path,
    resolution: int = 64,
    num_surface_points: int = 4096,
    distance_threshold: float = 0.02,
    seed: int = 0,
    mesh_metric_device: str = "cpu",
    render: bool = True,
    title: str = "Arbor condition evaluation",
    tile_resolution: int = 512,
    render_sample_count: int = 60000,
    save_gif: bool = False,
    gif_frames: int = 24,
    gif_duration_ms: int = 150,
) -> EvaluationResult:
    from .metrics import (
        add_sparse_surface_metrics,
        evaluate_constraint_following,
        flatten_metrics,
        load_mesh,
        load_sparse_surface,
    )
    from .rendering import render_evaluation_panel, render_orbit_gif

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_mesh = load_mesh(prediction_mesh)
    eval_result = evaluate_constraint_following(
        prediction_mesh=pred_mesh,
        hull_meshes=tuple(hull),
        avoidance_meshes=tuple(avoidance),
        touchable_meshes=tuple(touch),
        touchable_forbidden_meshes=tuple(touch_forbidden),
        source_mesh=source_mesh,
        resolution=int(resolution),
        num_surface_points=int(num_surface_points),
        distance_threshold=float(distance_threshold),
        seed=int(seed),
        mesh_metric_device=mesh_metric_device,
    )
    if sparse_structure:
        sparse_surface = load_sparse_surface(sparse_structure)
        add_sparse_surface_metrics(eval_result.metrics, sparse_surface, eval_result.targets)

    metadata = {
        "prediction_mesh": str(Path(prediction_mesh).expanduser().resolve()),
        "hull": [str(Path(path).expanduser().resolve()) for path in hull],
        "avoidance": [str(Path(path).expanduser().resolve()) for path in avoidance],
        "touch": [str(Path(path).expanduser().resolve()) for path in touch],
        "touch_forbidden": [str(Path(path).expanduser().resolve()) for path in touch_forbidden],
        "source_mesh": str(Path(source_mesh).expanduser().resolve()) if source_mesh else None,
        "sparse_structure": str(Path(sparse_structure).expanduser().resolve()) if sparse_structure else None,
        "resolution": int(resolution),
        "num_surface_points": int(num_surface_points),
        "distance_threshold": float(distance_threshold),
        "seed": int(seed),
        "mesh_metric_device": mesh_metric_device,
    }
    metrics_payload = {"metadata": metadata, "metrics": eval_result.metrics}
    metrics_path = _write_json(output_dir / "metrics.json", metrics_payload)
    flat_metrics_path = _write_json(output_dir / "metrics_flat.json", flatten_metrics(eval_result.metrics))

    panel_path = None
    gif_path = None
    if render:
        panel_path = render_evaluation_panel(
            prediction_mesh=pred_mesh,
            eval_result=eval_result,
            output_path=output_dir / "condition_panel.png",
            title=title,
            tile_resolution=int(tile_resolution),
            mesh_sample_count=int(render_sample_count),
        )
        if save_gif:
            gif_path = render_orbit_gif(
                prediction_mesh=pred_mesh,
                eval_result=eval_result,
                output_path=output_dir / "condition_orbit.gif",
                frame_resolution=int(tile_resolution),
                mesh_sample_count=int(render_sample_count),
                num_frames=int(gif_frames),
                duration_ms=int(gif_duration_ms),
            )

    return EvaluationResult(
        output_dir=output_dir,
        metrics_path=metrics_path,
        flat_metrics_path=flat_metrics_path,
        panel_path=panel_path,
        gif_path=gif_path,
        metrics=eval_result.metrics,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate and render Arbor condition following for a generated mesh.")
    parser.add_argument("--prediction", required=True, help="Generated mesh path, usually outputs/<example>/mesh.ply.")
    parser.add_argument("--hull", action="append", required=True, help="Hull constraint mesh. Repeat for multiple hulls.")
    parser.add_argument("--avoidance", action="append", default=[], help="Avoidance constraint mesh. Repeat for multiple avoidance meshes.")
    parser.add_argument("--touch", action="append", default=[], help="Touchable constraint mesh. Repeat for multiple touch meshes.")
    parser.add_argument("--touch-forbidden", action="append", default=[], help="Optional forbidden mesh for a touch constraint.")
    parser.add_argument("--reference-mesh", default="", help="Optional reference/GT mesh for additional comparison metrics.")
    parser.add_argument("--source-mesh", default="", help=argparse.SUPPRESS)
    parser.add_argument("--sparse-structure", default="", help="Optional ss_surface.npz artifact to score the sparse-structure support grid.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--num-surface-points", type=int, default=4096)
    parser.add_argument("--distance-threshold", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mesh-metric-device", default="cpu")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--title", default="Arbor condition evaluation")
    parser.add_argument("--tile-resolution", type=int, default=512)
    parser.add_argument("--render-sample-count", type=int, default=60000)
    parser.add_argument("--save-gif", action="store_true")
    parser.add_argument("--gif-frames", type=int, default=24)
    parser.add_argument("--gif-duration-ms", type=int, default=150)
    return parser


def _print_key_metrics(metrics: Mapping[str, Any]) -> None:
    def value(section: str, key: str) -> float | None:
        group = metrics.get(section)
        if isinstance(group, Mapping) and isinstance(group.get(key), (int, float)):
            return float(group[key])
        return None

    for label, section, key in (
        ("hull_surface_iou", "hull_surface", "iou"),
        ("hull_surface_recall", "hull_surface", "recall"),
        ("hull_surface_precision", "hull_surface", "precision"),
        ("avoidance_violation_rate", "avoidance", "violation_rate"),
        ("touchable_touch_rate", "touchable", "touch_rate"),
        ("source_mesh_fscore", "source_mesh", "fscore"),
    ):
        metric = value(section, key)
        if metric is not None:
            print(f"{label}={metric:.6f}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = evaluate_prediction(
        prediction_mesh=Path(args.prediction).expanduser().resolve(),
        hull=_paths(args.hull),
        avoidance=_paths(args.avoidance),
        touch=_paths(args.touch),
        touch_forbidden=_paths(args.touch_forbidden),
        source_mesh=Path(args.reference_mesh or args.source_mesh).expanduser().resolve() if (args.reference_mesh or args.source_mesh) else None,
        sparse_structure=Path(args.sparse_structure).expanduser().resolve() if args.sparse_structure else None,
        output_dir=args.output_dir,
        resolution=args.resolution,
        num_surface_points=args.num_surface_points,
        distance_threshold=args.distance_threshold,
        seed=args.seed,
        mesh_metric_device=args.mesh_metric_device,
        render=not args.no_render,
        title=args.title,
        tile_resolution=args.tile_resolution,
        render_sample_count=args.render_sample_count,
        save_gif=args.save_gif,
        gif_frames=args.gif_frames,
        gif_duration_ms=args.gif_duration_ms,
    )
    print(f"output_dir={result.output_dir}")
    print(f"metrics={result.metrics_path}")
    print(f"metrics_flat={result.flat_metrics_path}")
    if result.panel_path:
        print(f"panel={result.panel_path}")
    if result.gif_path:
        print(f"gif={result.gif_path}")
    _print_key_metrics(result.metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
