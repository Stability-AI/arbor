from typing import Dict, Iterable, Optional, Sequence

import torch
import torch.nn.functional as F

from .geometry_constraint import evaluate_constraint_surface_binary_metrics


DEFAULT_MESH_THRESHOLDS = (0.02, 0.01, 0.005)
DEFAULT_BAND_RADII = (1, 2)


def _thr_tag(threshold: float) -> str:
    return f"thr{int(round(float(threshold) * 1000)):03d}"


def make_surface_band(surface: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return surface.bool()
    if surface.ndim == 3:
        x = surface.float().unsqueeze(0).unsqueeze(0)
        squeeze = True
    elif surface.ndim == 4:
        x = surface.float().unsqueeze(1)
        squeeze = False
    else:
        raise ValueError(f"surface must be [R,R,R] or [B,R,R,R], got {tuple(surface.shape)}")
    k = int(radius) * 2 + 1
    band = F.max_pool3d(x, kernel_size=k, stride=1, padding=int(radius)) > 0
    band = band.squeeze(1)
    return band[0] if squeeze else band


def evaluate_surface_metrics_for_res(
    pred_surface: torch.Tensor,
    target_surface: torch.Tensor,
    *,
    res: int,
    prefix: str,
) -> Dict[str, float]:
    stats = evaluate_constraint_surface_binary_metrics(
        pred_occupied=pred_surface.unsqueeze(0) if pred_surface.ndim == 3 else pred_surface,
        target_surface=target_surface.unsqueeze(0) if target_surface.ndim == 3 else target_surface,
    )
    return {
        f"{prefix}_surface_iou_{res}": stats["iou"],
        f"{prefix}_surface_coverage_{res}": stats["coverage"],
        f"{prefix}_surface_precision_{res}": stats["precision"],
        f"{prefix}_surface_bce_{res}": stats["surface_bce"],
    }


def evaluate_surface_band_metrics_for_res(
    pred_surface: torch.Tensor,
    target_surface: torch.Tensor,
    *,
    res: int,
    prefix: str,
    radii: Sequence[int] = DEFAULT_BAND_RADII,
) -> Dict[str, float]:
    pred_surface = pred_surface.bool()
    target_surface = target_surface.bool()
    metrics: Dict[str, float] = {}
    for radius in radii:
        band = make_surface_band(target_surface, int(radius)).bool()
        pred_band = pred_surface & band
        target_band = target_surface & band
        stats = evaluate_constraint_surface_binary_metrics(
            pred_occupied=pred_band.unsqueeze(0) if pred_band.ndim == 3 else pred_band,
            target_surface=target_band.unsqueeze(0) if target_band.ndim == 3 else target_band,
        )
        metrics.update(
            {
                f"{prefix}_band{int(radius)}_iou_{res}": stats["iou"],
                f"{prefix}_band{int(radius)}_coverage_{res}": stats["coverage"],
                f"{prefix}_band{int(radius)}_precision_{res}": stats["precision"],
                f"{prefix}_band{int(radius)}_bce_{res}": stats["surface_bce"],
            }
        )
    return metrics


def evaluate_geo_nogeo_effect_metrics(
    geo_surface: torch.Tensor,
    nogeo_surface: torch.Tensor,
    *,
    res: int,
    target_surface: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    geo_surface = geo_surface.bool()
    nogeo_surface = nogeo_surface.bool()
    stats = evaluate_constraint_surface_binary_metrics(
        pred_occupied=geo_surface.unsqueeze(0) if geo_surface.ndim == 3 else geo_surface,
        target_surface=nogeo_surface.unsqueeze(0) if nogeo_surface.ndim == 3 else nogeo_surface,
    )
    diff = (geo_surface ^ nogeo_surface).float()
    metrics = {
        f"geo_nogeo_surface_iou_{res}": stats["iou"],
        f"geo_nogeo_surface_coverage_{res}": stats["coverage"],
        f"geo_nogeo_surface_precision_{res}": stats["precision"],
        f"geo_nogeo_surface_bce_{res}": stats["surface_bce"],
        f"geo_nogeo_change_rate_{res}": float(diff.mean().item()),
    }
    if target_surface is not None:
        target_surface = target_surface.bool()
        band = make_surface_band(target_surface, 1).bool()
        denom = float(band.float().sum().item())
        if denom <= 0:
            boundary_change = 0.0
        else:
            boundary_change = float((diff * band.float()).sum().item() / denom)
        metrics[f"geo_nogeo_boundary_change_rate_{res}"] = boundary_change
    return metrics


def add_gain_and_reduction_metrics(
    metrics: Dict[str, float],
    *,
    geo_prefix: str,
    nogeo_prefix: str,
) -> Dict[str, float]:
    out = dict(metrics)
    for key, geo_value in list(metrics.items()):
        if not key.startswith(geo_prefix):
            continue
        suffix = key[len(geo_prefix):]
        nogeo_key = f"{nogeo_prefix}{suffix}"
        if nogeo_key not in metrics:
            continue
        sign = -1.0 if ("chamfer" in suffix or "violation" in suffix or "bce" in suffix) else 1.0
        out[f"mesh_gain{suffix}"] = sign * (float(geo_value) - float(metrics[nogeo_key]))
    return out


def get_snapshot_decoder_eval_metric_descriptions() -> Dict[str, str]:
    d: Dict[str, str] = {}
    for res in (128, 256, 512):
        d[f"geo_nogeo_surface_iou_{res}"] = f"IoU between geometry-conditioned and no-geometry decoded mesh surfaces after true mesh voxelization at {res}^3."
        d[f"geo_nogeo_surface_coverage_{res}"] = f"Coverage of the geometry-conditioned decoded mesh surface by the no-geometry decoded mesh surface at {res}^3."
        d[f"geo_nogeo_surface_precision_{res}"] = f"Precision of the geometry-conditioned decoded mesh surface relative to the no-geometry decoded mesh surface at {res}^3."
        d[f"geo_nogeo_surface_bce_{res}"] = f"Binary cross-entropy between hard geo and no-geo decoded mesh surfaces at {res}^3."
        d[f"geo_nogeo_change_rate_{res}"] = f"Fraction of all voxels changed between geo and no-geo decoded mesh surfaces at {res}^3."
        d[f"geo_nogeo_boundary_change_rate_{res}"] = f"Fraction of voxels changed between geo and no-geo decoded mesh surfaces inside a 1-voxel band around the target surface at {res}^3."
        for prefix in ("constraint", "gt"):
            for radius in DEFAULT_BAND_RADII:
                d[f"mesh_geo_{prefix}_band{radius}_iou_{res}"] = f"IoU between the geometry-conditioned decoded mesh surface and the {prefix} surface within a {radius}-voxel boundary band at {res}^3."
                d[f"mesh_geo_{prefix}_band{radius}_coverage_{res}"] = f"Coverage of the {prefix} surface by the geometry-conditioned decoded mesh within a {radius}-voxel boundary band at {res}^3."
                d[f"mesh_geo_{prefix}_band{radius}_precision_{res}"] = f"Precision of the geometry-conditioned decoded mesh within a {radius}-voxel boundary band around the {prefix} surface at {res}^3."
                d[f"mesh_geo_{prefix}_band{radius}_bce_{res}"] = f"Binary cross-entropy between geometry-conditioned decoded mesh occupancy and the {prefix} boundary band target at {res}^3."
                d[f"mesh_nogeo_{prefix}_band{radius}_iou_{res}"] = f"No-geometry counterpart of mesh_geo_{prefix}_band{radius}_iou_{res}."
                d[f"mesh_gain_{prefix}_band{radius}_iou_{res}"] = f"Improvement in {prefix} band-{radius} IoU at {res}^3: geo - no-geo."
    for thr in DEFAULT_MESH_THRESHOLDS:
        tag = _thr_tag(thr)
        d[f"mesh_geo_constraint_fscore_{tag}"] = f"Constraint-mesh F-score for geometry-conditioned prediction with sampled-surface threshold {thr:.3f}."
        d[f"mesh_geo_gt_fscore_{tag}"] = f"Ground-truth mesh F-score for geometry-conditioned prediction with sampled-surface threshold {thr:.3f}."
        d[f"mesh_nogeo_constraint_fscore_{tag}"] = f"Constraint-mesh F-score for paired no-geometry prediction with sampled-surface threshold {thr:.3f}."
        d[f"mesh_nogeo_gt_fscore_{tag}"] = f"Ground-truth mesh F-score for paired no-geometry prediction with sampled-surface threshold {thr:.3f}."
        d[f"mesh_gain_constraint_fscore_{tag}"] = f"Improvement in constraint-mesh F-score at threshold {thr:.3f}: geo - no-geo."
        d[f"mesh_gain_gt_fscore_{tag}"] = f"Improvement in ground-truth mesh F-score at threshold {thr:.3f}: geo - no-geo."
    return d
