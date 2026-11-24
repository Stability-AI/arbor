from typing import Dict

import torch
import torch.nn.functional as F


CORE_CONSTRAINT_METRICS = ("iou", "coverage", "precision", "surface_bce")
GAIN_CONSTRAINT_METRICS = ("iou", "coverage")
CORE_AVOIDANCE_METRICS = ("violation_rate",)
REDUCTION_AVOIDANCE_METRICS = ("violation_rate",)
CORE_TOUCHABLE_METRICS = ("touch_rate", "violation_rate")
GAIN_TOUCHABLE_METRICS = ("touch_rate",)
REDUCTION_TOUCHABLE_METRICS = ("violation_rate",)


def _prepare_surface_tensors(
    pred_logits: torch.Tensor,
    target_surface: torch.Tensor,
):
    if pred_logits.ndim != 4:
        raise ValueError(f"pred_logits must be [B,R,R,R], got {tuple(pred_logits.shape)}")

    target = target_surface.to(pred_logits.device)
    if target.ndim != 4:
        raise ValueError(f"target_surface must be [B,R,R,R], got {tuple(target.shape)}")

    return pred_logits, (target > 0)


def constraint_surface_stats_tensor(
    pred_logits: torch.Tensor,
    target_surface: torch.Tensor,
    threshold: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Per-batch tensor metrics for geometry constraint following.

    Returned tensors are shape [B] and can be reduced/logged or used in custom
    losses without losing gradients.
    """
    pred_logits, target = _prepare_surface_tensors(pred_logits, target_surface)

    pred_prob = torch.sigmoid(pred_logits)
    pred_hard = pred_logits > threshold

    inter = (pred_hard & target).float().sum(dim=(1, 2, 3))
    pred_count = pred_hard.float().sum(dim=(1, 2, 3))
    target_count = target.float().sum(dim=(1, 2, 3))
    union = (pred_hard | target).float().sum(dim=(1, 2, 3))

    eps = 1e-6
    coverage = inter / torch.clamp(target_count, min=1.0)
    precision = inter / torch.clamp(pred_count, min=1.0)
    iou = inter / torch.clamp(union, min=1.0)

    inter_soft = (pred_prob * target.float()).sum(dim=(1, 2, 3))
    union_soft = (pred_prob + target.float() - pred_prob * target.float()).sum(dim=(1, 2, 3))
    soft_iou = inter_soft / (union_soft + eps)
    bce = F.binary_cross_entropy_with_logits(
        pred_logits,
        target.float(),
        reduction="none",
    ).mean(dim=(1, 2, 3))

    target_activation = (pred_logits * target.float()).sum(dim=(1, 2, 3)) / torch.clamp(target_count, min=1.0)

    return {
        "coverage": coverage,
        "precision": precision,
        "iou": iou,
        "soft_iou": soft_iou,
        "surface_bce": bce,
        "target_activation": target_activation,
        "target_voxels": target_count,
        "pred_voxels": pred_count,
    }


def constraint_surface_loss(
    pred_logits: torch.Tensor,
    target_surface: torch.Tensor,
    loss_type: str = "bce",
    reduction: str = "mean",
) -> torch.Tensor:
    """Loss helpers to reuse geometry metrics directly during training."""
    stats = constraint_surface_stats_tensor(pred_logits, target_surface)

    if loss_type == "bce":
        loss = stats["surface_bce"]
    elif loss_type == "soft_iou":
        loss = 1.0 - stats["soft_iou"]
    elif loss_type == "hybrid":
        loss = stats["surface_bce"] + (1.0 - stats["soft_iou"])
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    if reduction == "none":
        return loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    raise ValueError(f"Unknown reduction: {reduction}")


def evaluate_constraint_surface_metrics(
    pred_logits: torch.Tensor,
    target_surface: torch.Tensor,
    threshold: float = 0.0,
) -> Dict[str, float]:
    """Evaluate geometric constraint adherence on dense `64^3` surface grids."""
    stats = constraint_surface_stats_tensor(
        pred_logits=pred_logits,
        target_surface=target_surface,
        threshold=threshold,
    )
    return {k: float(v.mean().item()) for k, v in stats.items()}


def _prepare_surface_binary_tensors(
    pred_occupied: torch.Tensor,
    target_surface: torch.Tensor,
):
    pred = pred_occupied.to(dtype=torch.bool)
    if pred.ndim != 4:
        raise ValueError(f"pred_occupied must be [B,R,R,R], got {tuple(pred.shape)}")

    target = target_surface.to(pred.device)
    if target.ndim != 4:
        raise ValueError(f"target_surface must be [B,R,R,R], got {tuple(target.shape)}")

    return pred, (target > 0)


def constraint_surface_binary_stats_tensor(
    pred_occupied: torch.Tensor,
    target_surface: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Per-batch voxel metrics for hard occupancy predictions.

    This is used for decoded-mesh snapshot evaluation where we only have a
    voxelized surface occupancy, not dense model logits.
    """
    pred_hard, target = _prepare_surface_binary_tensors(pred_occupied, target_surface)

    eps = 1e-4
    pred_prob = pred_hard.float() * (1.0 - 2.0 * eps) + eps

    inter = (pred_hard & target).float().sum(dim=(1, 2, 3))
    pred_count = pred_hard.float().sum(dim=(1, 2, 3))
    target_count = target.float().sum(dim=(1, 2, 3))
    union = (pred_hard | target).float().sum(dim=(1, 2, 3))

    coverage = inter / torch.clamp(target_count, min=1.0)
    precision = inter / torch.clamp(pred_count, min=1.0)
    iou = inter / torch.clamp(union, min=1.0)

    inter_soft = (pred_prob * target.float()).sum(dim=(1, 2, 3))
    union_soft = (pred_prob + target.float() - pred_prob * target.float()).sum(dim=(1, 2, 3))
    soft_iou = inter_soft / (union_soft + 1e-6)
    bce = F.binary_cross_entropy(
        pred_prob,
        target.float(),
        reduction="none",
    ).mean(dim=(1, 2, 3))

    target_activation = (pred_prob * target.float()).sum(dim=(1, 2, 3)) / torch.clamp(target_count, min=1.0)

    return {
        "coverage": coverage,
        "precision": precision,
        "iou": iou,
        "soft_iou": soft_iou,
        "surface_bce": bce,
        "target_activation": target_activation,
        "target_voxels": target_count,
        "pred_voxels": pred_count,
    }


def evaluate_constraint_surface_binary_metrics(
    pred_occupied: torch.Tensor,
    target_surface: torch.Tensor,
) -> Dict[str, float]:
    """Evaluate hard occupancy against a target surface on a dense voxel grid."""
    stats = constraint_surface_binary_stats_tensor(
        pred_occupied=pred_occupied,
        target_surface=target_surface,
    )
    return {k: float(v.mean().item()) for k, v in stats.items()}


def _prepare_avoidance_tensors(
    pred_occupied: torch.Tensor,
    avoidance_volume: torch.Tensor,
):
    pred = pred_occupied.to(dtype=torch.bool)
    avoid = avoidance_volume.to(pred.device)
    if pred.ndim != 4:
        raise ValueError(f"pred_occupied must be [B,R,R,R], got {tuple(pred.shape)}")
    if avoid.ndim != 4:
        raise ValueError(f"avoidance_volume must be [B,R,R,R], got {tuple(avoid.shape)}")
    return pred, (avoid > 0)


def avoidance_binary_stats_tensor(
    pred_occupied: torch.Tensor,
    avoidance_volume: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    pred, avoid = _prepare_avoidance_tensors(pred_occupied, avoidance_volume)

    violation = (pred & avoid).float().sum(dim=(1, 2, 3))
    avoid_count = avoid.float().sum(dim=(1, 2, 3))
    pred_count = pred.float().sum(dim=(1, 2, 3))

    violation_rate = violation / torch.clamp(avoid_count, min=1.0)
    violation_share = violation / torch.clamp(pred_count, min=1.0)

    return {
        "violation_rate": violation_rate,
        "violation_share": violation_share,
        "violation_voxels": violation,
        "avoidance_voxels": avoid_count,
    }


def avoidance_volume_stats_tensor(
    pred_logits: torch.Tensor,
    avoidance_volume: torch.Tensor,
    threshold: float = 0.0,
) -> Dict[str, torch.Tensor]:
    pred_occupied = pred_logits > threshold
    stats = avoidance_binary_stats_tensor(
        pred_occupied=pred_occupied,
        avoidance_volume=avoidance_volume,
    )

    avoid = avoidance_volume.to(pred_logits.device).float()
    avoid_count = torch.clamp(stats["avoidance_voxels"], min=1.0)
    stats["avoidance_activation"] = (pred_logits * avoid).sum(dim=(1, 2, 3)) / avoid_count
    return stats


def evaluate_avoidance_binary_metrics(
    pred_occupied: torch.Tensor,
    avoidance_volume: torch.Tensor,
) -> Dict[str, float]:
    stats = avoidance_binary_stats_tensor(
        pred_occupied=pred_occupied,
        avoidance_volume=avoidance_volume,
    )
    return {k: float(v.mean().item()) for k, v in stats.items()}


def evaluate_avoidance_volume_metrics(
    pred_logits: torch.Tensor,
    avoidance_volume: torch.Tensor,
    threshold: float = 0.0,
) -> Dict[str, float]:
    stats = avoidance_volume_stats_tensor(
        pred_logits=pred_logits,
        avoidance_volume=avoidance_volume,
        threshold=threshold,
    )
    return {k: float(v.mean().item()) for k, v in stats.items()}


def _prepare_touchable_tensors(
    pred_logits: torch.Tensor,
    touchable_surface: torch.Tensor,
    touchable_forbidden_volume: torch.Tensor,
):
    if pred_logits.ndim != 4:
        raise ValueError(f"pred_logits must be [B,R,R,R], got {tuple(pred_logits.shape)}")
    surface = touchable_surface.to(pred_logits.device)
    forbidden = touchable_forbidden_volume.to(pred_logits.device)
    if surface.ndim != 4:
        raise ValueError(f"touchable_surface must be [B,R,R,R], got {tuple(surface.shape)}")
    if forbidden.ndim != 4:
        raise ValueError(f"touchable_forbidden_volume must be [B,R,R,R], got {tuple(forbidden.shape)}")
    return pred_logits, (surface > 0), (forbidden > 0)


def touchable_stats_tensor(
    pred_logits: torch.Tensor,
    touchable_surface: torch.Tensor,
    touchable_forbidden_volume: torch.Tensor,
    threshold: float = 0.0,
) -> Dict[str, torch.Tensor]:
    pred_logits, surface, forbidden = _prepare_touchable_tensors(
        pred_logits,
        touchable_surface,
        touchable_forbidden_volume,
    )
    pred_occ = pred_logits > threshold
    surface_count = surface.float().sum(dim=(1, 2, 3))
    forbidden_count = forbidden.float().sum(dim=(1, 2, 3))
    touch_voxels = (pred_occ & surface).float().sum(dim=(1, 2, 3))
    violation_voxels = (pred_occ & forbidden).float().sum(dim=(1, 2, 3))
    touch_rate = touch_voxels / torch.clamp(surface_count, min=1.0)
    violation_rate = violation_voxels / torch.clamp(forbidden_count, min=1.0)
    touch_activation = (pred_logits * surface.float()).sum(dim=(1, 2, 3)) / torch.clamp(surface_count, min=1.0)
    forbidden_activation = (pred_logits * forbidden.float()).sum(dim=(1, 2, 3)) / torch.clamp(forbidden_count, min=1.0)
    contact_score = 0.5 * (touch_rate + (1.0 - violation_rate))
    return {
        "touch_rate": touch_rate,
        "violation_rate": violation_rate,
        "contact_score": contact_score,
        "touch_voxels": touch_voxels,
        "touchable_surface_voxels": surface_count,
        "touchable_forbidden_voxels": forbidden_count,
        "touch_activation": touch_activation,
        "forbidden_activation": forbidden_activation,
    }


def evaluate_touchable_metrics(
    pred_logits: torch.Tensor,
    touchable_surface: torch.Tensor,
    touchable_forbidden_volume: torch.Tensor,
    threshold: float = 0.0,
) -> Dict[str, float]:
    stats = touchable_stats_tensor(
        pred_logits=pred_logits,
        touchable_surface=touchable_surface,
        touchable_forbidden_volume=touchable_forbidden_volume,
        threshold=threshold,
    )
    return {k: float(v.mean().item()) for k, v in stats.items()}


def get_snapshot_constraint_metric_descriptions() -> Dict[str, str]:
    """Human-readable metric descriptions for snapshot logging dashboards."""
    descriptions = {
        "constraint_geo_iou": "IoU between geometry-conditioned prediction and constraint surface voxels (64^3).",
        "constraint_geo_coverage": "Fraction of constraint voxels covered by geometry-conditioned prediction (recall on constraint).",
        "constraint_geo_precision": "Fraction of predicted voxels that lie on constraint surface for geometry-conditioned prediction.",
        "constraint_geo_surface_bce": "Voxel BCE between geometry-conditioned occupancy logits and constraint surface target (lower is better).",
        "constraint_nogeo_iou": "IoU between no-geometry prediction and constraint surface voxels (64^3).",
        "constraint_nogeo_coverage": "Fraction of constraint voxels covered by no-geometry prediction.",
        "constraint_nogeo_precision": "Fraction of no-geometry predicted voxels that lie on constraint surface.",
        "constraint_nogeo_surface_bce": "Voxel BCE between no-geometry occupancy logits and constraint surface target (lower is better).",
        "constraint_gain_iou": "Geometry gain in IoU: constraint_geo_iou - constraint_nogeo_iou.",
        "constraint_gain_coverage": "Geometry gain in coverage: constraint_geo_coverage - constraint_nogeo_coverage.",
        "gt_surface_geo_iou": "IoU between geometry-conditioned prediction and decoded GT sparse-structure occupancy at snapshot resolution.",
        "gt_surface_geo_coverage": "Fraction of decoded GT occupied voxels covered by the geometry-conditioned prediction.",
        "gt_surface_geo_precision": "Fraction of geometry-conditioned predicted voxels that overlap decoded GT occupancy.",
        "gt_surface_geo_surface_bce": "Voxel BCE between geometry-conditioned occupancy logits and decoded GT occupancy.",
        "gt_surface_nogeo_iou": "IoU between no-geometry prediction and decoded GT sparse-structure occupancy at snapshot resolution.",
        "gt_surface_nogeo_coverage": "Fraction of decoded GT occupied voxels covered by the no-geometry prediction.",
        "gt_surface_nogeo_precision": "Fraction of no-geometry predicted voxels that overlap decoded GT occupancy.",
        "gt_surface_nogeo_surface_bce": "Voxel BCE between no-geometry occupancy logits and decoded GT occupancy.",
        "gt_surface_gain_iou": "Geometry gain in GT-surface IoU: gt_surface_geo_iou - gt_surface_nogeo_iou.",
        "gt_surface_gain_coverage": "Geometry gain in GT-surface coverage: gt_surface_geo_coverage - gt_surface_nogeo_coverage.",
        "avoidance_geo_violation_rate": "Fraction of avoidance-volume voxels occupied by the geometry-conditioned prediction (lower is better).",
        "avoidance_nogeo_violation_rate": "Fraction of avoidance-volume voxels occupied by the paired no-geometry prediction.",
        "avoidance_reduction_violation_rate": "Reduction in avoidance-volume occupancy: avoidance_nogeo_violation_rate - avoidance_geo_violation_rate.",
        "touchable_geo_touch_rate": "Fraction of touchable target-surface voxels contacted by the geometry-conditioned prediction (higher is better).",
        "touchable_nogeo_touch_rate": "Fraction of touchable target-surface voxels contacted by the paired no-geometry prediction.",
        "touchable_gain_touch_rate": "Geometry gain in touchable contact rate: touchable_geo_touch_rate - touchable_nogeo_touch_rate.",
        "touchable_geo_violation_rate": "Fraction of touchable outward forbidden voxels occupied by the geometry-conditioned prediction (lower is better).",
        "touchable_nogeo_violation_rate": "Fraction of touchable outward forbidden voxels occupied by the paired no-geometry prediction.",
        "touchable_reduction_violation_rate": "Reduction in touchable forbidden-volume occupancy: touchable_nogeo_violation_rate - touchable_geo_violation_rate.",
        "mesh_geo_avoidance_violation_rate_64": "Fraction of 64^3 avoidance-volume voxels touched by the geometry-conditioned decoded mesh surface.",
        "mesh_nogeo_avoidance_violation_rate_64": "Fraction of 64^3 avoidance-volume voxels touched by the paired no-geometry decoded mesh surface.",
        "mesh_reduction_avoidance_violation_rate_64": "Reduction in decoded-mesh avoidance violation at 64^3: mesh_nogeo_avoidance_violation_rate_64 - mesh_geo_avoidance_violation_rate_64.",
        "mesh_geo_touchable_touch_rate_64": "Fraction of 64^3 touchable surface voxels contacted by the geometry-conditioned decoded mesh surface.",
        "mesh_nogeo_touchable_touch_rate_64": "Fraction of 64^3 touchable surface voxels contacted by the paired no-geometry decoded mesh surface.",
        "mesh_gain_touchable_touch_rate_64": "Geometry gain in decoded-mesh touchable contact rate at 64^3.",
        "mesh_geo_touchable_violation_rate_64": "Fraction of 64^3 touchable forbidden voxels touched by the geometry-conditioned decoded mesh surface.",
        "mesh_nogeo_touchable_violation_rate_64": "Fraction of 64^3 touchable forbidden voxels touched by the paired no-geometry decoded mesh surface.",
        "mesh_reduction_touchable_violation_rate_64": "Reduction in decoded-mesh touchable forbidden-volume occupancy at 64^3.",
    }
    return descriptions
