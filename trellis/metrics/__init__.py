from .geometry_constraint import (
    CORE_AVOIDANCE_METRICS,
    CORE_CONSTRAINT_METRICS,
    CORE_TOUCHABLE_METRICS,
    GAIN_CONSTRAINT_METRICS,
    GAIN_TOUCHABLE_METRICS,
    REDUCTION_AVOIDANCE_METRICS,
    REDUCTION_TOUCHABLE_METRICS,
    avoidance_binary_stats_tensor,
    avoidance_volume_stats_tensor,
    constraint_surface_loss,
    touchable_stats_tensor,
    constraint_surface_stats_tensor,
    evaluate_avoidance_binary_metrics,
    evaluate_avoidance_volume_metrics,
    evaluate_constraint_surface_binary_metrics,
    evaluate_constraint_surface_metrics,
    evaluate_touchable_metrics,
    get_snapshot_constraint_metric_descriptions as get_snapshot_voxel_constraint_metric_descriptions,
)
from .mesh_constraint import (
    CORE_MESH_SNAPSHOT_METRICS,
    CORE_MESH_VOXEL_SNAPSHOT_METRICS,
    GAIN_MESH_SNAPSHOT_METRICS,
    REDUCTION_MESH_SNAPSHOT_METRICS,
    evaluate_mesh_surface_metrics,
    get_snapshot_mesh_metric_descriptions,
    sample_mesh_surface_points,
)
from .decoder_eval import get_snapshot_decoder_eval_metric_descriptions


def get_snapshot_constraint_metric_descriptions():
    descriptions = {}
    descriptions.update(get_snapshot_voxel_constraint_metric_descriptions())
    descriptions.update(get_snapshot_mesh_metric_descriptions())
    descriptions.update(get_snapshot_decoder_eval_metric_descriptions())
    descriptions.update({
        'constraint_has_avoidance_frac': 'Fraction of batch items whose sampled constraint pack includes an avoidance target.',
        'constraint_has_touchable_frac': 'Fraction of batch items whose sampled constraint pack includes a touchable target.',
        'part_constraint_fallback_frac': 'Fraction of batch items that fell back from segmented parts to full-hull constraints.',
        'part_constraint_missing_segmented_frac': 'Fraction of batch items missing a segmented mesh source when building part-aware constraints.',
    })
    return descriptions

__all__ = [
    "CORE_CONSTRAINT_METRICS",
    "CORE_AVOIDANCE_METRICS",
    "CORE_TOUCHABLE_METRICS",
    "GAIN_CONSTRAINT_METRICS",
    "GAIN_TOUCHABLE_METRICS",
    "REDUCTION_AVOIDANCE_METRICS",
    "REDUCTION_TOUCHABLE_METRICS",
    "CORE_MESH_SNAPSHOT_METRICS",
    "CORE_MESH_VOXEL_SNAPSHOT_METRICS",
    "GAIN_MESH_SNAPSHOT_METRICS",
    "REDUCTION_MESH_SNAPSHOT_METRICS",
    "avoidance_binary_stats_tensor",
    "avoidance_volume_stats_tensor",
    "constraint_surface_loss",
    "touchable_stats_tensor",
    "constraint_surface_stats_tensor",
    "evaluate_avoidance_binary_metrics",
    "evaluate_avoidance_volume_metrics",
    "evaluate_constraint_surface_binary_metrics",
    "evaluate_constraint_surface_metrics",
    "evaluate_touchable_metrics",
    "evaluate_mesh_surface_metrics",
    "get_snapshot_constraint_metric_descriptions",
    "get_snapshot_mesh_metric_descriptions",
    "get_snapshot_decoder_eval_metric_descriptions",
    "sample_mesh_surface_points",
]
