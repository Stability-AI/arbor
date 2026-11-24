"""Fast mesh-surface metrics for SLAT geometry-conditioning evaluation."""

from typing import Dict, Optional

import torch


CORE_MESH_SNAPSHOT_METRICS = (
    "constraint_coverage",
    "constraint_precision",
    "constraint_fscore",
    "constraint_chamfer_l1",
    "gt_fscore",
    "gt_chamfer_l1",
)
CORE_MESH_VOXEL_SNAPSHOT_METRICS = (
    "constraint_surface_iou_64",
    "constraint_surface_coverage_64",
    "constraint_surface_precision_64",
    "constraint_surface_bce_64",
    "gt_surface_iou_64",
    "gt_surface_coverage_64",
    "gt_surface_precision_64",
    "gt_surface_bce_64",
)
GAIN_MESH_SNAPSHOT_METRICS = (
    "constraint_coverage",
    "constraint_precision",
    "constraint_fscore",
    "gt_fscore",
)
REDUCTION_MESH_SNAPSHOT_METRICS = (
    "constraint_chamfer_l1",
    "gt_chamfer_l1",
)


def _safe_empty_metric_dict(empty_distance: float = 1.0) -> Dict[str, float]:
    return {
        "coverage": 0.0,
        "precision": 0.0,
        "fscore": 0.0,
        "chamfer_l1": float(empty_distance),
        "chamfer_l2": float(empty_distance * empty_distance),
    }


def sample_mesh_surface_points(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    num_points: int,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    if vertices.ndim != 2 or vertices.shape[-1] != 3:
        raise ValueError(f"vertices must be [V,3], got {tuple(vertices.shape)}")
    if faces.ndim != 2 or faces.shape[-1] != 3:
        raise ValueError(f"faces must be [F,3], got {tuple(faces.shape)}")
    if vertices.shape[0] == 0 or faces.shape[0] == 0:
        return vertices.new_zeros((0, 3))

    tri = vertices[faces.long()]
    tri_vec0 = tri[:, 1] - tri[:, 0]
    tri_vec1 = tri[:, 2] - tri[:, 0]
    tri_areas = torch.linalg.norm(torch.cross(tri_vec0, tri_vec1, dim=-1), dim=-1) * 0.5
    area_sum = float(tri_areas.sum().item())

    if area_sum <= 0.0:
        if vertices.shape[0] == 0:
            return vertices.new_zeros((0, 3))
        sample_idx = torch.randint(
            low=0,
            high=vertices.shape[0],
            size=(num_points,),
            generator=generator,
            device=vertices.device,
        )
        return vertices[sample_idx]

    face_idx = torch.multinomial(
        tri_areas / tri_areas.sum(),
        num_samples=num_points,
        replacement=True,
        generator=generator,
    )
    tri = tri[face_idx]

    u = torch.rand(num_points, device=vertices.device, generator=generator)
    v = torch.rand(num_points, device=vertices.device, generator=generator)
    sqrt_u = torch.sqrt(u.clamp(min=1e-8))
    w0 = 1.0 - sqrt_u
    w1 = sqrt_u * (1.0 - v)
    w2 = sqrt_u * v
    return tri[:, 0] * w0[:, None] + tri[:, 1] * w1[:, None] + tri[:, 2] * w2[:, None]


def _min_pairwise_distances(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if source.shape[0] == 0 or target.shape[0] == 0:
        return source.new_full((source.shape[0],), 1.0)
    dists = torch.cdist(source.float().unsqueeze(0), target.float().unsqueeze(0), p=2.0).squeeze(0)
    return dists.min(dim=1).values


def evaluate_mesh_surface_metrics(
    pred_vertices: torch.Tensor,
    pred_faces: torch.Tensor,
    target_vertices: torch.Tensor,
    target_faces: torch.Tensor,
    *,
    num_points: int = 4096,
    threshold: float = 0.02,
    seed: int = 0,
) -> Dict[str, float]:
    if pred_vertices.shape[0] == 0 or pred_faces.shape[0] == 0:
        return _safe_empty_metric_dict()
    if target_vertices.shape[0] == 0 or target_faces.shape[0] == 0:
        return _safe_empty_metric_dict()

    device = pred_vertices.device
    gen_pred = torch.Generator(device=device)
    gen_tgt = torch.Generator(device=device)
    gen_pred.manual_seed(int(seed))
    gen_tgt.manual_seed(int(seed) + 1)

    pred_points = sample_mesh_surface_points(pred_vertices, pred_faces, num_points=num_points, generator=gen_pred)
    target_points = sample_mesh_surface_points(
        target_vertices.to(device=device),
        target_faces.to(device=device),
        num_points=num_points,
        generator=gen_tgt,
    )

    if pred_points.shape[0] == 0 or target_points.shape[0] == 0:
        return _safe_empty_metric_dict()

    d_t2p = _min_pairwise_distances(target_points, pred_points)
    d_p2t = _min_pairwise_distances(pred_points, target_points)

    coverage = float((d_t2p <= threshold).float().mean().item())
    precision = float((d_p2t <= threshold).float().mean().item())
    if coverage + precision <= 1e-8:
        fscore = 0.0
    else:
        fscore = float((2.0 * coverage * precision) / (coverage + precision))

    chamfer_l1 = float(0.5 * (d_t2p.mean() + d_p2t.mean()).item())
    chamfer_l2 = float(0.5 * ((d_t2p.square().mean()) + (d_p2t.square().mean())).item())

    return {
        "coverage": coverage,
        "precision": precision,
        "fscore": fscore,
        "chamfer_l1": chamfer_l1,
        "chamfer_l2": chamfer_l2,
    }


def get_snapshot_mesh_metric_descriptions() -> Dict[str, str]:
    return {
        "mesh_geo_constraint_coverage": "Fraction of sampled constraint-mesh surface points within the distance threshold of the geometry-conditioned prediction.",
        "mesh_geo_constraint_precision": "Fraction of sampled geometry-conditioned prediction surface points within the distance threshold of the constraint mesh.",
        "mesh_geo_constraint_fscore": "F-score between geometry-conditioned prediction and constraint mesh using thresholded sampled-surface distances.",
        "mesh_geo_constraint_chamfer_l1": "Bidirectional sampled-surface Chamfer-L1 distance between geometry-conditioned prediction and constraint mesh.",
        "mesh_geo_constraint_surface_iou_64": "IoU between the 64^3 voxelized geometry-conditioned decoded mesh surface and the constraint hull surface.",
        "mesh_geo_constraint_surface_coverage_64": "Fraction of 64^3 constraint hull surface voxels covered by the geometry-conditioned decoded mesh surface.",
        "mesh_geo_constraint_surface_precision_64": "Fraction of 64^3 geometry-conditioned decoded mesh surface voxels that lie on the constraint hull surface.",
        "mesh_geo_constraint_surface_bce_64": "Binary cross-entropy between hard 64^3 geometry-conditioned decoded mesh occupancy and the constraint hull surface (lower is better).",
        "mesh_geo_gt_fscore": "F-score between geometry-conditioned prediction and ground-truth mesh.",
        "mesh_geo_gt_chamfer_l1": "Bidirectional sampled-surface Chamfer-L1 distance between geometry-conditioned prediction and ground-truth mesh.",
        "mesh_geo_gt_surface_iou_64": "IoU between the 64^3 voxelized geometry-conditioned decoded mesh surface and the ground-truth mesh surface.",
        "mesh_geo_gt_surface_coverage_64": "Fraction of 64^3 ground-truth mesh surface voxels covered by the geometry-conditioned decoded mesh surface.",
        "mesh_geo_gt_surface_precision_64": "Fraction of 64^3 geometry-conditioned decoded mesh surface voxels that lie on the ground-truth mesh surface.",
        "mesh_geo_gt_surface_bce_64": "Binary cross-entropy between hard 64^3 geometry-conditioned decoded mesh occupancy and the ground-truth mesh surface (lower is better).",
        "mesh_nogeo_constraint_coverage": "Constraint coverage for the paired no-geometry SLAT prediction.",
        "mesh_nogeo_constraint_precision": "Constraint precision for the paired no-geometry SLAT prediction.",
        "mesh_nogeo_constraint_fscore": "Constraint F-score for the paired no-geometry SLAT prediction.",
        "mesh_nogeo_constraint_chamfer_l1": "Constraint Chamfer-L1 distance for the paired no-geometry SLAT prediction.",
        "mesh_nogeo_constraint_surface_iou_64": "IoU between the 64^3 voxelized no-geometry decoded mesh surface and the constraint hull surface.",
        "mesh_nogeo_constraint_surface_coverage_64": "Fraction of 64^3 constraint hull surface voxels covered by the paired no-geometry decoded mesh surface.",
        "mesh_nogeo_constraint_surface_precision_64": "Fraction of 64^3 no-geometry decoded mesh surface voxels that lie on the constraint hull surface.",
        "mesh_nogeo_constraint_surface_bce_64": "Binary cross-entropy between hard 64^3 no-geometry decoded mesh occupancy and the constraint hull surface (lower is better).",
        "mesh_nogeo_gt_fscore": "Ground-truth mesh F-score for the paired no-geometry SLAT prediction.",
        "mesh_nogeo_gt_chamfer_l1": "Ground-truth mesh Chamfer-L1 distance for the paired no-geometry SLAT prediction.",
        "mesh_nogeo_gt_surface_iou_64": "IoU between the 64^3 voxelized no-geometry decoded mesh surface and the ground-truth mesh surface.",
        "mesh_nogeo_gt_surface_coverage_64": "Fraction of 64^3 ground-truth mesh surface voxels covered by the paired no-geometry decoded mesh surface.",
        "mesh_nogeo_gt_surface_precision_64": "Fraction of 64^3 no-geometry decoded mesh surface voxels that lie on the ground-truth mesh surface.",
        "mesh_nogeo_gt_surface_bce_64": "Binary cross-entropy between hard 64^3 no-geometry decoded mesh occupancy and the ground-truth mesh surface (lower is better).",
        "mesh_gain_constraint_coverage": "Improvement in constraint coverage: geo - no-geo.",
        "mesh_gain_constraint_precision": "Improvement in constraint precision: geo - no-geo.",
        "mesh_gain_constraint_fscore": "Improvement in constraint F-score: geo - no-geo.",
        "mesh_gain_gt_fscore": "Improvement in ground-truth mesh F-score: geo - no-geo.",
        "mesh_reduction_constraint_chamfer_l1": "Reduction in constraint Chamfer-L1 distance: no-geo - geo.",
        "mesh_reduction_gt_chamfer_l1": "Reduction in ground-truth mesh Chamfer-L1 distance: no-geo - geo.",
    }
