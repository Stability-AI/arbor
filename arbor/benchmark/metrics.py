"""Geometry terms of the Arbor benchmark (CPU only: numpy, scipy, open3d).

All meshes live in the object frame: z-up, inside the cube [-0.5, 0.5]^3. A generated ``mesh.ply`` is
scored as written by ``ArborPipeline.run`` (no re-centering or re-scaling), exactly like the paper.

Terms (one value per object):
  hull_recall      share of the hull's surface voxels (64^3) that the object's surface voxels also occupy
  avoid_score      depth score of the deepest intrusion into the avoid volume (1 = no real intrusion)
  avoid_respected  at most 0.1% of the object's surface lies deeper than 1/128 inside the avoid volume
  volume_score     min/max of the object's and the ground truth's solid voxel counts (64^3)
  touch_respected  every touch patch is reached within 1/64, and no more than 0.1% of the surface goes
                   more than 1/64 past the patch into its forbidden region (if the patch has one)

Implementation notes, so numbers match the paper evaluator:
* Surface voxels use open3d ``VoxelGrid.create_from_triangle_mesh_within_bounds`` on the cleaned mesh.
* Avoid/touch use 200,000 area-uniform surface points (open3d, random seed 0) of the mesh as read
  (not cleaned), and inside tests at the centres of a 256^3 grid (open3d occupancy, 5 rays, majority).
* The solid used for volume: voxels whose centre is within half a voxel diagonal of the surface,
  one closing step with a 3x3x3 ball, then hole filling (scipy).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

HULL_RES = 64
VOL_RES = 64
REGION_RES = 256
NUM_POINTS = 200_000
TAU = 1.0 / 128          # depth tolerance for avoid
TOUCH_BAND = 1.0 / 64    # reach / crossing band for touch
VIOLATION_SHARE = 1e-3   # 0.1% of surface points
OCCUPANCY_RAYS = 5
# Threads per open3d raycasting scene (0 = all cores). scripts/benchmark/score.py sets 1 per worker process.
RAYCAST_THREADS = int(os.environ.get("ARBOR_BENCH_RAYCAST_THREADS", "0"))


def _o3d():
    import open3d as o3d

    return o3d


# ------------------------------------------------------------------------------------------------
# Meshes
# ------------------------------------------------------------------------------------------------


def read_mesh(path: str | Path):
    """Mesh as stored (used for point sampling, distance queries and volume)."""
    return _o3d().io.read_triangle_mesh(str(path))


def clean_mesh(mesh):
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    return mesh


def load_clean_mesh(path: str | Path):
    """Mesh as the evaluator loads predictions and constraints for voxel metrics and renders."""
    return clean_mesh(read_mesh(path))


def raycasting_scene(mesh):
    o3d = _o3d()
    sc = o3d.t.geometry.RaycastingScene(nthreads=RAYCAST_THREADS)
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return sc


def is_empty(mesh) -> bool:
    return mesh is None or len(mesh.vertices) == 0 or len(mesh.triangles) == 0


def merge_meshes(meshes: Sequence):
    o3d = _o3d()
    V, F, off = [], [], 0
    for m in meshes:
        v, f = np.asarray(m.vertices), np.asarray(m.triangles)
        if v.size == 0 or f.size == 0:
            continue
        V.append(v); F.append(f + off); off += len(v)
    out = o3d.geometry.TriangleMesh()
    if V:
        out.vertices = o3d.utility.Vector3dVector(np.vstack(V))
        out.triangles = o3d.utility.Vector3iVector(np.vstack(F))
    return out


def sample_surface_points(mesh, n: int = NUM_POINTS, seed: int = 0) -> np.ndarray:
    o3d = _o3d()
    if is_empty(mesh):
        return np.zeros((0, 3))
    o3d.utility.random.seed(seed)
    return np.asarray(mesh.sample_points_uniformly(n).points)


# ------------------------------------------------------------------------------------------------
# Voxel helpers
# ------------------------------------------------------------------------------------------------


def voxelize_surface(mesh, resolution: int) -> np.ndarray:
    """Boolean [R,R,R] grid of voxels touched by the mesh surface, over [-0.5, 0.5]^3."""
    o3d = _o3d()
    occ = np.zeros((resolution,) * 3, bool)
    if is_empty(mesh):
        return occ
    grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        mesh, voxel_size=1.0 / float(resolution), min_bound=[-0.5, -0.5, -0.5], max_bound=[0.5, 0.5, 0.5])
    vox = grid.get_voxels()
    if len(vox) == 0:
        return occ
    idx = np.clip(np.asarray([v.grid_index for v in vox], dtype=np.int64), 0, resolution - 1)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return occ


def _grid_centres(resolution: int) -> np.ndarray:
    return (np.arange(resolution, dtype=np.float32) + 0.5) / resolution - 0.5


def solid_voxels(mesh, resolution: int = VOL_RES) -> np.ndarray:
    """Solid used by the volume term (robust to open and double-walled surfaces)."""
    o3d = _o3d()
    from scipy import ndimage

    if is_empty(mesh):
        return np.zeros((resolution,) * 3, bool)
    ax = _grid_centres(resolution)
    pts = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    scene = raycasting_scene(mesh)
    d = scene.compute_distance(o3d.core.Tensor(pts)).numpy().reshape((resolution,) * 3)
    s = np.pad(d <= np.sqrt(3) / 2 / resolution, 2)
    c = ndimage.binary_closing(s, np.ones((3, 3, 3), bool), iterations=1)[2:-2, 2:-2, 2:-2]
    return ndimage.binary_fill_holes(c)


def inside_region(meshes: Sequence, resolution: int = REGION_RES) -> np.ndarray:
    """Union of the volumes enclosed by the meshes' connected components, at voxel centres.

    Each connected component is tested separately (open3d occupancy, majority over 5 rays) inside its
    own bounding box, so open or overlapping pieces do not cancel each other.
    """
    o3d = _o3d()
    ax = _grid_centres(resolution)
    R = np.zeros((resolution,) * 3, bool)
    for m in meshes:
        if is_empty(m):
            continue
        tri, _, _ = m.cluster_connected_triangles()
        tri = np.asarray(tri)
        V, T = np.asarray(m.vertices), np.asarray(m.triangles)
        for c in np.unique(tri):
            sub = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(T[tri == c]))
            sub.remove_unreferenced_vertices()
            lo, hi = np.asarray(sub.get_min_bound()), np.asarray(sub.get_max_bound())
            idx = [np.where((ax >= lo[k] - 1e-6) & (ax <= hi[k] + 1e-6))[0] for k in range(3)]
            if any(len(i) == 0 for i in idx):
                continue
            g = np.stack(np.meshgrid(ax[idx[0]], ax[idx[1]], ax[idx[2]], indexing="ij"), -1).reshape(-1, 3)
            sc = raycasting_scene(sub)
            occ = sc.compute_occupancy(o3d.core.Tensor(g), nsamples=OCCUPANCY_RAYS).numpy() > 0.5
            blk = R[idx[0][0]:idx[0][-1] + 1, idx[1][0]:idx[1][-1] + 1, idx[2][0]:idx[2][-1] + 1]
            blk |= occ.reshape(blk.shape)
    return R


def region_depth(R: np.ndarray) -> np.ndarray:
    """Distance (cube units) of each inside voxel centre to the region boundary."""
    from scipy import ndimage

    res = R.shape[0]
    return ndimage.distance_transform_edt(R).astype(np.float32) / res - 0.5 / res


def _point_depths(points: np.ndarray, R: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per point: inside the region (and inside the cube), and the region depth at its voxel."""
    res = R.shape[0]
    ij = np.clip(np.floor((points + 0.5) * res).astype(int), 0, res - 1)
    inside = R[ij[:, 0], ij[:, 1], ij[:, 2]] & ~(np.abs(points) > 0.5).any(1)
    return inside, depth[ij[:, 0], ij[:, 1], ij[:, 2]]


# ------------------------------------------------------------------------------------------------
# Terms
# ------------------------------------------------------------------------------------------------


def hull_recall(pred_clean, hull_meshes_clean: Sequence, resolution: int = HULL_RES) -> float:
    """|S_pred ∩ S_hull| / |S_hull| over surface voxels."""
    target = voxelize_surface(merge_meshes(hull_meshes_clean), resolution)
    pred = voxelize_surface(pred_clean, resolution)
    return float((pred & target).sum() / max(1, int(target.sum())))


def volume_score(pred_solid_voxels: int, gt_solid_voxels: int) -> float:
    a, b = int(pred_solid_voxels), int(gt_solid_voxels)
    if a == b == 0:
        return 1.0
    if min(a, b) == 0:
        return 0.0
    return min(a, b) / max(a, b)


@dataclass
class AvoidResult:
    score: float          # depth score in [0, 1]
    respected: bool       # share of points deeper than TAU <= 0.1%
    q: float              # 99.9th percentile intrusion depth
    region_depth: float   # deepest point of the avoid region
    penetration: float    # share of surface points deeper than TAU


def avoid_terms(points: np.ndarray, avoid_meshes: Sequence, R: np.ndarray | None = None) -> AvoidResult:
    """Depth score: q = 99.9th percentile of surface-point depth inside the avoid region (0 outside),
    D = deepest region depth; 1 if q <= 1/128, else 1 - (q - 1/128) / (D - 1/128), clipped to [0, 1]."""
    if R is None:
        R = inside_region(avoid_meshes)
    depth = region_depth(R)
    D = float(depth[R].max()) if R.any() else 0.0
    if len(points) == 0 or not R.any():
        q, pen = 0.0, 0.0
    else:
        inside, d = _point_depths(points, R, depth)
        q = float(np.quantile(np.where(inside, d, 0.0), 0.999))
        pen = float((inside & (d > TAU)).mean())
    if q <= TAU:
        s = 1.0
    elif D <= TAU:
        s = 0.0
    else:
        s = 1.0 - min(1.0, (q - TAU) / (D - TAU))
    return AvoidResult(score=s, respected=pen <= VIOLATION_SHARE, q=q, region_depth=D, penetration=pen)


@dataclass
class TouchResult:
    respected: bool
    reach_dist: list[float] = field(default_factory=list)       # per patch: closest approach
    crossed_share: list[float | None] = field(default_factory=list)  # per patch: share past the band


def touch_terms(pred_raw, points: np.ndarray, touch_meshes: Sequence, forbidden_meshes: Sequence) -> TouchResult:
    """Every patch reached within 1/64 (closest of 2,000 patch samples, open3d seed 1) and no patch's
    forbidden region entered more than 1/64 deep by more than 0.1% of the surface points."""
    o3d = _o3d()
    empty = is_empty(pred_raw)
    if not empty:
        sc = raycasting_scene(pred_raw)
    res = TouchResult(respected=True)
    for patch, forb in zip(touch_meshes, forbidden_meshes):
        o3d.utility.random.seed(1)
        q = np.asarray(patch.sample_points_uniformly(2000).points, np.float32)
        dmin = float(sc.compute_distance(o3d.core.Tensor(q)).numpy().min()) if not empty else float("inf")
        crossed = None
        if forb is not None:
            R = inside_region([forb])
            if empty:
                crossed = 0.0
            else:
                inside, d = _point_depths(points, R, region_depth(R))
                crossed = float((inside & (d > TOUCH_BAND)).mean())
        res.reach_dist.append(dmin)
        res.crossed_share.append(crossed)
        if dmin > TOUCH_BAND or (crossed is not None and crossed > VIOLATION_SHARE):
            res.respected = False
    return res


# ------------------------------------------------------------------------------------------------
# One object
# ------------------------------------------------------------------------------------------------


def score_geometry(mesh_path: str | Path | None, sample) -> dict:
    """All geometry terms for one generated mesh and one benchmark sample (see data.Sample).

    A missing mesh is scored as an empty object (hull 0, volume 0, avoid/touch on no surface).
    """
    o3d = _o3d()
    if mesh_path is not None and Path(mesh_path).is_file():
        raw = read_mesh(mesh_path)
    else:
        raw = o3d.geometry.TriangleMesh()
    clean = clean_mesh(o3d.geometry.TriangleMesh(raw))
    out: dict = {"id": sample.id, "mesh_missing": mesh_path is None or not Path(mesh_path).is_file(),
                 "empty": is_empty(raw)}
    out["hull"] = hull_recall(clean, [load_clean_mesh(p) for p in sample.hull])
    out["pred_solid_voxels_r64"] = int(solid_voxels(raw).sum())
    out["volume"] = volume_score(out["pred_solid_voxels_r64"], sample.gt_solid_voxels_r64)
    pts = sample_surface_points(raw) if (sample.has_avoidance or sample.has_touch) else None
    if sample.has_avoidance:
        a = avoid_terms(pts, [load_clean_mesh(p) for p in sample.avoidance])
        out.update(avoid=a.score, avoid_respected=a.respected, avoid_q=a.q, avoid_region_depth=a.region_depth,
                   avoid_penetration=a.penetration)
    if sample.has_touch:
        t = touch_terms(raw, pts, [read_mesh(p) for p in sample.touch],
                        [read_mesh(p) if p is not None else None for p in sample.touch_forbidden])
        out.update(touch_respected=t.respected, touch_reach_dist=t.reach_dist, touch_crossed_share=t.crossed_share)
    return out
