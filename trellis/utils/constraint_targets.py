from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import open3d as o3d
import torch



CANONICAL_MIN = np.array([-0.5, -0.5, -0.5], dtype=np.float32)
CANONICAL_MAX = np.array([0.5, 0.5, 0.5], dtype=np.float32)
TAG_COLORS = {
    "hull": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "avoidance": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "touchable": np.array([1.0, 0.75, 0.0], dtype=np.float64),
}


def merge_meshes_o3d(meshes: list, preserve_vertex_colors: bool = False) -> o3d.geometry.TriangleMesh:
    if not meshes:
        return o3d.geometry.TriangleMesh()

    merged = o3d.geometry.TriangleMesh()
    all_verts, all_faces, all_colors = [], [], []
    voff = 0

    for mesh in meshes:
        verts = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.triangles)
        if verts.shape[0] == 0 or faces.shape[0] == 0:
            continue

        all_verts.append(verts)
        all_faces.append(faces + voff)

        if preserve_vertex_colors:
            if mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(mesh.vertices):
                colors = np.asarray(mesh.vertex_colors, dtype=np.float64)
            else:
                colors = np.full((verts.shape[0], 3), 0.7, dtype=np.float64)
            all_colors.append(colors)

        voff += len(verts)

    if len(all_verts) == 0:
        return o3d.geometry.TriangleMesh()

    merged.vertices = o3d.utility.Vector3dVector(np.vstack(all_verts))
    merged.triangles = o3d.utility.Vector3iVector(np.vstack(all_faces))

    if preserve_vertex_colors and len(all_colors) > 0:
        merged.vertex_colors = o3d.utility.Vector3dVector(np.vstack(all_colors))

    return merged


def mesh_empty(mesh: Optional[o3d.geometry.TriangleMesh]) -> bool:
    return mesh is None or (not mesh.has_vertices()) or len(mesh.vertices) == 0 or len(mesh.triangles) == 0


def voxelize_mesh_surface(mesh: o3d.geometry.TriangleMesh, resolution: int) -> torch.Tensor:
    occ = torch.zeros((resolution, resolution, resolution), dtype=torch.bool)
    if mesh_empty(mesh):
        return occ

    voxel_size = 1.0 / float(resolution)
    voxel_grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        mesh,
        voxel_size=voxel_size,
        min_bound=CANONICAL_MIN.tolist(),
        max_bound=CANONICAL_MAX.tolist(),
    )
    voxels = voxel_grid.get_voxels()
    if len(voxels) == 0:
        return occ

    indices = np.asarray([v.grid_index for v in voxels], dtype=np.int64)
    indices = np.clip(indices, 0, resolution - 1)
    occ[indices[:, 0], indices[:, 1], indices[:, 2]] = True
    return occ


def voxelize_mesh_occupancy(mesh: o3d.geometry.TriangleMesh, resolution: int) -> torch.Tensor:
    occ = torch.zeros((resolution, resolution, resolution), dtype=torch.bool)
    if mesh_empty(mesh):
        return occ
    try:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        axis = (np.arange(resolution, dtype=np.float32) + 0.5) / float(resolution) - 0.5
        points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        occ = scene.compute_occupancy(o3d.core.Tensor(points, dtype=o3d.core.Dtype.Float32)).numpy()
        return torch.from_numpy(occ.reshape(resolution, resolution, resolution) > 0.5)
    except Exception:
        return voxelize_mesh_surface(mesh, resolution)


def _extract_constraint_components(geometry_constraint: Optional[Dict]) -> List[Dict]:
    if not isinstance(geometry_constraint, dict):
        return []
    comps = geometry_constraint.get("components")
    if not isinstance(comps, list):
        return []

    out = []
    for comp in comps:
        if not isinstance(comp, dict):
            continue
        mesh = comp.get("mesh")
        if mesh_empty(mesh):
            continue
        out.append(
            {
                "name": str(comp.get("name", "")),
                "tag": str(comp.get("tag", "hull")).lower(),
                "mesh": mesh,
                "aux": comp.get("aux", {}) if isinstance(comp.get("aux"), dict) else {},
            }
        )
    return out


def split_constraint_components_by_tag(geometry_constraint: Optional[Dict]) -> Dict[str, List[Dict]]:
    groups = {
        "hull": [],
        "avoidance": [],
        "touchable": [],
    }
    for comp in _extract_constraint_components(geometry_constraint):
        if comp["tag"] == "avoidance":
            groups["avoidance"].append(comp)
        elif comp["tag"] == "touchable":
            groups["touchable"].append(comp)
        else:
            groups["hull"].append(comp)
    return groups


def split_constraint_components(geometry_constraint: Optional[Dict]) -> Tuple[List[Dict], List[Dict]]:
    groups = split_constraint_components_by_tag(geometry_constraint)
    return groups["hull"], groups["avoidance"]


def merge_component_meshes(components: Sequence[Dict], preserve_vertex_colors: bool = False) -> o3d.geometry.TriangleMesh:
    meshes = [comp["mesh"] for comp in components if not mesh_empty(comp.get("mesh"))]
    if len(meshes) == 0:
        return o3d.geometry.TriangleMesh()
    return merge_meshes_o3d(meshes, preserve_vertex_colors=preserve_vertex_colors)


def _paint_mesh(mesh: o3d.geometry.TriangleMesh, color: np.ndarray) -> o3d.geometry.TriangleMesh:
    painted = o3d.geometry.TriangleMesh(mesh)
    if mesh_empty(painted):
        return painted
    painted.paint_uniform_color(color.tolist())
    return painted


def build_tag_colored_constraint_mesh(geometry_constraint: Optional[Dict]) -> o3d.geometry.TriangleMesh:
    components = _extract_constraint_components(geometry_constraint)
    if len(components) == 0:
        merged = geometry_constraint.get("mesh") if isinstance(geometry_constraint, dict) else None
        if mesh_empty(merged):
            return o3d.geometry.TriangleMesh()
        return _paint_mesh(merged, TAG_COLORS["hull"])

    colored = []
    for comp in components:
        tag = comp["tag"]
        color = TAG_COLORS.get(tag, TAG_COLORS["hull"])
        colored.append(_paint_mesh(comp["mesh"], color))
    return merge_component_meshes([{"mesh": mesh} for mesh in colored], preserve_vertex_colors=True)


def extract_avoidance_aabbs(geometry_constraint: Optional[Dict]) -> List[Tuple[np.ndarray, np.ndarray]]:
    aabbs: List[Tuple[np.ndarray, np.ndarray]] = []
    for comp in _extract_constraint_components(geometry_constraint):
        if comp["tag"] != "avoidance":
            continue
        aux = comp.get("aux", {})
        raw = aux.get("aabbs")
        if raw is None:
            raw = aux.get("aabb")
        if not isinstance(raw, list):
            continue
        for entry in raw:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                continue
            min_b = np.asarray(entry[0], dtype=np.float32)
            max_b = np.asarray(entry[1], dtype=np.float32)
            if min_b.shape != (3,) or max_b.shape != (3,):
                continue
            aabbs.append((min_b, max_b))
    return aabbs


def extract_touchable_forbidden_meshes(geometry_constraint: Optional[Dict]) -> List[o3d.geometry.TriangleMesh]:
    forbidden = []
    for comp in _extract_constraint_components(geometry_constraint):
        if comp["tag"] != "touchable":
            continue
        aux = comp.get("aux", {})
        forbidden_mesh = aux.get("forbidden_mesh")
        if mesh_empty(forbidden_mesh):
            continue
        forbidden.append(o3d.geometry.TriangleMesh(forbidden_mesh))
    return forbidden


def _coords_for_aabb_volume(
    min_bound: np.ndarray,
    max_bound: np.ndarray,
    resolution: int,
) -> Tuple[np.ndarray, np.ndarray]:
    grid_min = np.floor((np.asarray(min_bound, dtype=np.float32) + 0.5) * float(resolution)).astype(np.int64)
    grid_max = np.ceil((np.asarray(max_bound, dtype=np.float32) + 0.5) * float(resolution)).astype(np.int64) - 1
    grid_min = np.clip(grid_min, 0, resolution - 1)
    grid_max = np.clip(grid_max, 0, resolution - 1)
    return grid_min, grid_max


def build_avoidance_volume(aabbs: Sequence[Tuple[np.ndarray, np.ndarray]], resolution: int) -> torch.Tensor:
    volume = torch.zeros((resolution, resolution, resolution), dtype=torch.bool)
    for min_bound, max_bound in aabbs:
        grid_min, grid_max = _coords_for_aabb_volume(min_bound, max_bound, resolution)
        if np.any(grid_max < grid_min):
            continue
        volume[
            int(grid_min[0]) : int(grid_max[0]) + 1,
            int(grid_min[1]) : int(grid_max[1]) + 1,
            int(grid_min[2]) : int(grid_max[2]) + 1,
        ] = True
    return volume


def build_constraint_eval_targets(
    geometry_constraint: Optional[Dict],
    resolution: int,
) -> Dict[str, object]:
    groups = split_constraint_components_by_tag(geometry_constraint)
    hull_components = groups["hull"]
    avoidance_components = groups["avoidance"]
    touchable_components = groups["touchable"]
    hull_mesh = merge_component_meshes(hull_components)
    avoidance_mesh = merge_component_meshes(avoidance_components)
    touchable_mesh = merge_component_meshes(touchable_components)
    avoidance_aabbs = extract_avoidance_aabbs(geometry_constraint)
    touchable_forbidden_meshes = extract_touchable_forbidden_meshes(geometry_constraint)
    touchable_forbidden_mesh = merge_meshes_o3d(touchable_forbidden_meshes) if touchable_forbidden_meshes else o3d.geometry.TriangleMesh()
    avoidance_mesh_volume = voxelize_mesh_occupancy(avoidance_mesh, resolution=resolution)
    avoidance_aabb_volume = build_avoidance_volume(avoidance_aabbs, resolution=resolution)
    touchable_forbidden_volume = voxelize_mesh_occupancy(touchable_forbidden_mesh, resolution=resolution)

    return {
        "hull_components": hull_components,
        "avoidance_components": avoidance_components,
        "touchable_components": touchable_components,
        "hull_mesh": hull_mesh,
        "avoidance_mesh": avoidance_mesh,
        "touchable_mesh": touchable_mesh,
        "colored_mesh": build_tag_colored_constraint_mesh(geometry_constraint),
        "hull_surface": voxelize_mesh_surface(hull_mesh, resolution=resolution),
        "avoidance_surface": voxelize_mesh_surface(avoidance_mesh, resolution=resolution),
        "avoidance_volume": avoidance_mesh_volume | avoidance_aabb_volume,
        "touchable_surface": voxelize_mesh_surface(touchable_mesh, resolution=resolution),
        "touchable_forbidden_volume": touchable_forbidden_volume,
        "avoidance_aabbs": [
            (min_bound.copy(), max_bound.copy())
            for min_bound, max_bound in avoidance_aabbs
        ],
    }
