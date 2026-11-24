from __future__ import annotations

from collections import deque
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import open3d as o3d
try:
    from scipy import ndimage as _scipy_ndimage
except Exception:  # pragma: no cover - optional fast path
    _scipy_ndimage = None

from ..utils.render_utils import merge_meshes_o3d

CANONICAL_MIN = np.array([-0.5, -0.5, -0.5], dtype=np.float32)
CANONICAL_MAX = np.array([0.5, 0.5, 0.5], dtype=np.float32)
EXTERIOR_VIEW_DIRECTIONS = np.asarray(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, 1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, -1.0, -1.0],
    ],
    dtype=np.float32,
)
EXTERIOR_VIEW_DIRECTIONS /= np.linalg.norm(EXTERIOR_VIEW_DIRECTIONS, axis=1, keepdims=True)


def mesh_empty(mesh: Optional[o3d.geometry.TriangleMesh]) -> bool:
    return mesh is None or (not mesh.has_vertices()) or len(mesh.vertices) == 0 or len(mesh.triangles) == 0


def hard_edge_triangle_mesh(mesh: Optional[o3d.geometry.TriangleMesh]) -> o3d.geometry.TriangleMesh:
    """Duplicate vertices per face so flat primitives keep face-consistent normals."""
    if mesh_empty(mesh):
        return o3d.geometry.TriangleMesh()

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    if verts.shape[0] == 0 or tris.shape[0] == 0:
        return o3d.geometry.TriangleMesh()

    tri_verts = verts[tris].reshape(-1, 3)
    tri_indices = np.arange(tri_verts.shape[0], dtype=np.int64).reshape(-1, 3)
    tri_normals = triangle_normals(verts, tris)
    if tri_normals.shape[0] == 0:
        tri_normals = np.zeros((tris.shape[0], 3), dtype=np.float32)
    vertex_normals = np.repeat(tri_normals.astype(np.float32, copy=False), 3, axis=0)

    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(tri_verts.astype(np.float64, copy=False))
    out.triangles = o3d.utility.Vector3iVector(tri_indices.astype(np.int32, copy=False))
    out.vertex_normals = o3d.utility.Vector3dVector(vertex_normals.astype(np.float64, copy=False))
    out.triangle_normals = o3d.utility.Vector3dVector(tri_normals.astype(np.float64, copy=False))
    return out


def get_constraint_cache(context: Optional[dict]) -> dict:
    if isinstance(context, dict):
        cache = context.get("_constraint_cache")
        if not isinstance(cache, dict):
            cache = {}
            context["_constraint_cache"] = cache
        return cache
    return {}


def triangle_arrays(mesh: o3d.geometry.TriangleMesh) -> Tuple[np.ndarray, np.ndarray]:
    if mesh_empty(mesh):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int64)
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    if verts.ndim != 2 or tris.ndim != 2:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int64)
    return verts, tris


def triangle_areas(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    if tris.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)


def triangle_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    if tris.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    denom = np.linalg.norm(normals, axis=1, keepdims=True)
    denom = np.clip(denom, 1e-12, None)
    return normals / denom


def triangle_centroids(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    if tris.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    return (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0


def triangle_adjacency(tris: np.ndarray) -> List[List[int]]:
    n = int(tris.shape[0])
    if n == 0:
        return []

    tri_ids = np.repeat(np.arange(n, dtype=np.int64), 3)
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
    edges = np.sort(edges.astype(np.int64, copy=False), axis=1)

    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges = edges[order]
    tri_ids = tri_ids[order]

    change = np.any(np.diff(edges, axis=0) != 0, axis=1)
    starts = np.concatenate(([0], np.nonzero(change)[0] + 1))
    ends = np.concatenate((starts[1:], [edges.shape[0]]))

    adj = [set() for _ in range(n)]
    for s, e in zip(starts, ends):
        ids = np.unique(tri_ids[s:e])
        if ids.size <= 1:
            continue
        for tri in ids:
            for nb in ids:
                if tri != nb:
                    adj[int(tri)].add(int(nb))
    return [sorted(row) for row in adj]


def connected_components_from_adjacency(
    adjacency: Sequence[Sequence[int]],
    *,
    allowed_mask: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    n = len(adjacency)
    if n == 0:
        return []
    if allowed_mask is None:
        allowed_mask = np.ones((n,), dtype=bool)
    seen = np.zeros((n,), dtype=bool)
    components: List[np.ndarray] = []
    for start in range(n):
        if seen[start] or (not allowed_mask[start]):
            continue
        queue = [int(start)]
        seen[start] = True
        head = 0
        out = []
        while head < len(queue):
            u = queue[head]
            head += 1
            out.append(u)
            for v in adjacency[u]:
                if allowed_mask[v] and (not seen[v]):
                    seen[v] = True
                    queue.append(int(v))
        components.append(np.asarray(out, dtype=np.int64))
    return components


def dilate_triangle_mask(adjacency: Sequence[Sequence[int]], mask: np.ndarray, steps: int = 1) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(0, int(steps))):
        expanded = out.copy()
        active = np.flatnonzero(out)
        for tri in active:
            for nb in adjacency[int(tri)]:
                expanded[int(nb)] = True
        out = expanded
    return out


def visible_vertex_mask_from_mesh(
    mesh: o3d.geometry.TriangleMesh,
    *,
    view_scale: float = 2.4,
    include_diagonals: bool = True,
) -> np.ndarray:
    verts, _ = triangle_arrays(mesh)
    if verts.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    directions = EXTERIOR_VIEW_DIRECTIONS if include_diagonals else EXTERIOR_VIEW_DIRECTIONS[:6]
    bounds_min = verts.min(axis=0)
    bounds_max = verts.max(axis=0)
    center = 0.5 * (bounds_min + bounds_max)
    diag = float(np.linalg.norm(bounds_max - bounds_min))
    radius = max(diag * float(view_scale), 1e-3)
    viewpoints = center[None, :] + directions * radius

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(verts.astype(np.float64, copy=False))
    visible = np.zeros((verts.shape[0],), dtype=bool)
    for viewpoint in viewpoints:
        _, point_ids = pcd.hidden_point_removal(viewpoint.astype(np.float64), radius * 2.5)
        if len(point_ids) == 0:
            continue
        visible[np.asarray(point_ids, dtype=np.int64)] = True
    return visible


def visible_triangle_mask_from_mesh(
    mesh: o3d.geometry.TriangleMesh,
    *,
    min_visible_vertices: int = 2,
    expand_steps: int = 1,
    view_scale: float = 2.4,
) -> np.ndarray:
    verts, tris = triangle_arrays(mesh)
    if tris.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    visible_vertices = visible_vertex_mask_from_mesh(mesh, view_scale=view_scale)
    tri_visible_counts = visible_vertices[tris].sum(axis=1)
    mask = tri_visible_counts >= int(min_visible_vertices)
    if expand_steps > 0 and np.any(mask):
        adjacency = triangle_adjacency(tris)
        mask = dilate_triangle_mask(adjacency, mask, steps=int(expand_steps))
    return mask


def _mesh_cache_signature(mesh: o3d.geometry.TriangleMesh) -> tuple:
    verts, tris = triangle_arrays(mesh)
    if verts.shape[0] == 0 or tris.shape[0] == 0:
        return ("empty",)
    bounds_min = tuple(np.round(verts.min(axis=0).astype(np.float64), 5).tolist())
    bounds_max = tuple(np.round(verts.max(axis=0).astype(np.float64), 5).tolist())
    return (int(verts.shape[0]), int(tris.shape[0]), bounds_min, bounds_max)


def _camera_up(direction: np.ndarray) -> np.ndarray:
    direction = np.asarray(direction, dtype=np.float32)
    up = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(direction, up))) > 0.92:
        up = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    up = up - direction * float(np.dot(direction, up))
    norm = float(np.linalg.norm(up))
    if norm <= 1e-8:
        return np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    return up / norm


def visible_triangle_mask_from_raycast(
    mesh: o3d.geometry.TriangleMesh,
    *,
    context: Optional[dict] = None,
    width_px: int = 56,
    height_px: int = 56,
    view_scale: float = 2.4,
    expand_steps: int = 1,
    include_diagonals: bool = True,
) -> np.ndarray:
    verts, tris = triangle_arrays(mesh)
    if tris.shape[0] == 0:
        return np.zeros((0,), dtype=bool)

    cache = get_constraint_cache(context)
    cache_key = (
        "raycast_visible",
        _mesh_cache_signature(mesh),
        int(width_px),
        int(height_px),
        round(float(view_scale), 4),
        int(expand_steps),
        bool(include_diagonals),
    )
    cached = cache.get(cache_key)
    if isinstance(cached, np.ndarray) and cached.shape == (tris.shape[0],):
        return cached.copy()

    directions = EXTERIOR_VIEW_DIRECTIONS if include_diagonals else EXTERIOR_VIEW_DIRECTIONS[:6]
    try:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        bounds_min = verts.min(axis=0)
        bounds_max = verts.max(axis=0)
        center = 0.5 * (bounds_min + bounds_max)
        diag = float(np.linalg.norm(bounds_max - bounds_min))
        view_distance = max(diag * float(view_scale), 1e-3)
        visible = np.zeros((tris.shape[0],), dtype=bool)
        for direction in directions:
            eye = center + direction.astype(np.float32) * view_distance
            rays = scene.create_rays_pinhole(
                fov_deg=55.0,
                center=center.astype(np.float32),
                eye=eye.astype(np.float32),
                up=_camera_up(direction),
                width_px=int(width_px),
                height_px=int(height_px),
            )
            hits = scene.cast_rays(rays)
            t_hit = hits["t_hit"].numpy().reshape(-1)
            tri_ids = hits["primitive_ids"].numpy().reshape(-1)
            valid = np.isfinite(t_hit)
            if not np.any(valid):
                continue
            tri_ids = tri_ids[valid].astype(np.int64, copy=False)
            tri_ids = tri_ids[tri_ids >= 0]
            if tri_ids.size == 0:
                continue
            visible[np.unique(tri_ids)] = True
    except Exception:
        visible = visible_triangle_mask_from_mesh(
            mesh,
            min_visible_vertices=2,
            expand_steps=0,
            view_scale=view_scale,
        )

    if expand_steps > 0 and np.any(visible):
        adjacency = triangle_adjacency(tris)
        visible = dilate_triangle_mask(adjacency, visible, steps=int(expand_steps))
    cache[cache_key] = visible.copy()
    return visible


def submesh_from_triangle_indices(verts: np.ndarray, tris: np.ndarray, indices: Sequence[int]) -> o3d.geometry.TriangleMesh:
    tri_idx = np.asarray(indices, dtype=np.int64)
    if tri_idx.size == 0:
        return o3d.geometry.TriangleMesh()
    sub_tris = tris[tri_idx]
    used = np.unique(sub_tris.reshape(-1))
    remap = np.full((verts.shape[0],), -1, dtype=np.int64)
    remap[used] = np.arange(used.shape[0], dtype=np.int64)

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts[used])
    mesh.triangles = o3d.utility.Vector3iVector(remap[sub_tris])
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    return mesh


def merge_meshes(meshes: Sequence[o3d.geometry.TriangleMesh], preserve_vertex_colors: bool = False) -> o3d.geometry.TriangleMesh:
    valid = [mesh for mesh in meshes if not mesh_empty(mesh)]
    if len(valid) == 0:
        return o3d.geometry.TriangleMesh()
    return merge_meshes_o3d(valid, preserve_vertex_colors=preserve_vertex_colors)


def subsample_mesh_faces(mesh: o3d.geometry.TriangleMesh, max_faces: int) -> o3d.geometry.TriangleMesh:
    verts, tris = triangle_arrays(mesh)
    if tris.shape[0] <= int(max_faces):
        return mesh
    idx = np.linspace(0, tris.shape[0] - 1, num=int(max_faces), dtype=np.int64)
    tris_sub = tris[idx]
    used = np.unique(tris_sub.reshape(-1))
    remap = np.full((verts.shape[0],), -1, dtype=np.int64)
    remap[used] = np.arange(used.shape[0], dtype=np.int64)
    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(verts[used])
    out.triangles = o3d.utility.Vector3iVector(remap[tris_sub])
    return out


def prepare_mesh_for_fast_constraint(
    mesh: o3d.geometry.TriangleMesh,
    max_faces: Optional[int],
) -> tuple[o3d.geometry.TriangleMesh, bool, int]:
    input_faces = int(np.asarray(mesh.triangles).shape[0]) if not mesh_empty(mesh) else 0
    if max_faces is None or input_faces <= int(max_faces):
        working = o3d.geometry.TriangleMesh(mesh)
        simplified = False
    else:
        working = subsample_mesh_faces(mesh, int(max_faces))
        simplified = True
    working.remove_degenerate_triangles()
    working.remove_duplicated_triangles()
    working.remove_unreferenced_vertices()
    return working, simplified, input_faces


def prepare_mesh_for_constraint(
    mesh: o3d.geometry.TriangleMesh,
    max_faces: Optional[int],
    *,
    use_exterior_shell: bool = False,
    shell_resolution: int = 56,
    shell_dilation_steps: int = 1,
) -> tuple[o3d.geometry.TriangleMesh, bool, int]:
    input_faces = int(np.asarray(mesh.triangles).shape[0]) if not mesh_empty(mesh) else 0
    if max_faces is None or input_faces <= int(max_faces):
        working = o3d.geometry.TriangleMesh(mesh)
        simplified = False
    else:
        working = o3d.geometry.TriangleMesh(mesh)
        simplified = False
        try:
            working = working.simplify_quadric_decimation(int(max_faces))
            simplified = True
        except Exception:
            working = subsample_mesh_faces(working, int(max_faces))
    working.remove_degenerate_triangles()
    working.remove_duplicated_triangles()
    working.remove_unreferenced_vertices()
    if use_exterior_shell and not mesh_empty(working):
        shell_mesh, shell_applied = filter_mesh_to_exterior_shell(
            working,
            resolution=int(shell_resolution),
            dilation_steps=int(shell_dilation_steps),
        )
        if shell_applied and not mesh_empty(shell_mesh):
            working = shell_mesh
    return working, simplified, input_faces


def _sample_surface_points_with_face_ids(
    verts: np.ndarray,
    tris: np.ndarray,
    areas: np.ndarray,
    *,
    target_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = tris.shape[0]
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    target_points = max(int(target_points), n)
    counts = np.ones((n,), dtype=np.int64)
    remaining = target_points - n
    if remaining > 0:
        safe_areas = np.clip(areas.astype(np.float64), 1e-12, None)
        weights = safe_areas / float(safe_areas.sum())
        raw = weights * float(remaining)
        extra = np.floor(raw).astype(np.int64)
        counts += extra
        leftover = remaining - int(extra.sum())
        if leftover > 0:
            residual_order = np.argsort(-(raw - extra), kind="mergesort")
            counts[residual_order[:leftover]] += 1

    rng = np.random.default_rng(0)
    points = []
    face_ids = []
    for tri_idx, count in enumerate(counts.tolist()):
        if count <= 0:
            continue
        tri = tris[tri_idx]
        a = verts[tri[0]]
        b = verts[tri[1]]
        c = verts[tri[2]]
        uv = rng.random((count, 2), dtype=np.float32)
        sqrt_u = np.sqrt(uv[:, :1])
        bary = np.concatenate(
            [
                1.0 - sqrt_u,
                sqrt_u * (1.0 - uv[:, 1:2]),
                sqrt_u * uv[:, 1:2],
            ],
            axis=1,
        )
        tri_points = (
            bary[:, [0]] * a[None, :]
            + bary[:, [1]] * b[None, :]
            + bary[:, [2]] * c[None, :]
        )
        points.append(tri_points.astype(np.float32, copy=False))
        face_ids.append(np.full((count,), tri_idx, dtype=np.int64))
    return np.concatenate(points, axis=0), np.concatenate(face_ids, axis=0)


def _batched_visible_face_mask(
    verts: np.ndarray,
    tris: np.ndarray,
    *,
    view_scale: float,
    distance_tolerance: float,
) -> np.ndarray:
    del distance_tolerance
    if tris.shape[0] == 0:
        return np.zeros((0,), dtype=bool)

    areas = triangle_areas(verts, tris)
    sample_points, sample_face_ids = _sample_surface_points_with_face_ids(
        verts,
        tris,
        areas,
        target_points=max(3072, int(3 * tris.shape[0])),
    )
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(sample_points.astype(np.float64, copy=False))

    bounds_min = verts.min(axis=0)
    bounds_max = verts.max(axis=0)
    center = 0.5 * (bounds_min + bounds_max)
    diag = float(np.linalg.norm(bounds_max - bounds_min))
    radius = max(diag * float(view_scale), 1e-3)
    viewpoints = center[None, :] + EXTERIOR_VIEW_DIRECTIONS * radius

    visible = np.zeros((tris.shape[0],), dtype=bool)
    for viewpoint in viewpoints:
        _, point_ids = pcd.hidden_point_removal(viewpoint.astype(np.float64), radius * 2.5)
        if len(point_ids) == 0:
            continue
        visible[np.unique(sample_face_ids[np.asarray(point_ids, dtype=np.int64)])] = True
    return visible


def filter_mesh_to_visible_faces(
    mesh: o3d.geometry.TriangleMesh,
    *,
    min_selected_faces: int = 24,
    expansion_steps: int = 1,
    view_scale: float = 2.4,
) -> tuple[o3d.geometry.TriangleMesh, bool]:
    if mesh_empty(mesh):
        return o3d.geometry.TriangleMesh(), False
    verts, tris = triangle_arrays(mesh)
    if tris.shape[0] == 0:
        return o3d.geometry.TriangleMesh(), False

    bounds_min = verts.min(axis=0)
    bounds_max = verts.max(axis=0)
    diag = float(np.linalg.norm(bounds_max - bounds_min))
    tolerance = max(2e-3 * diag, 5e-4)
    visible = _batched_visible_face_mask(
        verts,
        tris,
        view_scale=float(view_scale),
        distance_tolerance=float(tolerance),
    )
    if expansion_steps > 0 and np.any(visible):
        adjacency = triangle_adjacency(tris)
        visible = dilate_triangle_mask(adjacency, visible, steps=int(expansion_steps))
    selected = np.flatnonzero(visible).astype(np.int64)
    if selected.shape[0] < max(int(min_selected_faces), int(0.06 * tris.shape[0])):
        return o3d.geometry.TriangleMesh(mesh), False
    return submesh_from_triangle_indices(verts, tris, selected), True


def grid_indices_from_points(points: np.ndarray, resolution: int) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    coords = np.floor((points + 0.5) * float(resolution)).astype(np.int64)
    return np.clip(coords, 0, resolution - 1)


def flood_fill_exterior_empty(occupied: np.ndarray) -> np.ndarray:
    occupied = np.asarray(occupied, dtype=bool)
    if occupied.ndim != 3:
        raise ValueError(f"occupied must be 3D, got {occupied.shape}")
    padded_occ = np.pad(occupied, 1, mode="constant", constant_values=False)
    empty = ~padded_occ
    seed = np.zeros_like(empty, dtype=bool)
    max_x = empty.shape[0] - 1
    max_y = empty.shape[1] - 1
    max_z = empty.shape[2] - 1
    seed[0, 0, 0] = True
    seed[0, 0, max_z] = True
    seed[0, max_y, 0] = True
    seed[0, max_y, max_z] = True
    seed[max_x, 0, 0] = True
    seed[max_x, 0, max_z] = True
    seed[max_x, max_y, 0] = True
    seed[max_x, max_y, max_z] = True
    seed &= empty
    if _scipy_ndimage is not None:
        structure = np.zeros((3, 3, 3), dtype=bool)
        structure[1, 1, 1] = True
        structure[0, 1, 1] = True
        structure[2, 1, 1] = True
        structure[1, 0, 1] = True
        structure[1, 2, 1] = True
        structure[1, 1, 0] = True
        structure[1, 1, 2] = True
        exterior = _scipy_ndimage.binary_propagation(seed, structure=structure, mask=empty)
    else:
        exterior = np.zeros_like(empty, dtype=bool)
        start_coords = np.argwhere(seed)
        queue = deque((int(x), int(y), int(z)) for x, y, z in start_coords)
        for x, y, z in queue:
            exterior[x, y, z] = True
        neighbors = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
        while queue:
            x, y, z = queue.popleft()
            for dx, dy, dz in neighbors:
                nx = x + dx
                ny = y + dy
                nz = z + dz
                if nx < 0 or ny < 0 or nz < 0 or nx >= empty.shape[0] or ny >= empty.shape[1] or nz >= empty.shape[2]:
                    continue
                if exterior[nx, ny, nz] or (not empty[nx, ny, nz]):
                    continue
                exterior[nx, ny, nz] = True
                queue.append((nx, ny, nz))
    return exterior[1:-1, 1:-1, 1:-1]


def exterior_surface_voxels_from_mesh(mesh: o3d.geometry.TriangleMesh, resolution: int) -> np.ndarray:
    occupied = voxelize_mesh_occupancy(mesh, resolution) | voxelize_mesh_surface(mesh, resolution)
    if not occupied.any():
        return np.zeros_like(occupied, dtype=bool)
    exterior_empty = flood_fill_exterior_empty(occupied)
    return occupied & dilate_binary_mask(exterior_empty, steps=1, connectivity=6)


def exterior_shell_face_mask(
    mesh: o3d.geometry.TriangleMesh,
    *,
    resolution: int = 56,
    dilation_steps: int = 1,
) -> np.ndarray:
    if mesh_empty(mesh):
        return np.zeros((0,), dtype=bool)
    verts, tris = triangle_arrays(mesh)
    if tris.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    shell = exterior_surface_voxels_from_mesh(mesh, int(resolution))
    if dilation_steps > 0:
        shell = dilate_binary_mask(shell, steps=int(dilation_steps), connectivity=6)
    centroids = triangle_centroids(verts, tris)
    coords = grid_indices_from_points(centroids, int(resolution))
    return shell[coords[:, 0], coords[:, 1], coords[:, 2]].astype(bool, copy=False)


def filter_mesh_to_exterior_shell(
    mesh: o3d.geometry.TriangleMesh,
    *,
    resolution: int = 56,
    dilation_steps: int = 1,
    min_selected_faces: int = 24,
) -> tuple[o3d.geometry.TriangleMesh, bool]:
    if mesh_empty(mesh):
        return o3d.geometry.TriangleMesh(), False
    verts, tris = triangle_arrays(mesh)
    if tris.shape[0] == 0:
        return o3d.geometry.TriangleMesh(), False
    keep = exterior_shell_face_mask(mesh, resolution=resolution, dilation_steps=dilation_steps)
    selected = np.flatnonzero(keep).astype(np.int64)
    if selected.shape[0] < max(int(min_selected_faces), int(0.05 * tris.shape[0])):
        return o3d.geometry.TriangleMesh(mesh), False
    return submesh_from_triangle_indices(verts, tris, selected), True


def sample_float(value, rng: np.random.Generator, name: str, minimum: Optional[float] = None) -> float:
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) != 2:
            raise ValueError(f"{name} range must have exactly 2 values, got {value}")
        lo = float(value[0])
        hi = float(value[1])
        if hi < lo:
            raise ValueError(f"Invalid {name} range [{lo}, {hi}]")
        out = float(rng.uniform(lo, hi))
    else:
        out = float(value)
    if minimum is not None and out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {out}")
    return out


def sample_int(value, rng: np.random.Generator, name: str, minimum: int = 0) -> int:
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) != 2:
            raise ValueError(f"{name} range must have exactly 2 values, got {value}")
        lo = int(value[0])
        hi = int(value[1])
        if hi < lo:
            raise ValueError(f"Invalid {name} range [{lo}, {hi}]")
        out = int(rng.integers(lo, hi + 1))
    else:
        out = int(value)
    if out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {out}")
    return out


def normalize_weights(
    weights: Optional[Mapping[str, float]],
    *,
    allowed: Sequence[str],
    default: Mapping[str, float],
    name: str,
) -> Mapping[str, float]:
    source = default if weights is None else {key: float(weights.get(key, 0.0)) for key in allowed}
    unknown = [] if weights is None else sorted(set(weights.keys()) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown {name} keys: {unknown}")
    total = 0.0
    values = {}
    for key in allowed:
        value = float(source.get(key, 0.0))
        if value < 0.0:
            raise ValueError(f"{name}[{key}] must be >= 0")
        values[key] = value
        total += value
    if total <= 0.0:
        raise ValueError(f"{name} must sum to a positive value")
    return {key: value / total for key, value in values.items()}


def sample_weighted_key(weights: Mapping[str, float], rng: np.random.Generator) -> str:
    keys = list(weights.keys())
    probs = np.asarray([weights[key] for key in keys], dtype=np.float64)
    probs = probs / probs.sum()
    return str(rng.choice(keys, p=probs))


def mesh_bounds(mesh: o3d.geometry.TriangleMesh) -> Tuple[np.ndarray, np.ndarray]:
    if mesh_empty(mesh):
        return CANONICAL_MIN.copy(), CANONICAL_MAX.copy()
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    return verts.min(axis=0), verts.max(axis=0)


def canonical_center_and_extent(mesh: o3d.geometry.TriangleMesh) -> Tuple[np.ndarray, np.ndarray]:
    min_bound, max_bound = mesh_bounds(mesh)
    return 0.5 * (min_bound + max_bound), np.maximum(max_bound - min_bound, 1e-4)


def validate_aabb(min_bound: np.ndarray, max_bound: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    min_bound = np.asarray(min_bound, dtype=np.float32)
    max_bound = np.asarray(max_bound, dtype=np.float32)
    if min_bound.shape != (3,) or max_bound.shape != (3,):
        raise ValueError("AABB bounds must be 3D")
    if np.any(max_bound <= min_bound):
        raise ValueError(f"Invalid AABB extents: min={min_bound}, max={max_bound}")
    return np.clip(min_bound, CANONICAL_MIN, CANONICAL_MAX), np.clip(max_bound, CANONICAL_MIN, CANONICAL_MAX)


def clip_aabb(min_bound: np.ndarray, max_bound: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    min_bound = np.maximum(np.asarray(min_bound, dtype=np.float32), CANONICAL_MIN)
    max_bound = np.minimum(np.asarray(max_bound, dtype=np.float32), CANONICAL_MAX)
    if np.any(max_bound <= min_bound):
        raise ValueError("Clipped AABB became empty")
    return min_bound, max_bound


def aabb_to_box_mesh(min_bound: np.ndarray, max_bound: np.ndarray) -> o3d.geometry.TriangleMesh:
    min_bound, max_bound = clip_aabb(min_bound, max_bound)
    extents = max_bound - min_bound
    mesh = o3d.geometry.TriangleMesh.create_box(
        width=float(extents[0]),
        height=float(extents[1]),
        depth=float(extents[2]),
    )
    mesh.translate(min_bound.astype(np.float64))
    return mesh


def aabbs_to_mesh(aabbs: Sequence[Tuple[np.ndarray, np.ndarray]]) -> o3d.geometry.TriangleMesh:
    meshes = [aabb_to_box_mesh(min_bound, max_bound) for min_bound, max_bound in aabbs]
    return merge_meshes(meshes)


def aabb_iou(a: Tuple[np.ndarray, np.ndarray], b: Tuple[np.ndarray, np.ndarray]) -> float:
    a_min, a_max = a
    b_min, b_max = b
    inter_min = np.maximum(a_min, b_min)
    inter_max = np.minimum(a_max, b_max)
    inter = np.maximum(inter_max - inter_min, 0.0)
    inter_vol = float(np.prod(inter))
    if inter_vol <= 0.0:
        return 0.0
    a_vol = float(np.prod(np.maximum(a_max - a_min, 0.0)))
    b_vol = float(np.prod(np.maximum(b_max - b_min, 0.0)))
    denom = max(a_vol + b_vol - inter_vol, 1e-12)
    return inter_vol / denom


def voxelize_mesh_surface(mesh: o3d.geometry.TriangleMesh, resolution: int) -> np.ndarray:
    occ = np.zeros((resolution, resolution, resolution), dtype=bool)
    if mesh_empty(mesh):
        return occ
    voxel_grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        mesh,
        voxel_size=1.0 / float(resolution),
        min_bound=CANONICAL_MIN.tolist(),
        max_bound=CANONICAL_MAX.tolist(),
    )
    voxels = voxel_grid.get_voxels()
    if len(voxels) == 0:
        return occ
    indices = np.asarray([voxel.grid_index for voxel in voxels], dtype=np.int64)
    indices = np.clip(indices, 0, resolution - 1)
    occ[indices[:, 0], indices[:, 1], indices[:, 2]] = True
    return occ


def voxelize_mesh_occupancy(mesh: o3d.geometry.TriangleMesh, resolution: int) -> np.ndarray:
    occ = np.zeros((resolution, resolution, resolution), dtype=bool)
    if mesh_empty(mesh):
        return occ
    try:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        axis = (np.arange(resolution, dtype=np.float32) + 0.5) / float(resolution) - 0.5
        points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        occ = scene.compute_occupancy(o3d.core.Tensor(points, dtype=o3d.core.Dtype.Float32)).numpy()
        return occ.reshape(resolution, resolution, resolution) > 0.5
    except Exception:
        return voxelize_mesh_surface(mesh, resolution)


def grid_bounds_from_canonical(min_bound: np.ndarray, max_bound: np.ndarray, resolution: int) -> Tuple[np.ndarray, np.ndarray]:
    min_bound, max_bound = clip_aabb(min_bound, max_bound)
    grid_min = np.floor((min_bound + 0.5) * float(resolution)).astype(np.int64)
    grid_max = np.ceil((max_bound + 0.5) * float(resolution)).astype(np.int64) - 1
    grid_min = np.clip(grid_min, 0, resolution - 1)
    grid_max = np.clip(grid_max, 0, resolution - 1)
    return grid_min, grid_max


def canonical_bounds_from_grid(grid_min: np.ndarray, grid_max: np.ndarray, resolution: int) -> Tuple[np.ndarray, np.ndarray]:
    min_bound = grid_min.astype(np.float32) / float(resolution) - 0.5
    max_bound = (grid_max.astype(np.float32) + 1.0) / float(resolution) - 0.5
    return clip_aabb(min_bound, max_bound)


def occupied_grid_bounds(occupied: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    occupied = np.asarray(occupied, dtype=bool)
    if occupied.ndim != 3 or occupied.size == 0:
        return np.zeros((3,), dtype=np.int64), np.zeros((3,), dtype=np.int64)
    coords = np.argwhere(occupied)
    if coords.size == 0:
        full = np.full((3,), occupied.shape[0] - 1, dtype=np.int64)
        return np.zeros((3,), dtype=np.int64), np.maximum(full, 0)
    return coords.min(axis=0).astype(np.int64), coords.max(axis=0).astype(np.int64)


def occupied_canonical_bounds(occupied: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    occupied = np.asarray(occupied, dtype=bool)
    if occupied.ndim != 3 or occupied.size == 0:
        return CANONICAL_MIN.copy(), CANONICAL_MAX.copy()
    grid_min, grid_max = occupied_grid_bounds(occupied)
    return canonical_bounds_from_grid(grid_min, grid_max, occupied.shape[0])


def aabb_valid_in_empty_space(
    min_bound: np.ndarray,
    max_bound: np.ndarray,
    occupied: np.ndarray,
    *,
    clearance_voxels: int = 0,
    existing_aabbs: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    max_pairwise_iou: float = 1.0,
) -> bool:
    resolution = int(occupied.shape[0])
    try:
        grid_min, grid_max = grid_bounds_from_canonical(min_bound, max_bound, resolution)
    except Exception:
        return False
    if np.any(grid_max < grid_min):
        return False
    qmin = np.clip(grid_min - int(clearance_voxels), 0, resolution - 1)
    qmax = np.clip(grid_max + int(clearance_voxels), 0, resolution - 1)
    if occupied[qmin[0] : qmax[0] + 1, qmin[1] : qmax[1] + 1, qmin[2] : qmax[2] + 1].any():
        return False
    if existing_aabbs is not None:
        candidate = (np.asarray(min_bound, dtype=np.float32), np.asarray(max_bound, dtype=np.float32))
        for existing in existing_aabbs:
            if aabb_iou(candidate, existing) > max_pairwise_iou:
                return False
    return True


def connected_components_3d(mask: np.ndarray) -> List[np.ndarray]:
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3 or not mask.any():
        return []
    visited = np.zeros_like(mask, dtype=bool)
    components: List[np.ndarray] = []
    neighbors = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    for start in np.argwhere(mask):
        x, y, z = (int(start[0]), int(start[1]), int(start[2]))
        if visited[x, y, z]:
            continue
        queue = deque([(x, y, z)])
        visited[x, y, z] = True
        coords = []
        while queue:
            cx, cy, cz = queue.popleft()
            coords.append((cx, cy, cz))
            for dx, dy, dz in neighbors:
                nx = cx + dx
                ny = cy + dy
                nz = cz + dz
                if nx < 0 or ny < 0 or nz < 0 or nx >= mask.shape[0] or ny >= mask.shape[1] or nz >= mask.shape[2]:
                    continue
                if visited[nx, ny, nz] or (not mask[nx, ny, nz]):
                    continue
                visited[nx, ny, nz] = True
                queue.append((nx, ny, nz))
        components.append(np.asarray(coords, dtype=np.int32))
    return components


def component_touch_faces(coords: np.ndarray, shape: Sequence[int]) -> set[str]:
    if coords.size == 0:
        return set()
    shape = tuple(int(x) for x in shape)
    touches = set()
    if np.any(coords[:, 0] == 0):
        touches.add("xmin")
    if np.any(coords[:, 0] == shape[0] - 1):
        touches.add("xmax")
    if np.any(coords[:, 1] == 0):
        touches.add("ymin")
    if np.any(coords[:, 1] == shape[1] - 1):
        touches.add("ymax")
    if np.any(coords[:, 2] == 0):
        touches.add("zmin")
    if np.any(coords[:, 2] == shape[2] - 1):
        touches.add("zmax")
    return touches


def fit_component_boxes(coords: np.ndarray, max_boxes: int = 3) -> List[Tuple[np.ndarray, np.ndarray]]:
    if coords.size == 0:
        return []
    coords = np.asarray(coords, dtype=np.int32)
    max_boxes = max(1, int(max_boxes))
    spans = coords.max(axis=0) - coords.min(axis=0)
    axis = int(np.argmax(spans))
    order = np.argsort(coords[:, axis])
    num_boxes = min(max_boxes, max(1, len(np.unique(coords[:, axis]))))
    chunks = [chunk for chunk in np.array_split(coords[order], num_boxes) if chunk.shape[0] > 0]
    boxes = []
    for chunk in chunks:
        boxes.append((chunk.min(axis=0), chunk.max(axis=0)))
    merged = []
    for grid_min, grid_max in boxes:
        if merged and np.all(grid_min <= (merged[-1][1] + 1)) and np.all(grid_max >= merged[-1][0]):
            merged[-1] = (np.minimum(merged[-1][0], grid_min), np.maximum(merged[-1][1], grid_max))
        else:
            merged.append((grid_min, grid_max))
    return merged


def choose_nonempty_components(
    components: Iterable[np.ndarray],
    *,
    min_size: int = 1,
) -> List[np.ndarray]:
    return [component for component in components if int(component.shape[0]) >= int(min_size)]


def dilate_binary_mask(mask: np.ndarray, steps: int = 1, connectivity: int = 6) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3 or steps <= 0:
        return mask.copy()
    if connectivity not in {6, 26}:
        raise ValueError(f"Unsupported connectivity {connectivity}")
    out = mask.copy()
    if connectivity == 6:
        neighbors = (
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        )
    else:
        neighbors = tuple(
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if not (dx == dy == dz == 0)
        )
    for _ in range(int(steps)):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        grown = padded[1:-1, 1:-1, 1:-1].copy()
        for dx, dy, dz in neighbors:
            grown |= padded[
                1 + dx : 1 + dx + out.shape[0],
                1 + dy : 1 + dy + out.shape[1],
                1 + dz : 1 + dz + out.shape[2],
            ]
        out = grown
    return out


def voxel_coords_to_mesh(coords: np.ndarray, resolution: int) -> o3d.geometry.TriangleMesh:
    coords = np.asarray(coords, dtype=np.int32)
    if coords.size == 0:
        return o3d.geometry.TriangleMesh()
    coords = np.unique(coords, axis=0)
    occ = {tuple(int(v) for v in coord.tolist()) for coord in coords}
    vertices: List[Tuple[float, float, float]] = []
    triangles: List[Tuple[int, int, int]] = []
    vertex_map: dict[Tuple[int, int, int], int] = {}

    face_defs = (
        ((-1, 0, 0), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
        ((1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
        ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
        ((0, 1, 0), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
        ((0, 0, -1), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
        ((0, 0, 1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
    )

    def _vertex_idx(grid_corner: Tuple[int, int, int]) -> int:
        if grid_corner in vertex_map:
            return vertex_map[grid_corner]
        vertex_map[grid_corner] = len(vertices)
        gx, gy, gz = grid_corner
        vertices.append(
            (
                float(gx) / float(resolution) - 0.5,
                float(gy) / float(resolution) - 0.5,
                float(gz) / float(resolution) - 0.5,
            )
        )
        return vertex_map[grid_corner]

    for x, y, z in occ:
        for neighbor_offset, corners in face_defs:
            nx = x + neighbor_offset[0]
            ny = y + neighbor_offset[1]
            nz = z + neighbor_offset[2]
            if (nx, ny, nz) in occ:
                continue
            face_indices = []
            for cx, cy, cz in corners:
                face_indices.append(_vertex_idx((x + cx, y + cy, z + cz)))
            triangles.append((face_indices[0], face_indices[1], face_indices[2]))
            triangles.append((face_indices[0], face_indices[2], face_indices[3]))

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(vertices, dtype=np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(np.asarray(triangles, dtype=np.int32))
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    return mesh


def voxel_mask_to_mesh(mask: np.ndarray, resolution: int, *, origin: Optional[np.ndarray] = None) -> o3d.geometry.TriangleMesh:
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3 or not mask.any():
        return o3d.geometry.TriangleMesh()
    coords = np.argwhere(mask).astype(np.int32)
    if origin is not None:
        coords = coords + np.asarray(origin, dtype=np.int32)[None, :]
    return voxel_coords_to_mesh(coords, resolution=resolution)
