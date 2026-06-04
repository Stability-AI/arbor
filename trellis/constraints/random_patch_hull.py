from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d

from .base import ConstraintResult, GeometryConstraint
from .common import (
    get_constraint_cache,
    grid_indices_from_points,
    mesh_empty,
    prepare_mesh_for_fast_constraint,
    submesh_from_triangle_indices,
    triangle_arrays,
    voxelize_mesh_occupancy,
)


_BARYCENTRIC_CACHE: Dict[int, np.ndarray] = {}


def _barycentric_lattice(order: int) -> np.ndarray:
    cached = _BARYCENTRIC_CACHE.get(int(order))
    if cached is not None:
        return cached
    n = max(2, int(order))
    bary = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            u = i / float(n)
            v = j / float(n)
            w = 1.0 - u - v
            bary.append((u, v, w))
    arr = np.asarray(bary, dtype=np.float32)
    _BARYCENTRIC_CACHE[int(order)] = arr
    return arr


def _voxel_neighbors(coord: Tuple[int, int, int], resolution: int) -> List[Tuple[int, int, int]]:
    x, y, z = coord
    out: List[Tuple[int, int, int]] = []
    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        nx = x + dx
        ny = y + dy
        nz = z + dz
        if 0 <= nx < resolution and 0 <= ny < resolution and 0 <= nz < resolution:
            out.append((nx, ny, nz))
    return out


def _candidate_source_triangles_for_voxels(
    verts: np.ndarray,
    tris: np.ndarray,
    selected_voxels: np.ndarray,
    resolution: int,
    chunk_size: int = 50000,
) -> np.ndarray:
    if tris.shape[0] == 0 or selected_voxels.size == 0:
        return np.zeros((0,), dtype=np.int64)
    tri_verts = verts[tris]
    grid_min = np.floor((tri_verts.min(axis=1) + 0.5) * float(resolution)).astype(np.int64)
    grid_max = np.ceil((tri_verts.max(axis=1) + 0.5) * float(resolution)).astype(np.int64) - 1
    grid_min = np.clip(grid_min, 0, resolution - 1)
    grid_max = np.clip(grid_max, 0, resolution - 1)
    keep_chunks = []
    for start in range(0, tris.shape[0], chunk_size):
        end = min(start + chunk_size, tris.shape[0])
        cmin = grid_min[start:end]
        cmax = grid_max[start:end]
        hits = (
            (cmin[:, None, 0] <= selected_voxels[None, :, 0])
            & (selected_voxels[None, :, 0] <= cmax[:, None, 0])
            & (cmin[:, None, 1] <= selected_voxels[None, :, 1])
            & (selected_voxels[None, :, 1] <= cmax[:, None, 1])
            & (cmin[:, None, 2] <= selected_voxels[None, :, 2])
            & (selected_voxels[None, :, 2] <= cmax[:, None, 2])
        ).any(axis=1)
        if np.any(hits):
            keep_chunks.append(np.arange(start, end, dtype=np.int64)[hits])
    if not keep_chunks:
        return np.zeros((0,), dtype=np.int64)
    return np.concatenate(keep_chunks, axis=0)


class RandomPatchHullConstraint(GeometryConstraint):
    constraint_tag = "hull"
    family_group = "hull"
    display_name = "Random Patch Hull"

    def __init__(
        self,
        max_input_faces: Optional[int] = 2200,
        voxel_resolution: int = 48,
        walk_steps: int | Tuple[int, int] = (44, 76),
        num_walks: int | Tuple[int, int] = (3, 5),
        min_selected_faces: int = 64,
        **kwargs,
    ):
        del kwargs
        self.max_input_faces = None if max_input_faces is None else int(max_input_faces)
        self.voxel_resolution = max(12, int(voxel_resolution))
        self.walk_steps = walk_steps
        self.num_walks = num_walks
        self.min_selected_faces = max(8, int(min_selected_faces))

    @classmethod
    def gallery_variants(cls):
        return (
            ("sparse", {"voxel_resolution": 32, "walk_steps": (28, 44), "num_walks": (2, 3), "min_selected_faces": 48}),
            ("wide", {"voxel_resolution": 32, "walk_steps": (44, 72), "num_walks": (3, 4), "min_selected_faces": 72}),
            ("balanced", {"voxel_resolution": 48, "walk_steps": (44, 76), "num_walks": (3, 5), "min_selected_faces": 64}),
            ("dense", {"voxel_resolution": 48, "walk_steps": (72, 112), "num_walks": (4, 6), "min_selected_faces": 96}),
            ("hires", {"voxel_resolution": 64, "walk_steps": (56, 88), "num_walks": (4, 6), "min_selected_faces": 72}),
        )

    def _sample_int(self, value, rng: np.random.Generator) -> int:
        if isinstance(value, (tuple, list)):
            lo = int(value[0])
            hi = int(value[1])
            if hi < lo:
                lo, hi = hi, lo
            return int(rng.integers(lo, hi + 1))
        return int(value)

    def _prepare_mesh(
        self,
        mesh: o3d.geometry.TriangleMesh,
        context: Optional[dict] = None,
    ) -> tuple[o3d.geometry.TriangleMesh, bool, int]:
        verts, tris = triangle_arrays(mesh)
        if verts.shape[0] == 0 or tris.shape[0] == 0:
            return o3d.geometry.TriangleMesh(), False, 0
        cache = get_constraint_cache(context)
        key = (
            "random_voxel_walk_prepared_mesh",
            int(verts.shape[0]),
            int(tris.shape[0]),
            tuple(np.round(verts.min(axis=0).astype(np.float64), 5).tolist()),
            tuple(np.round(verts.max(axis=0).astype(np.float64), 5).tolist()),
            self.max_input_faces,
        )
        cached = cache.get(key)
        if isinstance(cached, tuple) and len(cached) == 3:
            cached_mesh, simplified, input_faces = cached
            return o3d.geometry.TriangleMesh(cached_mesh), bool(simplified), int(input_faces)
        prepared = prepare_mesh_for_fast_constraint(mesh, self.max_input_faces)
        working, simplified, input_faces = prepared
        cache[key] = (o3d.geometry.TriangleMesh(working), bool(simplified), int(input_faces))
        return prepared

    def _occupied_grid(self, mesh: o3d.geometry.TriangleMesh, context: Optional[dict]) -> np.ndarray:
        cache = get_constraint_cache(context)
        verts, tris = triangle_arrays(mesh)
        key = (
            "random_voxel_walk_occupied_grid",
            int(verts.shape[0]),
            int(tris.shape[0]),
            self.voxel_resolution,
        )
        cached = cache.get(key)
        if isinstance(cached, np.ndarray):
            return cached.copy()
        occ = voxelize_mesh_occupancy(mesh, self.voxel_resolution).astype(bool, copy=False)
        cache[key] = occ.copy()
        return occ

    def _build_voxel_index(
        self,
        verts: np.ndarray,
        tris: np.ndarray,
        context: Optional[dict],
    ) -> Dict[Tuple[int, int, int], np.ndarray]:
        cache = get_constraint_cache(context)
        key = (
            "random_voxel_walk_index",
            int(verts.shape[0]),
            int(tris.shape[0]),
            self.voxel_resolution,
        )
        cached = cache.get(key)
        if isinstance(cached, dict):
            return {k: v.copy() for k, v in cached.items()}

        tri_verts = verts[tris]
        tri_grid = (tri_verts + 0.5) * float(self.voxel_resolution)
        edge01 = np.linalg.norm(tri_grid[:, 0] - tri_grid[:, 1], axis=1)
        edge12 = np.linalg.norm(tri_grid[:, 1] - tri_grid[:, 2], axis=1)
        edge20 = np.linalg.norm(tri_grid[:, 2] - tri_grid[:, 0], axis=1)
        max_edge = np.maximum(np.maximum(edge01, edge12), edge20)
        orders = np.clip(np.ceil(max_edge).astype(np.int64), 2, 10)

        voxel_to_tris_list: Dict[Tuple[int, int, int], List[int]] = {}
        for tri_idx in range(tris.shape[0]):
            bary = _barycentric_lattice(int(orders[tri_idx]))
            pts = bary @ tri_verts[tri_idx]
            coords = grid_indices_from_points(pts, self.voxel_resolution)
            if coords.size == 0:
                continue
            unique_coords = np.unique(coords, axis=0)
            for coord in unique_coords:
                key_coord = (int(coord[0]), int(coord[1]), int(coord[2]))
                voxel_to_tris_list.setdefault(key_coord, []).append(int(tri_idx))

        voxel_to_tris: Dict[Tuple[int, int, int], np.ndarray] = {
            coord: np.asarray(sorted(set(ids)), dtype=np.int64)
            for coord, ids in voxel_to_tris_list.items()
        }
        cache[key] = {k: v.copy() for k, v in voxel_to_tris.items()}
        return voxel_to_tris

    def _is_surface_voxel(self, coord: Tuple[int, int, int], occupied: np.ndarray) -> bool:
        x, y, z = coord
        if x == 0 or y == 0 or z == 0 or x == self.voxel_resolution - 1 or y == self.voxel_resolution - 1 or z == self.voxel_resolution - 1:
            return True
        for nb in _voxel_neighbors(coord, self.voxel_resolution):
            if not occupied[nb[0], nb[1], nb[2]]:
                return True
        return False

    def _lift_voxels_to_source_faces(
        self,
        source_verts: np.ndarray,
        source_tris: np.ndarray,
        selected_voxels: set[Tuple[int, int, int]],
    ) -> np.ndarray:
        if source_tris.shape[0] == 0 or not selected_voxels:
            return np.zeros((0,), dtype=np.int64)
        selected_voxel_arr = np.asarray(sorted(selected_voxels), dtype=np.int64)
        candidate_ids = _candidate_source_triangles_for_voxels(
            source_verts,
            source_tris,
            selected_voxel_arr,
            self.voxel_resolution,
        )
        if candidate_ids.size == 0:
            return candidate_ids
        selected_set = {tuple(int(v) for v in voxel) for voxel in selected_voxel_arr.tolist()}
        kept = []
        tri_verts = source_verts[source_tris[candidate_ids]]
        tri_grid = (tri_verts + 0.5) * float(self.voxel_resolution)
        edge01 = np.linalg.norm(tri_grid[:, 0] - tri_grid[:, 1], axis=1)
        edge12 = np.linalg.norm(tri_grid[:, 1] - tri_grid[:, 2], axis=1)
        edge20 = np.linalg.norm(tri_grid[:, 2] - tri_grid[:, 0], axis=1)
        max_edge = np.maximum(np.maximum(edge01, edge12), edge20)
        orders = np.clip(np.ceil(max_edge).astype(np.int64), 2, 8)
        for local_idx, tri_idx in enumerate(candidate_ids.tolist()):
            bary = _barycentric_lattice(int(orders[local_idx]))
            pts = bary @ tri_verts[local_idx]
            coords = grid_indices_from_points(pts, self.voxel_resolution)
            unique_coords = np.unique(coords, axis=0)
            if any((int(c[0]), int(c[1]), int(c[2])) in selected_set for c in unique_coords):
                kept.append(int(tri_idx))
        if not kept:
            return np.zeros((0,), dtype=np.int64)
        return np.asarray(sorted(set(kept)), dtype=np.int64)

    def apply(
        self,
        mesh: o3d.geometry.TriangleMesh,
        rng: Optional[np.random.Generator] = None,
        context: Optional[dict] = None,
    ) -> ConstraintResult:
        if rng is None:
            rng = np.random.default_rng()
        if mesh_empty(mesh):
            return self._empty_result()

        working, simplified, input_faces = self._prepare_mesh(mesh, context)
        verts, tris = triangle_arrays(working)
        source_verts, source_tris = triangle_arrays(mesh)
        if tris.shape[0] == 0:
            return self._empty_result({"input_face_count": input_faces})

        voxel_to_tris = self._build_voxel_index(verts, tris, context)
        occupied_voxels = list(voxel_to_tris.keys())
        if not occupied_voxels:
            return self._empty_result({"input_face_count": input_faces, "working_face_count": int(tris.shape[0])})
        occupied_grid = self._occupied_grid(working, context)
        surface_voxels = [coord for coord in occupied_voxels if self._is_surface_voxel(coord, occupied_grid)]
        if not surface_voxels:
            surface_voxels = occupied_voxels

        target_walks = max(1, self._sample_int(self.num_walks, rng))
        target_steps = max(1, self._sample_int(self.walk_steps, rng))

        selected_tris: set[int] = set()
        selected_voxels: set[Tuple[int, int, int]] = set()
        all_voxels = surface_voxels.copy()

        for _ in range(target_walks):
            available = [v for v in all_voxels if v not in selected_voxels]
            if not available:
                available = all_voxels
            current = available[int(rng.integers(0, len(available)))]
            frontier = [current]
            frontier_set = {current}
            filled = 0
            while frontier and filled < target_steps:
                pick = int(rng.integers(0, len(frontier)))
                current = frontier.pop(pick)
                frontier_set.discard(current)
                if current in selected_voxels:
                    continue
                selected_voxels.add(current)
                selected_tris.update(int(t) for t in voxel_to_tris[current])
                filled += 1
                neighbors = [
                    nb
                    for nb in _voxel_neighbors(current, self.voxel_resolution)
                    if nb in voxel_to_tris and nb in all_voxels and nb not in selected_voxels and nb not in frontier_set
                ]
                if neighbors:
                    order = rng.permutation(len(neighbors))
                    for idx in order.tolist():
                        nb = neighbors[int(idx)]
                        frontier.append(nb)
                        frontier_set.add(nb)

        if len(selected_tris) < self.min_selected_faces:
            deficit = self.min_selected_faces - len(selected_tris)
            remaining_voxels = [v for v in all_voxels if v not in selected_voxels]
            while deficit > 0 and remaining_voxels:
                current = remaining_voxels.pop(int(rng.integers(0, len(remaining_voxels))))
                selected_voxels.add(current)
                before = len(selected_tris)
                selected_tris.update(int(t) for t in voxel_to_tris[current])
                deficit -= max(0, len(selected_tris) - before)

        selected_ids = np.asarray(sorted(selected_tris), dtype=np.int64)
        source_selected_ids = self._lift_voxels_to_source_faces(source_verts, source_tris, selected_voxels)
        if source_selected_ids.size > 0:
            patch_mesh = submesh_from_triangle_indices(source_verts, source_tris, source_selected_ids)
        else:
            patch_mesh = submesh_from_triangle_indices(verts, tris, selected_ids) if selected_ids.size else o3d.geometry.TriangleMesh()

        aux = {
            "mode": "voxel_surface_grow",
            "input_face_count": int(input_faces),
            "working_face_count": int(tris.shape[0]),
            "selected_face_count": int(selected_ids.size),
            "selected_source_face_count": int(source_selected_ids.size),
            "ignored_face_count": int(tris.shape[0] - selected_ids.size),
            "selected_voxel_count": int(len(selected_voxels)),
            "occupied_voxel_count": int(len(occupied_voxels)),
            "surface_voxel_count": int(len(surface_voxels)),
            "mesh_simplified_for_constraint": bool(simplified),
            "voxel_resolution": int(self.voxel_resolution),
            "walk_steps": int(target_steps),
            "num_walks": int(target_walks),
            "selected_voxels_grid": [list(coord) for coord in sorted(selected_voxels)],
        }
        return self._single_component_result(patch_mesh, aux)
