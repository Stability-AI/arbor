from collections import OrderedDict
from heapq import heappop, heappush
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import open3d as o3d
import trimesh

from .base import ConstraintResult
from .hull import HullConstraint, RatioSpec
from .common import sample_float
from ..utils.render_utils import merge_meshes_o3d


class PartSegmentHullConstraint(HullConstraint):
    display_name = "Part Union Hull"

    @classmethod
    def gallery_variants(cls):
        return (
            ("few-parts", {"part_ratio": 0.28, "max_selected_parts": 2}),
            ("balanced", {"part_ratio": 0.50, "max_selected_parts": 4}),
            ("broad", {"part_ratio": 0.72, "max_selected_parts": 6}),
        )

    """Artist-like hull constraint over PartSAM parts.

    Design goals:
    - Keep semantic part guidance from PartSAM.
    - Create compact, contiguous patches (brush-like), not scattered triangles.
    - Preserve deterministic behavior under seeded RNG.
    """

    def __init__(
        self,
        part_ratio: RatioSpec = 0.5,
        surface_area_ratio: RatioSpec = 0.4,
        max_patch_surface_area_ratio: RatioSpec = 0.15,
        max_input_faces: Optional[int] = 2500,
        segmented_subdir: str = "segments",
        min_part_faces: int = 16,
        max_part_count: Optional[int] = None,
        min_selected_part_area_ratio: float = 0.0,
        part_selection_strategy: str = "area_weighted",
        component_strategy: str = "largest",
        max_selected_parts: Optional[int] = 4,
        single_patch_per_part: bool = True,
        preserve_full_selected_parts: bool = True,
        max_seed_normal_angle_deg: float = 45.0,
        fallback_to_full_hull: bool = True,
        cache_size: int = 128,
        store_part_visual_meshes: bool = False,
        extractor: Optional[Union[str, Any]] = None,
        **extractor_kwargs: Any,
    ):
        super().__init__(
            surface_area_ratio=surface_area_ratio,
            max_patch_surface_area_ratio=max_patch_surface_area_ratio,
            max_input_faces=max_input_faces,
            extractor=extractor,
            **extractor_kwargs,
        )
        self.surface_area_ratio = surface_area_ratio
        self.max_patch_surface_area_ratio = max_patch_surface_area_ratio
        self.max_input_faces = None if max_input_faces is None else int(max_input_faces)
        self.part_ratio = part_ratio
        self.segmented_subdir = str(segmented_subdir)
        self.min_part_faces = int(min_part_faces)
        self.max_part_count = None if max_part_count is None else int(max_part_count)
        self.min_selected_part_area_ratio = float(max(0.0, min_selected_part_area_ratio))
        self.part_selection_strategy = str(part_selection_strategy)
        self.component_strategy = str(component_strategy)
        self.max_selected_parts = None if max_selected_parts is None else max(1, int(max_selected_parts))
        self.single_patch_per_part = bool(single_patch_per_part)
        self.preserve_full_selected_parts = bool(preserve_full_selected_parts)
        self.max_seed_normal_angle_deg = float(max_seed_normal_angle_deg)
        self.fallback_to_full_hull = bool(fallback_to_full_hull)
        self.cache_size = max(1, int(cache_size))
        self.store_part_visual_meshes = bool(store_part_visual_meshes)
        self._parts_cache: OrderedDict[str, List[Dict[str, Any]]] = OrderedDict()

    @staticmethod
    def _triangle_areas(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

    @staticmethod
    def _triangle_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        denom = np.linalg.norm(n, axis=1, keepdims=True)
        denom = np.clip(denom, 1e-12, None)
        return n / denom

    @staticmethod
    def _triangle_centroids(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
        return (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0

    def _sample_ratio(self, spec: RatioSpec, rng: np.random.Generator, name: str) -> float:
        return sample_float(spec, rng, name, minimum=0.0)

    @staticmethod
    def _tri_adjacency(tris: np.ndarray) -> List[List[int]]:
        n = int(tris.shape[0])
        if n <= 0:
            return []
        edge_to_tri: Dict[tuple[int, int], List[int]] = {}
        for ti, tri in enumerate(tris):
            edges = (
                (int(tri[0]), int(tri[1])),
                (int(tri[1]), int(tri[2])),
                (int(tri[2]), int(tri[0])),
            )
            for a, b in edges:
                key = (a, b) if a < b else (b, a)
                edge_to_tri.setdefault(key, []).append(ti)

        adj = [set() for _ in range(n)]
        for tri_ids in edge_to_tri.values():
            if len(tri_ids) < 2:
                continue
            for i in range(len(tri_ids)):
                for j in range(i + 1, len(tri_ids)):
                    a = tri_ids[i]
                    b = tri_ids[j]
                    if a == b:
                        continue
                    adj[a].add(b)
                    adj[b].add(a)
        return [list(x) for x in adj]

    @staticmethod
    def _connected_components(adj: Sequence[Sequence[int]]) -> List[np.ndarray]:
        n = len(adj)
        seen = np.zeros(n, dtype=bool)
        comps = []
        for i in range(n):
            if seen[i]:
                continue
            stack = [i]
            seen[i] = True
            comp = []
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in adj[u]:
                    if not seen[v]:
                        seen[v] = True
                        stack.append(v)
            comps.append(np.asarray(comp, dtype=np.int64))
        return comps

    @staticmethod
    def _extract_face_rgb(mesh: trimesh.Trimesh) -> Optional[np.ndarray]:
        if hasattr(mesh.visual, "face_colors") and mesh.visual.face_colors is not None:
            fc = np.asarray(mesh.visual.face_colors)
            if fc.ndim == 2 and fc.shape[0] == len(mesh.faces):
                return fc[:, :3].astype(np.uint8, copy=False)

        if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
            vc = np.asarray(mesh.visual.vertex_colors)
            if vc.ndim == 2 and vc.shape[0] == len(mesh.vertices):
                return vc[np.asarray(mesh.faces)[:, 0], :3].astype(np.uint8, copy=False)

        return None

    @staticmethod
    def _build_submesh(
        verts: np.ndarray,
        faces: np.ndarray,
        color_rgb: np.ndarray,
    ) -> o3d.geometry.TriangleMesh:
        used = np.unique(faces.reshape(-1))
        remap = np.full((verts.shape[0],), -1, dtype=np.int64)
        remap[used] = np.arange(used.shape[0], dtype=np.int64)

        sub_verts = verts[used]
        sub_faces = remap[faces]

        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(sub_verts)
        mesh.triangles = o3d.utility.Vector3iVector(sub_faces)
        color = (np.asarray(color_rgb, dtype=np.float64) / 255.0).reshape(1, 3)
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.repeat(color, repeats=sub_verts.shape[0], axis=0))
        return mesh

    @staticmethod
    def _mesh_to_payload(mesh: Optional[o3d.geometry.TriangleMesh]) -> Optional[Dict[str, np.ndarray]]:
        if mesh is None or (hasattr(mesh, "has_vertices") and not mesh.has_vertices()) or len(mesh.vertices) == 0:
            return None
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.triangles, dtype=np.int32)
        if verts.shape[0] == 0 or faces.shape[0] == 0:
            return None
        return {
            "verts": np.ascontiguousarray(verts),
            "faces": np.ascontiguousarray(faces),
        }

    @staticmethod
    def _resolve_segmented_path(context: Optional[dict], segmented_subdir: str) -> Optional[str]:
        if not isinstance(context, dict):
            return None

        root = context.get("root")
        instance = context.get("instance")
        metadata = context.get("metadata") if isinstance(context.get("metadata"), dict) else {}
        pack = context.get("pack") if isinstance(context.get("pack"), dict) else {}
        mesh_source = pack.get("_mesh_source") if isinstance(pack.get("_mesh_source"), dict) else {}

        candidates = []
        if mesh_source.get("mode") == "segmented_v2":
            source_path = mesh_source.get("path")
            if isinstance(source_path, str) and source_path:
                candidates.append(source_path)
            segmented_v2_path = metadata.get("segmented_v2_path")
            if isinstance(segmented_v2_path, str) and segmented_v2_path:
                if root is not None and not segmented_v2_path.startswith("/"):
                    candidates.append(f"{root}/{segmented_v2_path}")
                else:
                    candidates.append(segmented_v2_path)
        segmented_path = metadata.get("segmented_path")
        if isinstance(segmented_path, str) and segmented_path:
            if root is not None and not segmented_path.startswith("/"):
                candidates.append(f"{root}/{segmented_path}")
            else:
                candidates.append(segmented_path)

        if root is not None and instance is not None:
            candidates.append(f"{root}/{segmented_subdir}/{instance}.ply")

        for path in candidates:
            if path is not None:
                try:
                    with open(path, "rb"):
                        return path
                except Exception:
                    continue
        return None

    @staticmethod
    def _extract_face_rgb_from_o3d(mesh: o3d.geometry.TriangleMesh) -> Optional[np.ndarray]:
        if mesh is None or not mesh.has_vertices() or len(mesh.vertices) == 0:
            return None
        if not mesh.has_vertex_colors():
            return None
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.triangles, dtype=np.int64)
        colors = np.asarray(mesh.vertex_colors, dtype=np.float64)
        if (
            verts.shape[0] == 0
            or faces.shape[0] == 0
            or colors.ndim != 2
            or colors.shape[0] != verts.shape[0]
            or colors.shape[1] < 3
        ):
            return None
        face_colors = np.clip(colors[faces].mean(axis=1), 0.0, 1.0)
        return np.rint(face_colors[:, :3] * 255.0).astype(np.uint8)

    def _build_parts_from_arrays(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        face_rgb: np.ndarray,
        *,
        cache_key: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if cache_key is not None:
            cached = self._parts_cache.get(cache_key)
            if cached is not None:
                self._parts_cache.move_to_end(cache_key)
                return cached

        if verts.shape[0] == 0 or faces.shape[0] == 0 or face_rgb is None:
            return []

        unique_colors, part_ids = np.unique(face_rgb, axis=0, return_inverse=True)
        counts = np.bincount(part_ids, minlength=unique_colors.shape[0])
        order = np.argsort(-counts)

        parts: List[Dict[str, Any]] = []
        for pid in order.tolist():
            tri_idx = np.flatnonzero(part_ids == pid)
            if tri_idx.shape[0] < self.min_part_faces:
                continue

            sub_faces = faces[tri_idx]
            part_mesh = self._build_submesh(verts, sub_faces, unique_colors[pid])
            part_mesh.remove_degenerate_triangles()
            part_mesh.remove_duplicated_triangles()
            part_mesh.remove_unreferenced_vertices()

            sub_verts = np.asarray(part_mesh.vertices)
            sub_tris = np.asarray(part_mesh.triangles)
            if sub_tris.shape[0] == 0:
                continue

            area = float(self._triangle_areas(sub_verts, sub_tris).sum())
            if area <= 0.0:
                continue

            parts.append(
                {
                    "part_id": int(pid),
                    "color_rgb": unique_colors[pid].astype(np.uint8, copy=True),
                    "mesh": part_mesh,
                    "face_count": int(sub_tris.shape[0]),
                    "surface_area": area,
                }
            )

        if self.max_part_count is not None and len(parts) > self.max_part_count:
            parts = parts[: self.max_part_count]

        if cache_key is not None:
            self._parts_cache[cache_key] = parts
            self._parts_cache.move_to_end(cache_key)
            while len(self._parts_cache) > self.cache_size:
                self._parts_cache.popitem(last=False)

        return parts

    def _load_parts_from_o3d_mesh(self, mesh: o3d.geometry.TriangleMesh, *, cache_key: Optional[str] = None) -> List[Dict[str, Any]]:
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.triangles, dtype=np.int64)
        face_rgb = self._extract_face_rgb_from_o3d(mesh)
        return self._build_parts_from_arrays(verts, faces, face_rgb, cache_key=cache_key)

    def _load_parts(self, segmented_mesh_path: str) -> List[Dict[str, Any]]:
        cached = self._parts_cache.get(segmented_mesh_path)
        if cached is not None:
            self._parts_cache.move_to_end(segmented_mesh_path)
            return cached

        mesh = trimesh.load(segmented_mesh_path, force="mesh", process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)

        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if verts.shape[0] == 0 or faces.shape[0] == 0:
            return []

        face_rgb = self._extract_face_rgb(mesh)
        return self._build_parts_from_arrays(verts, faces, face_rgb, cache_key=segmented_mesh_path)

    def _load_parts_from_context(self, context: Optional[dict], segmented_mesh_path: Optional[str]) -> List[Dict[str, Any]]:
        if isinstance(context, dict):
            pack = context.get("pack") if isinstance(context.get("pack"), dict) else {}
            mesh_source = pack.get("_mesh_source") if isinstance(pack.get("_mesh_source"), dict) else {}
            if mesh_source.get("mode") == "segmented_v2":
                source_mesh = pack.get("mesh")
                cache_key = None
                source_path = mesh_source.get("path")
                if isinstance(source_path, str) and source_path:
                    cache_key = f"{source_path}::o3d"
                if source_mesh is not None and hasattr(source_mesh, "has_vertices") and source_mesh.has_vertices():
                    parts = self._load_parts_from_o3d_mesh(source_mesh, cache_key=cache_key)
                    if len(parts) > 0:
                        return parts
        if segmented_mesh_path is None:
            return []
        return self._load_parts(segmented_mesh_path)

    def _fallback_or_empty(
        self,
        mesh: o3d.geometry.TriangleMesh,
        rng: np.random.Generator,
        reason: str,
        context: Optional[dict],
    ) -> ConstraintResult:
        if self.fallback_to_full_hull:
            out = super().apply(mesh, rng=rng, context=context)
            aux = out.aux or {}
            aux["part_constraint_fallback"] = reason
            return ConstraintResult(mesh=out.mesh, aux=aux)

        return ConstraintResult(mesh=o3d.geometry.TriangleMesh(), aux={"part_constraint_empty_reason": reason})

    def _select_parts(
        self,
        parts: List[Dict[str, Any]],
        part_ratio: float,
        rng: np.random.Generator,
    ) -> List[Dict[str, Any]]:
        candidates = list(parts)
        total_area = float(sum(float(p["surface_area"]) for p in candidates))
        if total_area > 0.0 and self.min_selected_part_area_ratio > 0.0:
            area_th = self.min_selected_part_area_ratio * total_area
            candidates = [p for p in candidates if float(p["surface_area"]) >= area_th]
            if len(candidates) == 0:
                candidates = [max(parts, key=lambda x: float(x["surface_area"]))]

        if len(candidates) == 0:
            return []

        # Interpret part_ratio as area coverage ratio over available parts.
        cand_total_area = float(sum(float(p["surface_area"]) for p in candidates))
        target_area = max(1e-12, float(part_ratio) * max(cand_total_area, 1e-12))

        selected: List[Dict[str, Any]] = []
        covered_area = 0.0

        if self.part_selection_strategy == "largest":
            ordered = sorted(candidates, key=lambda x: float(x["surface_area"]), reverse=True)
            for part in ordered:
                selected.append(part)
                covered_area += float(part["surface_area"])
                if covered_area >= target_area:
                    break
        else:
            # default: area-weighted random without replacement until target area is reached
            remaining = list(candidates)
            while len(remaining) > 0 and covered_area < target_area:
                weights = np.asarray([float(p["surface_area"]) for p in remaining], dtype=np.float64)
                if np.all(np.isfinite(weights)) and float(weights.sum()) > 0.0:
                    probs = weights / float(weights.sum())
                    idx = int(rng.choice(len(remaining), p=probs))
                else:
                    idx = int(rng.integers(0, len(remaining)))
                part = remaining.pop(idx)
                selected.append(part)
                covered_area += float(part["surface_area"])

        if len(selected) == 0:
            selected = [max(candidates, key=lambda x: float(x["surface_area"]))]

        if self.max_selected_parts is not None and len(selected) > self.max_selected_parts:
            selected = sorted(selected, key=lambda x: float(x["surface_area"]), reverse=True)[: self.max_selected_parts]

        return selected

    def _choose_component(
        self,
        components: List[np.ndarray],
        areas: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if len(components) == 1:
            return components[0]

        comp_areas = np.asarray([float(areas[c].sum()) for c in components], dtype=np.float64)
        if self.component_strategy == "area_weighted_random":
            if np.all(np.isfinite(comp_areas)) and float(comp_areas.sum()) > 0.0:
                probs = comp_areas / float(comp_areas.sum())
                i = int(rng.choice(len(components), p=probs))
                return components[i]

        # default: largest
        i = int(np.argmax(comp_areas))
        return components[i]

    @staticmethod
    def _bfs_hops_within_component(
        adj: Sequence[Sequence[int]],
        component_mask: np.ndarray,
        starts: np.ndarray,
    ) -> np.ndarray:
        n = len(adj)
        hops = np.full((n,), np.iinfo(np.int32).max, dtype=np.int32)
        if starts.size == 0:
            return hops

        queue = [int(x) for x in starts.tolist()]
        head = 0
        for u in queue:
            hops[u] = 0

        while head < len(queue):
            u = queue[head]
            head += 1
            du = int(hops[u])
            for v in adj[u]:
                if (not component_mask[v]) or hops[v] <= du + 1:
                    continue
                hops[v] = du + 1
                queue.append(int(v))
        return hops

    @staticmethod
    def _build_growth_adjacency(
        adj: Sequence[Sequence[int]],
        normals: np.ndarray,
        component_mask: np.ndarray,
        max_dihedral_deg: float,
    ) -> List[List[int]]:
        cos_th = float(np.cos(np.deg2rad(max_dihedral_deg)))
        out: List[List[int]] = [[] for _ in range(len(adj))]
        for i in range(len(adj)):
            if not component_mask[i]:
                continue
            ni = normals[i]
            row = []
            for nb in adj[i]:
                if not component_mask[nb]:
                    continue
                if float(np.dot(ni, normals[nb])) >= cos_th:
                    row.append(int(nb))
            out[i] = row
        return out

    @staticmethod
    def _collect_connected(
        start: int,
        adj: Sequence[Sequence[int]],
        allowed_mask: np.ndarray,
    ) -> np.ndarray:
        if not allowed_mask[start]:
            return np.asarray([], dtype=np.int64)
        seen = np.zeros_like(allowed_mask, dtype=bool)
        q = [int(start)]
        seen[start] = True
        out = []
        head = 0
        while head < len(q):
            u = q[head]
            head += 1
            out.append(u)
            for v in adj[u]:
                if allowed_mask[v] and (not seen[v]):
                    seen[v] = True
                    q.append(int(v))
        return np.asarray(out, dtype=np.int64)

    @staticmethod
    def _dijkstra_distances(
        seed: int,
        adj: Sequence[Sequence[int]],
        component_mask: np.ndarray,
        tri_centers: np.ndarray,
        normals: np.ndarray,
    ) -> np.ndarray:
        n = len(adj)
        inf = np.inf
        dist = np.full((n,), inf, dtype=np.float64)
        dist[int(seed)] = 0.0
        heap = [(0.0, int(seed))]

        while heap:
            du, u = heappop(heap)
            if du > dist[u]:
                continue
            for v in adj[u]:
                if not component_mask[v]:
                    continue
                edge_len = float(np.linalg.norm(tri_centers[v] - tri_centers[u]))
                normal_pen = max(0.0, 1.0 - float(np.dot(normals[u], normals[v])))
                w = edge_len * (1.0 + 0.75 * normal_pen)
                alt = du + w
                if alt < dist[v]:
                    dist[v] = alt
                    heappush(heap, (alt, int(v)))
        return dist

    def _grow_compact_patch(
        self,
        verts: np.ndarray,
        tris: np.ndarray,
        areas: np.ndarray,
        normals: np.ndarray,
        adj: List[List[int]],
        component: np.ndarray,
        target_area: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if component.size == 0:
            return np.asarray([], dtype=np.int64)

        tri_centers = self._triangle_centroids(verts, tris)
        component_mask = np.zeros(tris.shape[0], dtype=bool)
        component_mask[component] = True

        comp_centers = tri_centers[component]
        comp_weights = np.clip(areas[component], 1e-12, None)
        comp_center = np.average(comp_centers, axis=0, weights=comp_weights)

        # Progressive relaxation of edge crossing angle to keep patches smooth first,
        # then relax if needed to hit target area.
        base_angle = float(np.clip(self.max_seed_normal_angle_deg, 10.0, 85.0))
        angle_schedule = [base_angle, min(85.0, base_angle + 20.0), 180.0]

        best_patch = np.asarray([], dtype=np.int64)
        best_area = 0.0

        for max_angle in angle_schedule:
            grow_adj = self._build_growth_adjacency(adj, normals, component_mask, max_dihedral_deg=max_angle)

            boundary = []
            for t in component.tolist():
                if len(grow_adj[int(t)]) < 3:
                    boundary.append(int(t))
            if len(boundary) == 0:
                boundary = [int(component[0])]

            hops_to_boundary = self._bfs_hops_within_component(
                grow_adj,
                component_mask,
                np.asarray(boundary, dtype=np.int64),
            )
            comp_hops = hops_to_boundary[component]
            finite_hops = comp_hops[np.isfinite(comp_hops)]
            max_h = int(finite_hops.max()) if finite_hops.size > 0 else 0
            interior_ids = component[comp_hops >= max(0, max_h - 1)] if max_h > 0 else component
            if interior_ids.size == 0:
                interior_ids = component

            dist2 = np.sum((tri_centers[interior_ids] - comp_center) ** 2, axis=1)
            seed = int(interior_ids[int(np.argmin(dist2))])

            dist = self._dijkstra_distances(seed, grow_adj, component_mask, tri_centers, normals)
            dist_comp = dist[component]
            finite_mask = np.isfinite(dist_comp)
            if not np.any(finite_mask):
                continue

            ordered = component[finite_mask][np.argsort(dist_comp[finite_mask])]
            selected = []
            selected_area = 0.0
            for t in ordered.tolist():
                selected.append(int(t))
                selected_area += float(areas[int(t)])
                if selected_area >= target_area:
                    break

            if len(selected) == 0:
                selected = [seed]
                selected_area = float(areas[seed])

            selected_mask = np.zeros(tris.shape[0], dtype=bool)
            selected_mask[np.asarray(selected, dtype=np.int64)] = True
            connected = self._collect_connected(seed, grow_adj, selected_mask)
            if connected.size > 0:
                selected = connected
                selected_area = float(areas[selected].sum())

            if selected_area > best_area:
                best_patch = np.asarray(selected, dtype=np.int64)
                best_area = selected_area

            if selected_area >= 0.9 * target_area:
                break

        if best_patch.size == 0:
            return np.asarray([int(component[0])], dtype=np.int64)
        return best_patch

    def apply(
        self,
        mesh: o3d.geometry.TriangleMesh,
        rng: Optional[np.random.Generator] = None,
        context: Optional[dict] = None,
    ) -> ConstraintResult:
        rng = rng or np.random.default_rng()

        segmented_mesh_path = self._resolve_segmented_path(context, self.segmented_subdir)
        if segmented_mesh_path is None and not (
            isinstance(context, dict)
            and isinstance(context.get("pack"), dict)
            and isinstance(context["pack"].get("_mesh_source"), dict)
            and context["pack"]["_mesh_source"].get("mode") == "segmented_v2"
        ):
            return self._fallback_or_empty(mesh, rng, "missing_segmented_mesh", context)

        parts = self._load_parts_from_context(context, segmented_mesh_path)
        if len(parts) == 0:
            return self._fallback_or_empty(mesh, rng, "no_valid_parts", context)

        part_ratio = self._sample_ratio(self.part_ratio, rng, "part_ratio")
        part_ratio = min(max(part_ratio, 0.0), 1.0)
        selected_parts = self._select_parts(parts, part_ratio=part_ratio, rng=rng)
        selected_meshes = [p["mesh"] for p in selected_parts]

        # Artist-like: one compact patch per selected part.
        # When single_patch_per_part=True, do not clamp by max_patch_surface_area_ratio.
        surface_area_ratio = self._sample_ratio(self.surface_area_ratio, rng, "surface_area_ratio")
        max_patch_surface_area_ratio = self._sample_ratio(
            self.max_patch_surface_area_ratio,
            rng,
            "max_patch_surface_area_ratio",
        )
        if not self.single_patch_per_part:
            max_patch_surface_area_ratio = min(max_patch_surface_area_ratio, surface_area_ratio)

        merged_part_patches = []
        selected_total_area = 0.0
        selected_patches_area = 0.0
        input_face_sum = 0
        working_face_sum = 0
        simplified_any = False
        selected_part_stats = []
        selected_part_records = []

        for part in selected_parts:
            source_part_mesh = o3d.geometry.TriangleMesh(part["mesh"])
            source_tris = np.asarray(source_part_mesh.triangles)
            input_faces = int(source_tris.shape[0])
            if self.preserve_full_selected_parts:
                part_mesh = source_part_mesh
                simplified = False
            else:
                part_mesh, simplified, input_faces = self._prepare_mesh(source_part_mesh)

            verts = np.asarray(part_mesh.vertices)
            tris = np.asarray(part_mesh.triangles)
            if tris.shape[0] == 0:
                continue

            areas = self._triangle_areas(verts, tris)
            total_area = float(areas.sum())
            if total_area <= 0.0:
                continue

            adj = self._tri_adjacency(tris)
            comps = self._connected_components(adj)
            comp = self._choose_component(comps, areas, rng=rng)
            comp_area = float(areas[comp].sum())
            if comp_area <= 0.0:
                continue

            if self.preserve_full_selected_parts:
                patch_tri = comp
                target_area = comp_area
                patch_area = comp_area
            else:
                target_ratio = float(surface_area_ratio)
                if not self.single_patch_per_part:
                    target_ratio = min(target_ratio, float(max_patch_surface_area_ratio))
                target_ratio = min(max(target_ratio, 1e-4), 1.0)
                target_area = target_ratio * comp_area

                normals = self._triangle_normals(verts, tris)
                patch_tri = self._grow_compact_patch(
                    verts=verts,
                    tris=tris,
                    areas=areas,
                    normals=normals,
                    adj=adj,
                    component=comp,
                    target_area=target_area,
                    rng=rng,
                )
                if patch_tri.size == 0:
                    continue
                patch_area = float(areas[patch_tri].sum())

            patch_faces = tris[patch_tri]
            patch_mesh = self._build_submesh(verts, patch_faces, part["color_rgb"])

            merged_part_patches.append(patch_mesh)
            selected_total_area += comp_area
            selected_patches_area += patch_area
            input_face_sum += int(input_faces)
            working_face_sum += int(tris.shape[0])
            simplified_any = simplified_any or bool(simplified)

            selected_part_stats.append(
                {
                    "part_id": int(part["part_id"]),
                    "component_triangle_count": int(comp.shape[0]),
                    "input_face_count": int(input_faces),
                    "working_face_count": int(tris.shape[0]),
                    "component_surface_area": float(comp_area),
                    "patches_surface_area": float(patch_area),
                    "target_patch_surface_area": float(target_area),
                    "mesh_simplified_for_constraint": bool(simplified),
                }
            )
            selected_part_records.append(
                {
                    "part_id": int(part["part_id"]),
                    "color_rgb": np.asarray(part["color_rgb"], dtype=np.uint8).tolist(),
                    "face_count": int(part["face_count"]),
                    "surface_area": float(part["surface_area"]),
                    "component_triangle_count": int(comp.shape[0]),
                    "input_face_count": int(input_faces),
                    "working_face_count": int(tris.shape[0]),
                    "component_surface_area": float(comp_area),
                    "patch_surface_area": float(patch_area),
                    "target_patch_surface_area": float(target_area),
                    "mesh_simplified_for_constraint": bool(simplified),
                    "patch_mesh_payload": self._mesh_to_payload(patch_mesh),
                }
            )

        if len(merged_part_patches) == 0:
            return self._fallback_or_empty(mesh, rng, "extractor_returned_empty", context)

        merged_constraint = merge_meshes_o3d(merged_part_patches)

        vis_aux = {}
        if self.store_part_visual_meshes:
            vis_aux = {
                "parts_colored_mesh": merge_meshes_o3d([p["mesh"] for p in parts], preserve_vertex_colors=True),
                "selected_parts_colored_mesh": merge_meshes_o3d(selected_meshes, preserve_vertex_colors=True),
            }

        return ConstraintResult(
            mesh=merged_constraint,
            aux={
                "constraint_type": "parts_hull",
                "segmented_mesh_path": segmented_mesh_path,
                "available_part_count": int(len(parts)),
                "selected_part_count": int(len(selected_parts)),
                "selected_part_ids": [int(p["part_id"]) for p in selected_parts],
                "selected_part_rgbs": [np.asarray(p["color_rgb"], dtype=np.uint8).tolist() for p in selected_parts],
                "part_ratio": float(part_ratio),
                "surface_area_ratio": float(surface_area_ratio),
                "max_patch_surface_area_ratio": float(max_patch_surface_area_ratio),
                "single_patch_per_part": bool(self.single_patch_per_part),
                "part_selection_strategy": self.part_selection_strategy,
                "component_strategy": self.component_strategy,
                "max_selected_parts": self.max_selected_parts,
                "max_seed_normal_angle_deg": float(self.max_seed_normal_angle_deg),
                "patches_surface_area": float(selected_patches_area),
                "total_surface_area": float(selected_total_area),
                "input_face_count": int(input_face_sum),
                "working_face_count": int(working_face_sum),
                "mesh_simplified_for_constraint": bool(simplified_any),
                "max_input_faces": self.max_input_faces,
                "part_face_counts": [int(p["face_count"]) for p in parts],
                "selected_part_stats": selected_part_stats,
                "selected_part_records": selected_part_records,
                **vis_aux,
            },
        )
