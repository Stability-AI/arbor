from abc import ABC, abstractmethod
from heapq import heappop, heappush
from typing import List, Optional, Set, Tuple

import numpy as np
import open3d as o3d


def _tri_adjacency(tris: np.ndarray) -> List[List[int]]:
    """Build triangle adjacency via shared edges."""
    n = int(len(tris))
    if n == 0:
        return []

    tri_ids = np.repeat(np.arange(n, dtype=np.int64), 3)
    edges = np.concatenate(
        [
            tris[:, [0, 1]],
            tris[:, [1, 2]],
            tris[:, [2, 0]],
        ],
        axis=0,
    ).astype(np.int64, copy=False)
    edges = np.sort(edges, axis=1)

    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges_sorted = edges[order]
    tri_sorted = tri_ids[order]

    change = np.any(np.diff(edges_sorted, axis=0) != 0, axis=1)
    starts = np.concatenate(([0], np.nonzero(change)[0] + 1))
    ends = np.concatenate((starts[1:], [edges_sorted.shape[0]]))

    adj_sets = [set() for _ in range(n)]
    for s, e in zip(starts, ends):
        ids = tri_sorted[s:e]
        if ids.size <= 1:
            continue
        uniq = np.unique(ids)
        if uniq.size <= 1:
            continue
        for tri in uniq:
            for nb in uniq:
                if tri != nb:
                    adj_sets[int(tri)].add(int(nb))

    return [list(s) for s in adj_sets]


def _component_labels(adjacency: List[List[int]]) -> Tuple[np.ndarray, int]:
    n = len(adjacency)
    labels = np.full((n,), -1, dtype=np.int32)
    comp_id = 0
    for start in range(n):
        if labels[start] >= 0:
            continue
        queue = [int(start)]
        labels[start] = comp_id
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            for v in adjacency[u]:
                if labels[v] >= 0:
                    continue
                labels[v] = comp_id
                queue.append(int(v))
        comp_id += 1
    return labels, comp_id


def _augment_adjacency_with_spatial_bridges(
    adjacency: List[List[int]],
    centroids: np.ndarray,
    *,
    radius: float,
    max_neighbors: int,
) -> List[List[int]]:
    labels, num_components = _component_labels(adjacency)
    if num_components <= 1 or radius <= 0.0 or max_neighbors <= 0:
        return adjacency

    radius_sq = float(radius * radius)
    augmented = [set(row) for row in adjacency]
    for idx in range(len(adjacency)):
        foreign_mask = labels != labels[idx]
        if not np.any(foreign_mask):
            continue
        foreign_idx = np.flatnonzero(foreign_mask)
        diff = centroids[foreign_idx] - centroids[idx]
        dist_sq = np.einsum("ij,ij->i", diff, diff)
        nearby = np.flatnonzero(dist_sq <= radius_sq)
        if nearby.size == 0:
            continue
        ordered = nearby[np.argsort(dist_sq[nearby])[: int(max_neighbors)]]
        for pick in ordered:
            nb = int(foreign_idx[int(pick)])
            augmented[idx].add(nb)
            augmented[nb].add(int(idx))
    return [sorted(row) for row in augmented]


def _tri_areas(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)


def _tri_centroids(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    return (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0


def _tri_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    denom = np.linalg.norm(normals, axis=1, keepdims=True)
    denom = np.clip(denom, 1e-12, None)
    return normals / denom


def _normalize_vec(vec: np.ndarray) -> np.ndarray:
    denom = float(np.linalg.norm(vec))
    if denom <= 1e-12:
        return np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
    return vec / denom


def _submesh(verts: np.ndarray, tris: np.ndarray, sel: Set[int]) -> o3d.geometry.TriangleMesh:
    t = tris[list(sel)]
    u = np.unique(t)
    m = np.empty(len(verts), dtype=np.int32)
    m[u] = np.arange(len(u))
    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(verts[u])
    out.triangles = o3d.utility.Vector3iVector(m[t])
    out.remove_degenerate_triangles()
    out.remove_duplicated_triangles()
    out.remove_unreferenced_vertices()
    return out


class PatchExtractor(ABC):
    @abstractmethod
    def extract(
        self,
        mesh: o3d.geometry.TriangleMesh,
        surface_area_ratio: float,
        max_patch_surface_area_ratio: float,
        total_area: float,
        rng: Optional[np.random.Generator] = None,
    ) -> List[o3d.geometry.TriangleMesh]:
        pass


class BFSGrowthExtractor(PatchExtractor):
    def __init__(
        self,
        compactness_weight: float = 1.0,
        normal_weight: float = 0.65,
        min_normal_dot: float = -0.2,
        single_patch: bool = False,
        bridge_neighbors: int = 2,
        bridge_radius_ratio: float = 0.10,
        locality_multiplier: float = 1.9,
        min_candidate_faces: int = 32,
    ):
        self.compactness_weight = float(max(0.0, compactness_weight))
        self.normal_weight = float(max(0.0, normal_weight))
        self.min_normal_dot = float(np.clip(min_normal_dot, -1.0, 1.0))
        self.single_patch = bool(single_patch)
        self.bridge_neighbors = max(0, int(bridge_neighbors))
        self.bridge_radius_ratio = float(max(0.0, bridge_radius_ratio))
        self.locality_multiplier = float(max(1.0, locality_multiplier))
        self.min_candidate_faces = max(8, int(min_candidate_faces))

    def _neighbor_score(
        self,
        idx: int,
        seed_center: np.ndarray,
        ref_normal: np.ndarray,
        centroids: np.ndarray,
        normals: np.ndarray,
    ) -> Optional[float]:
        dot = float(np.clip(np.dot(normals[idx], ref_normal), -1.0, 1.0))
        if dot < self.min_normal_dot:
            return None
        dist = float(np.linalg.norm(centroids[idx] - seed_center))
        return self.compactness_weight * dist + self.normal_weight * (1.0 - dot)

    def _grow_patch(
        self,
        adj: List[List[int]],
        areas: np.ndarray,
        centroids: np.ndarray,
        normals: np.ndarray,
        used_mask: np.ndarray,
        candidate_mask: np.ndarray,
        seed: int,
        target_area: float,
    ) -> Set[int]:
        sel: Set[int] = {int(seed)}
        cum = float(areas[seed])
        seed_center = centroids[int(seed)]
        normal_sum = normals[int(seed)] * float(max(areas[seed], 1e-8))
        ref_normal = _normalize_vec(normal_sum)
        heap = []
        for nb in adj[int(seed)]:
            if used_mask[nb] or (not candidate_mask[nb]):
                continue
            score = self._neighbor_score(int(nb), seed_center, ref_normal, centroids, normals)
            if score is not None:
                heappush(heap, (score, int(nb)))
        while cum < target_area and heap:
            _, u = heappop(heap)
            if used_mask[u] or u in sel or (not candidate_mask[u]):
                continue
            score = self._neighbor_score(int(u), seed_center, ref_normal, centroids, normals)
            if score is None:
                continue
            sel.add(int(u))
            cum += float(areas[u])
            normal_sum = normal_sum + normals[u] * float(max(areas[u], 1e-8))
            ref_normal = _normalize_vec(normal_sum)
            for v in adj[u]:
                if used_mask[v] or v in sel or (not candidate_mask[v]):
                    continue
                nb_score = self._neighbor_score(int(v), seed_center, ref_normal, centroids, normals)
                if nb_score is not None:
                    heappush(heap, (nb_score, int(v)))
        return sel

    def _local_candidate_mask(
        self,
        areas: np.ndarray,
        centroids: np.ndarray,
        used_mask: np.ndarray,
        seed: int,
        target_area: float,
    ) -> np.ndarray:
        available = np.flatnonzero(~used_mask)
        if available.size == 0:
            return np.zeros((len(areas),), dtype=bool)
        seed_center = centroids[int(seed)]
        dists = np.linalg.norm(centroids[available] - seed_center, axis=1)
        order = available[np.argsort(dists, kind="mergesort")]
        candidate_mask = np.zeros((len(areas),), dtype=bool)
        area_budget = max(float(target_area) * self.locality_multiplier, float(areas[int(seed)]))
        accumulated = 0.0
        for idx in order:
            candidate_mask[int(idx)] = True
            accumulated += float(areas[int(idx)])
            if accumulated >= area_budget and int(candidate_mask.sum()) >= self.min_candidate_faces:
                break
        candidate_mask[int(seed)] = True
        return candidate_mask

    def extract(
        self,
        mesh: o3d.geometry.TriangleMesh,
        surface_area_ratio: float,
        max_patch_surface_area_ratio: float,
        total_area: float,
        rng: Optional[np.random.Generator] = None,
    ) -> List[o3d.geometry.TriangleMesh]:
        verts = np.asarray(mesh.vertices)
        tris = np.asarray(mesh.triangles)
        n = len(tris)
        if n == 0:
            return []
        rng = rng or np.random.default_rng()

        adj = _tri_adjacency(tris)
        areas = _tri_areas(verts, tris)
        centroids = _tri_centroids(verts, tris)
        normals = _tri_normals(verts, tris)
        diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
        if diag > 0.0 and self.bridge_neighbors > 0 and self.bridge_radius_ratio > 0.0:
            adj = _augment_adjacency_with_spatial_bridges(
                adj,
                centroids,
                radius=float(diag * self.bridge_radius_ratio),
                max_neighbors=self.bridge_neighbors,
            )
        target_total = total_area * surface_area_ratio
        target_per_patch = total_area * max_patch_surface_area_ratio
        used_mask = np.zeros(n, dtype=bool)
        out: List[o3d.geometry.TriangleMesh] = []
        cum_area = 0.0

        while cum_area < target_total:
            avail = np.flatnonzero(~used_mask)
            if avail.size == 0:
                break
            remaining_target = target_total - cum_area
            target_for_patch = min(target_per_patch, remaining_target)
            weights = np.clip(areas[avail], 1e-12, None)
            probs = weights / float(weights.sum())
            seed = int(rng.choice(avail, p=probs))
            candidate_mask = self._local_candidate_mask(areas, centroids, used_mask, seed, target_for_patch)
            sel = self._grow_patch(adj, areas, centroids, normals, used_mask, candidate_mask, seed, target_for_patch)
            if sel:
                chosen = np.asarray(sorted(sel), dtype=np.int64)
                patch_area = float(areas[chosen].sum())
                if patch_area < 0.55 * float(target_for_patch):
                    broader_mask = self._local_candidate_mask(
                        areas,
                        centroids,
                        used_mask,
                        seed,
                        target_for_patch * 1.6,
                    )
                    sel = self._grow_patch(adj, areas, centroids, normals, used_mask, broader_mask, seed, target_for_patch)
            if not sel:
                break
            chosen = np.asarray(sorted(sel), dtype=np.int64)
            used_mask[chosen] = True
            patch_area = float(areas[chosen].sum())
            if patch_area <= 0.0:
                break
            cum_area += patch_area
            out.append(_submesh(verts, tris, sel))
            if self.single_patch:
                break
        return out


class SimpleRandomGrowExtractor(PatchExtractor):
    def __init__(
        self,
        single_patch: bool = True,
        locality_multiplier: float = 1.7,
        min_candidate_faces: int = 24,
    ):
        self.single_patch = bool(single_patch)
        self.locality_multiplier = float(max(1.0, locality_multiplier))
        self.min_candidate_faces = max(8, int(min_candidate_faces))

    def _local_candidate_mask(
        self,
        areas: np.ndarray,
        centroids: np.ndarray,
        used_mask: np.ndarray,
        seed: int,
        target_area: float,
    ) -> np.ndarray:
        available = np.flatnonzero(~used_mask)
        if available.size == 0:
            return np.zeros((len(areas),), dtype=bool)
        seed_center = centroids[int(seed)]
        dists = np.linalg.norm(centroids[available] - seed_center, axis=1)
        order = available[np.argsort(dists, kind="mergesort")]
        candidate_mask = np.zeros((len(areas),), dtype=bool)
        area_budget = max(float(target_area) * self.locality_multiplier, float(areas[int(seed)]))
        accumulated = 0.0
        for idx in order:
            candidate_mask[int(idx)] = True
            accumulated += float(areas[int(idx)])
            if accumulated >= area_budget and int(candidate_mask.sum()) >= self.min_candidate_faces:
                break
        candidate_mask[int(seed)] = True
        return candidate_mask

    def _grow_patch(
        self,
        adj: List[List[int]],
        areas: np.ndarray,
        centroids: np.ndarray,
        used_mask: np.ndarray,
        candidate_mask: np.ndarray,
        seed: int,
        target_area: float,
    ) -> Set[int]:
        selected: Set[int] = {int(seed)}
        seed_center = centroids[int(seed)]
        frontier = []
        frontier_seen = set()
        for nb in adj[int(seed)]:
            nb = int(nb)
            if used_mask[nb] or (not candidate_mask[nb]):
                continue
            heappush(frontier, (float(np.linalg.norm(centroids[nb] - seed_center)), nb))
            frontier_seen.add(nb)
        patch_area = float(areas[int(seed)])
        while frontier and patch_area < target_area:
            _, tri = heappop(frontier)
            if used_mask[tri] or tri in selected or (not candidate_mask[tri]):
                continue
            selected.add(tri)
            patch_area += float(areas[tri])
            for nb in adj[tri]:
                nb = int(nb)
                if used_mask[nb] or nb in selected or nb in frontier_seen or (not candidate_mask[nb]):
                    continue
                heappush(frontier, (float(np.linalg.norm(centroids[nb] - seed_center)), nb))
                frontier_seen.add(nb)
        return selected

    def extract(
        self,
        mesh: o3d.geometry.TriangleMesh,
        surface_area_ratio: float,
        max_patch_surface_area_ratio: float,
        total_area: float,
        rng: Optional[np.random.Generator] = None,
    ) -> List[o3d.geometry.TriangleMesh]:
        verts = np.asarray(mesh.vertices)
        tris = np.asarray(mesh.triangles)
        n = len(tris)
        if n == 0:
            return []
        rng = rng or np.random.default_rng()

        adj = _tri_adjacency(tris)
        areas = _tri_areas(verts, tris)
        centroids = _tri_centroids(verts, tris)
        target_total = total_area * surface_area_ratio
        target_per_patch = total_area * max_patch_surface_area_ratio
        used_mask = np.zeros(n, dtype=bool)
        out: List[o3d.geometry.TriangleMesh] = []
        covered = 0.0

        while covered < target_total:
            available = np.flatnonzero(~used_mask)
            if available.size == 0:
                break
            remaining_target = target_total - covered
            target_for_patch = min(target_per_patch, remaining_target)
            weights = np.clip(areas[available], 1e-12, None)
            probs = weights / float(weights.sum())
            seed = int(rng.choice(available, p=probs))
            candidate_mask = self._local_candidate_mask(areas, centroids, used_mask, seed, target_for_patch)
            selected = self._grow_patch(adj, areas, centroids, used_mask, candidate_mask, seed, target_for_patch)
            if selected:
                chosen = np.asarray(sorted(selected), dtype=np.int64)
                patch_area = float(areas[chosen].sum())
                if patch_area < 0.60 * float(target_for_patch):
                    broader_mask = self._local_candidate_mask(
                        areas,
                        centroids,
                        used_mask,
                        seed,
                        target_for_patch * 1.8,
                    )
                    selected = self._grow_patch(adj, areas, centroids, used_mask, broader_mask, seed, target_for_patch)
            if not selected:
                break
            chosen = np.asarray(sorted(selected), dtype=np.int64)
            used_mask[chosen] = True
            patch_area = float(areas[chosen].sum())
            if patch_area <= 0.0:
                break
            covered += patch_area
            out.append(_submesh(verts, tris, selected))
            if self.single_patch:
                break
        return out


class NormalSimilarityExtractor(PatchExtractor):
    def __init__(self, normal_threshold: float = 0.90, single_patch: bool = False):
        self.normal_threshold = float(normal_threshold)
        self.single_patch = bool(single_patch)

    def _grow_patch(
        self,
        adj: List[List[int]],
        areas: np.ndarray,
        normals: np.ndarray,
        centroids: np.ndarray,
        used_mask: np.ndarray,
        seed: int,
        target_area: float,
    ) -> Set[int]:
        sel: Set[int] = {int(seed)}
        cum = float(areas[seed])
        seed_normal = normals[seed]
        seed_center = centroids[seed]
        queued = np.zeros((len(adj),), dtype=bool)
        heap = []
        for nb in adj[int(seed)]:
            if used_mask[nb] or queued[nb]:
                continue
            queued[nb] = True
            score = -float(np.dot(normals[nb], seed_normal)) + 0.25 * float(np.linalg.norm(centroids[nb] - seed_center))
            heappush(heap, (score, int(nb)))
        while cum < target_area and heap:
            _, u = heappop(heap)
            if used_mask[u] or u in sel:
                continue
            if float(np.dot(normals[u], seed_normal)) < self.normal_threshold:
                continue
            sel.add(int(u))
            cum += float(areas[u])
            for v in adj[u]:
                if used_mask[v] or v in sel or queued[v]:
                    continue
                queued[v] = True
                score = -float(np.dot(normals[v], seed_normal)) + 0.25 * float(np.linalg.norm(centroids[v] - seed_center))
                heappush(heap, (score, int(v)))
        return sel

    def extract(
        self,
        mesh: o3d.geometry.TriangleMesh,
        surface_area_ratio: float,
        max_patch_surface_area_ratio: float,
        total_area: float,
        rng: Optional[np.random.Generator] = None,
    ) -> List[o3d.geometry.TriangleMesh]:
        verts = np.asarray(mesh.vertices)
        tris = np.asarray(mesh.triangles)
        normals = _tri_normals(verts, tris)
        n = len(tris)
        if n == 0:
            return []
        rng = rng or np.random.default_rng()

        adj = _tri_adjacency(tris)
        areas = _tri_areas(verts, tris)
        centroids = _tri_centroids(verts, tris)
        target_total = total_area * surface_area_ratio
        target_per_patch = total_area * max_patch_surface_area_ratio
        used_mask = np.zeros(n, dtype=bool)
        out: List[o3d.geometry.TriangleMesh] = []
        cum_area = 0.0

        while cum_area < target_total:
            avail = np.flatnonzero(~used_mask)
            if avail.size == 0:
                break
            remaining_target = target_total - cum_area
            target_for_patch = min(target_per_patch, remaining_target)
            weights = np.clip(areas[avail], 1e-12, None)
            probs = weights / float(weights.sum())
            seed = int(rng.choice(avail, p=probs))
            sel = self._grow_patch(adj, areas, normals, centroids, used_mask, seed, target_for_patch)
            if not sel:
                break
            chosen = np.asarray(sorted(sel), dtype=np.int64)
            used_mask[chosen] = True
            patch_area = float(areas[chosen].sum())
            if patch_area <= 0.0:
                break
            cum_area += patch_area
            out.append(_submesh(verts, tris, sel))
            if self.single_patch:
                break
        return out
