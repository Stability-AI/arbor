from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np
import open3d as o3d

from .base import ConstraintComponent, ConstraintResult, GeometryConstraint
from .common import (
    canonical_center_and_extent,
    filter_mesh_to_exterior_shell,
    hard_edge_triangle_mesh,
    mesh_empty,
    mesh_bounds,
    normalize_weights,
    sample_float,
    sample_int,
    sample_weighted_key,
    triangle_arrays,
)

TOUCHABLE_MODES = ("top", "bottom", "front", "back", "left", "right", "both", "none")
TOUCHABLE_SHAPES = ("plane", "circle", "triangle", "polygon")
SIDE_NORMALS = {
    "top": np.array([0.0, 1.0, 0.0], dtype=np.float32),
    "bottom": np.array([0.0, -1.0, 0.0], dtype=np.float32),
    "front": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    "back": np.array([0.0, 0.0, -1.0], dtype=np.float32),
    "left": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
    "right": np.array([1.0, 0.0, 0.0], dtype=np.float32),
}
OPPOSITE_PAIRS = (
    ("top", "bottom"),
    ("front", "back"),
    ("left", "right"),
)


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _axis_angle_rotate(vec: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = _normalize(axis)
    vec = np.asarray(vec, dtype=np.float32)
    c = float(np.cos(angle_rad))
    s = float(np.sin(angle_rad))
    return (
        vec * c
        + np.cross(axis, vec) * s
        + axis * np.dot(axis, vec) * (1.0 - c)
    ).astype(np.float32)


def _orthonormal_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    normal = _normalize(normal)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(normal, ref))) > 0.92:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    tangent_u = _normalize(np.cross(normal, ref))
    tangent_v = _normalize(np.cross(normal, tangent_u))
    return tangent_u, tangent_v


def _as_mesh(vertices: np.ndarray, triangles: np.ndarray) -> o3d.geometry.TriangleMesh:
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(vertices, dtype=np.float32))
    mesh.triangles = o3d.utility.Vector3iVector(np.asarray(triangles, dtype=np.int64))
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    return mesh


def _extruded_polygon_mesh(
    polygon: np.ndarray,
    *,
    normal: np.ndarray,
    depth: float,
    outward: bool,
) -> o3d.geometry.TriangleMesh:
    polygon = np.asarray(polygon, dtype=np.float32)
    if polygon.ndim != 2 or polygon.shape[0] < 3:
        return o3d.geometry.TriangleMesh()
    direction = _normalize(normal) * float(depth)
    offset = direction if outward else -direction
    base = polygon
    top = polygon + offset[None, :]
    vertices = np.concatenate([base, top], axis=0)
    n = polygon.shape[0]
    triangles = []
    for idx in range(1, n - 1):
        triangles.append([0, idx, idx + 1])
        triangles.append([n, n + idx + 1, n + idx])
    for idx in range(n):
        nxt = (idx + 1) % n
        triangles.append([idx, nxt, n + nxt])
        triangles.append([idx, n + nxt, n + idx])
    return _as_mesh(vertices, np.asarray(triangles, dtype=np.int64))


def _clip_polygon_against_halfspace(
    polygon: np.ndarray,
    *,
    plane_normal: np.ndarray,
    plane_offset: float,
    eps: float = 1e-5,
) -> np.ndarray:
    points = np.asarray(polygon, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 3:
        return np.zeros((0, 3), dtype=np.float32)

    def signed_distance(point: np.ndarray) -> float:
        return float(np.dot(point, plane_normal) - plane_offset)

    output: list[np.ndarray] = [point.astype(np.float32) for point in points]
    if len(output) < 3:
        return np.zeros((0, 3), dtype=np.float32)

    clipped: list[np.ndarray] = []
    prev = output[-1]
    prev_inside = signed_distance(prev) <= eps
    for curr in output:
        curr_inside = signed_distance(curr) <= eps
        if curr_inside != prev_inside:
            direction = curr - prev
            denom = float(np.dot(direction, plane_normal))
            if abs(denom) > 1e-8:
                t = float((plane_offset - np.dot(prev, plane_normal)) / denom)
                t = float(np.clip(t, 0.0, 1.0))
                clipped.append((prev + direction * t).astype(np.float32))
        if curr_inside:
            clipped.append(curr.astype(np.float32))
        prev = curr
        prev_inside = curr_inside

    if len(clipped) < 3:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(clipped, dtype=np.float32)


def _polygon_area_3d(polygon: np.ndarray, normal: np.ndarray) -> float:
    points = np.asarray(polygon, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 3:
        return 0.0
    cross_sum = np.zeros((3,), dtype=np.float64)
    for idx in range(points.shape[0]):
        a = points[idx]
        b = points[(idx + 1) % points.shape[0]]
        cross_sum += np.cross(a.astype(np.float64), b.astype(np.float64))
    return 0.5 * abs(float(np.dot(cross_sum, _normalize(normal).astype(np.float64))))


def _shape_polygon_2d(
    shape: str,
    *,
    center_uv: np.ndarray,
    scale_u: float,
    scale_v: float,
    rng: np.random.Generator,
    polygon_sides: int,
) -> np.ndarray:
    cu, cv = float(center_uv[0]), float(center_uv[1])
    if shape == "plane":
        return np.asarray(
            [
                [cu - scale_u, cv - scale_v],
                [cu + scale_u, cv - scale_v],
                [cu + scale_u, cv + scale_v],
                [cu - scale_u, cv + scale_v],
            ],
            dtype=np.float32,
        )
    if shape == "circle":
        num = max(12, int(polygon_sides))
        angles = np.linspace(0.0, 2.0 * np.pi, num=num, endpoint=False, dtype=np.float32)
        return np.stack(
            [
                cu + np.cos(angles) * scale_u,
                cv + np.sin(angles) * scale_v,
            ],
            axis=1,
        ).astype(np.float32)
    if shape == "triangle":
        angles = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0], dtype=np.float32)
        angle_offset = float(rng.uniform(0.0, 2.0 * np.pi))
        angles = angles + angle_offset
        return np.stack(
            [
                cu + np.cos(angles) * scale_u,
                cv + np.sin(angles) * scale_v,
            ],
            axis=1,
        ).astype(np.float32)
    num = max(5, int(polygon_sides))
    angles = np.linspace(0.0, 2.0 * np.pi, num=num, endpoint=False, dtype=np.float32)
    angle_offset = float(rng.uniform(0.0, 2.0 * np.pi))
    angles = angles + angle_offset
    radial_noise = rng.uniform(0.75, 1.15, size=(num,)).astype(np.float32)
    return np.stack(
        [
            cu + np.cos(angles) * scale_u * radial_noise,
            cv + np.sin(angles) * scale_v * radial_noise,
        ],
        axis=1,
    ).astype(np.float32)


class TouchableConstraint(GeometryConstraint):
    constraint_tag = "touchable"
    family_group = "touchable"
    display_name = "Touchable Surface"

    def __init__(
        self,
        mode_weights: Optional[Mapping[str, float]] = None,
        shape_weights: Optional[Mapping[str, float]] = None,
        tilt_degrees: Sequence[float] = (0.0, 18.0),
        local_radius_ratio: Sequence[float] = (0.14, 0.34),
        anisotropy_ratio: Sequence[float] = (0.7, 1.4),
        num_regions: Sequence[int] = (1, 2),
        expand_all_contacts_ratio: float = 0.70,
        contact_band_ratio: float = 0.02,
        thickness: float = 0.012,
        forbidden_depth_ratio: Sequence[float] = (0.08, 0.18),
        polygon_sides: Sequence[int] = (5, 8),
        max_contact_points: int = 128,
        use_exterior_shell: bool = True,
        shell_resolution: int = 48,
        shell_dilation_steps: int = 1,
    ):
        self.mode_weights = normalize_weights(
            mode_weights,
            allowed=TOUCHABLE_MODES,
            default={"top": 0.18, "bottom": 0.18, "front": 0.12, "back": 0.12, "left": 0.09, "right": 0.09, "both": 0.22, "none": 0.0},
            name="mode_weights",
        )
        self.shape_weights = normalize_weights(
            shape_weights,
            allowed=TOUCHABLE_SHAPES,
            default={"plane": 0.42, "circle": 0.22, "triangle": 0.16, "polygon": 0.20},
            name="shape_weights",
        )
        self.tilt_degrees = tuple(float(x) for x in tilt_degrees)
        self.local_radius_ratio = tuple(float(x) for x in local_radius_ratio)
        self.anisotropy_ratio = tuple(float(x) for x in anisotropy_ratio)
        self.num_regions = tuple(int(x) for x in num_regions)
        self.expand_all_contacts_ratio = float(np.clip(expand_all_contacts_ratio, 0.0, 1.0))
        self.contact_band_ratio = float(max(0.001, contact_band_ratio))
        self.thickness = float(max(0.002, thickness))
        self.forbidden_depth_ratio = tuple(float(x) for x in forbidden_depth_ratio)
        self.polygon_sides = tuple(int(x) for x in polygon_sides)
        self.max_contact_points = max(8, int(max_contact_points))
        self.use_exterior_shell = bool(use_exterior_shell)
        self.shell_resolution = max(24, int(shell_resolution))
        self.shell_dilation_steps = max(0, int(shell_dilation_steps))

    @classmethod
    def gallery_variants(cls):
        return (
            ("top", {"mode_weights": {"top": 1.0, "bottom": 0.0, "both": 0.0, "none": 0.0}}),
            ("bottom", {"mode_weights": {"top": 0.0, "bottom": 1.0, "both": 0.0, "none": 0.0}}),
            ("front", {"mode_weights": {"top": 0.0, "bottom": 0.0, "front": 1.0, "back": 0.0, "left": 0.0, "right": 0.0, "both": 0.0, "none": 0.0}}),
            ("side", {"mode_weights": {"top": 0.0, "bottom": 0.0, "front": 0.0, "back": 0.0, "left": 0.5, "right": 0.5, "both": 0.0, "none": 0.0}}),
            ("both", {"mode_weights": {"top": 0.0, "bottom": 0.0, "both": 1.0, "none": 0.0}}),
            ("slanted", {"tilt_degrees": (12.0, 26.0)}),
        )

    def _sample_mode(self, rng: np.random.Generator) -> list[str]:
        mode = sample_weighted_key(self.mode_weights, rng)
        if mode == "none":
            return []
        if mode == "both":
            pair = OPPOSITE_PAIRS[int(rng.integers(0, len(OPPOSITE_PAIRS)))]
            sides = list(pair)
        else:
            sides = [mode]
        target_regions = sample_int(self.num_regions, rng, "num_regions", minimum=1)
        remaining = [name for name in SIDE_NORMALS.keys() if name not in sides]
        while len(sides) < target_regions and remaining:
            pick = remaining.pop(int(rng.integers(0, len(remaining))))
            sides.append(pick)
        return sides

    def _support_normal(self, side: str, rng: np.random.Generator) -> np.ndarray:
        base = SIDE_NORMALS.get(side, SIDE_NORMALS["top"])
        max_tilt = np.deg2rad(sample_float(self.tilt_degrees, rng, "tilt_degrees", minimum=0.0))
        if max_tilt <= 1e-6:
            return base
        angle = float(rng.uniform(-max_tilt, max_tilt))
        tangent_u, tangent_v = _orthonormal_basis(base)
        around = tangent_u if int(rng.integers(0, 2)) == 0 else tangent_v
        return _normalize(_axis_angle_rotate(base, around, angle))

    def _support_patch(
        self,
        mesh: o3d.geometry.TriangleMesh,
        *,
        side: str,
        rng: np.random.Generator,
    ) -> Optional[dict]:
        if mesh_empty(mesh):
            return None
        verts, tris = triangle_arrays(mesh)
        if verts.shape[0] == 0:
            return None

        normal = self._support_normal(side, rng)
        tangent_u, tangent_v = _orthonormal_basis(normal)
        support_scores = verts @ normal
        support_value = float(support_scores.max())
        _, source_extent = canonical_center_and_extent(mesh)
        min_bound, max_bound = mesh_bounds(mesh)
        contact_band = max(0.003, float(np.linalg.norm(source_extent)) * self.contact_band_ratio)
        contact_mask = support_scores >= (support_value - contact_band)
        contact_points = verts[contact_mask]
        if contact_points.shape[0] == 0:
            contact_points = verts[np.argmax(support_scores)].reshape(1, 3)
        if contact_points.shape[0] > self.max_contact_points:
            select = rng.choice(contact_points.shape[0], size=self.max_contact_points, replace=False)
            contact_points = contact_points[select]

        proj_contact = np.stack([contact_points @ tangent_u, contact_points @ tangent_v], axis=1)
        proj_all = np.stack([verts @ tangent_u, verts @ tangent_v], axis=1)
        span_uv = np.maximum(proj_contact.max(axis=0) - proj_contact.min(axis=0), 1e-4)
        if proj_contact.shape[0] > 1 and rng.random() < self.expand_all_contacts_ratio:
            center_uv = proj_contact.mean(axis=0)
            distances = np.linalg.norm(proj_contact - center_uv[None, :], axis=1)
            all_contact_scale_u = 0.55 * float(span_uv[0])
            all_contact_scale_v = 0.55 * float(span_uv[1])
        else:
            anchor_idx = int(rng.integers(0, proj_contact.shape[0]))
            center_uv = proj_contact[anchor_idx]
            distances = np.linalg.norm(proj_contact - center_uv[None, :], axis=1)
            all_contact_scale_u = 0.0
            all_contact_scale_v = 0.0
        tangent_extent = np.maximum(proj_all.max(axis=0) - proj_all.min(axis=0), 1e-4)
        local_radius = max(
            0.02,
            float(np.percentile(distances, 65)) if distances.size > 1 else 0.0,
            float(np.linalg.norm(tangent_extent) * sample_float(self.local_radius_ratio, rng, "local_radius_ratio", minimum=1e-4)),
        )
        anisotropy = sample_float(self.anisotropy_ratio, rng, "anisotropy_ratio", minimum=1e-3)
        scale_u = float(np.clip(max(local_radius * anisotropy, all_contact_scale_u), 0.02, 0.48 * tangent_extent[0]))
        scale_v = float(np.clip(max(local_radius / max(anisotropy, 1e-3), all_contact_scale_v), 0.02, 0.48 * tangent_extent[1]))
        polygon_sides = sample_int(self.polygon_sides, rng, "polygon_sides", minimum=3)
        shape = sample_weighted_key(self.shape_weights, rng)
        polygon_uv = _shape_polygon_2d(
            shape,
            center_uv=center_uv,
            scale_u=scale_u,
            scale_v=scale_v,
            rng=rng,
            polygon_sides=polygon_sides,
        )
        polygon = (
            polygon_uv[:, 0:1] * tangent_u[None, :]
            + polygon_uv[:, 1:2] * tangent_v[None, :]
            + normal[None, :] * support_value
        ).astype(np.float32)

        touch_mesh = _extruded_polygon_mesh(
            polygon,
            normal=normal,
            depth=self.thickness,
            outward=False,
        )
        forbidden_depth = max(0.02, float(np.linalg.norm(source_extent)) * sample_float(self.forbidden_depth_ratio, rng, "forbidden_depth_ratio", minimum=1e-4))
        touch_mesh = hard_edge_triangle_mesh(touch_mesh)
        forbidden_mesh = hard_edge_triangle_mesh(
            _extruded_polygon_mesh(
                polygon,
                normal=normal,
                depth=forbidden_depth,
                outward=True,
            )
        )
        if mesh_empty(touch_mesh) or mesh_empty(forbidden_mesh):
            return None
        return {
            "mesh": touch_mesh,
            "forbidden_mesh": forbidden_mesh,
            "side": side,
            "shape": shape,
            "normal": normal.astype(np.float32).tolist(),
            "support_value": support_value,
            "contact_count": int(contact_points.shape[0]),
            "center": polygon.mean(axis=0).astype(np.float32).tolist(),
            "polygon": polygon.astype(np.float32),
            "polygon_vertices": polygon.astype(np.float32).tolist(),
            "bounds_min": min_bound.astype(np.float32).tolist(),
            "bounds_max": max_bound.astype(np.float32).tolist(),
            "polygon_sides": int(polygon.shape[0]),
            "scale_u": float(scale_u),
            "scale_v": float(scale_v),
            "forbidden_depth": float(forbidden_depth),
        }

    def _clip_touch_patches(self, patches: list[dict]) -> list[dict]:
        if len(patches) <= 1:
            out: list[dict] = []
            for patch in patches:
                item = dict(patch)
                item["clipped_by_touchable"] = False
                item["touch_mesh"] = item["mesh"]
                out.append(item)
            return out
        out: list[dict] = []
        for idx, patch in enumerate(patches):
            original_polygon = np.asarray(patch["polygon"], dtype=np.float32)
            clipped_polygon = original_polygon.copy()
            for other_idx, other in enumerate(patches):
                if other_idx == idx:
                    continue
                clipped_polygon = _clip_polygon_against_halfspace(
                    clipped_polygon,
                    plane_normal=np.asarray(other["normal"], dtype=np.float32),
                    plane_offset=float(other["support_value"]),
                )
                if clipped_polygon.shape[0] < 3:
                    break
            original_area = _polygon_area_3d(original_polygon, np.asarray(patch["normal"], dtype=np.float32))
            clipped_area = _polygon_area_3d(clipped_polygon, np.asarray(patch["normal"], dtype=np.float32))
            if clipped_polygon.shape[0] >= 3 and clipped_area >= max(1e-5, 0.08 * original_area):
                patch = dict(patch)
                patch["polygon"] = clipped_polygon.astype(np.float32)
                patch["polygon_vertices"] = clipped_polygon.astype(np.float32).tolist()
                patch["clipped_by_touchable"] = True
                patch["touch_mesh"] = hard_edge_triangle_mesh(
                    _extruded_polygon_mesh(
                        clipped_polygon,
                        normal=np.asarray(patch["normal"], dtype=np.float32),
                        depth=self.thickness,
                        outward=False,
                    )
                )
                patch["forbidden_mesh"] = hard_edge_triangle_mesh(
                    _extruded_polygon_mesh(
                        clipped_polygon,
                        normal=np.asarray(patch["normal"], dtype=np.float32),
                        depth=float(patch["forbidden_depth"]),
                        outward=True,
                    )
                )
            else:
                patch = dict(patch)
                patch["clipped_by_touchable"] = False
                patch["touch_mesh"] = patch["mesh"]
            out.append(patch)
        return out

    def apply(
        self,
        mesh: o3d.geometry.TriangleMesh,
        rng: Optional[np.random.Generator] = None,
        context: Optional[dict] = None,
    ) -> ConstraintResult:
        if mesh_empty(mesh):
            return self._empty_result()
        rng = rng or np.random.default_rng()
        working = o3d.geometry.TriangleMesh(mesh)
        if self.use_exterior_shell:
            shell_mesh, applied = filter_mesh_to_exterior_shell(
                working,
                resolution=self.shell_resolution,
                dilation_steps=self.shell_dilation_steps,
            )
            if applied and not mesh_empty(shell_mesh):
                working = shell_mesh
        sides = self._sample_mode(rng)
        if len(sides) == 0:
            return self._empty_result({"empty_reason": "touchable_none"})

        patches = []
        for side in sides:
            built = self._support_patch(working, side=side, rng=rng)
            if built is None:
                continue
            patches.append(built)

        patches = self._clip_touch_patches(patches)
        components = []
        for built in patches:
            touch_mesh = built["touch_mesh"]
            if mesh_empty(touch_mesh):
                continue
            components.append(
                ConstraintComponent(
                    name=f"Touchable{str(built['side']).title()}",
                    tag="touchable",
                    mesh=touch_mesh,
                    aux={
                        "family": "touchable",
                        "side": built["side"],
                        "shape": built["shape"],
                        "normal": built["normal"],
                        "support_value": built["support_value"],
                        "contact_count": built["contact_count"],
                        "center": built["center"],
                        "polygon_vertices": built["polygon_vertices"],
                        "forbidden_mesh": built["forbidden_mesh"],
                        "polygon_sides": built["polygon_sides"],
                        "clipped_by_touchable": bool(built.get("clipped_by_touchable", False)),
                    },
                )
            )

        if len(components) == 0:
            return self._empty_result({"empty_reason": "touchable_failed"})
        return self._composite_result(
            components,
            aux={
                "family": "touchable",
                "mode": "both" if len(components) == 2 else str(sides[0]),
                "sides": [str(side) for side in sides],
                "shapes": [str(component.aux.get("shape", "")) for component in components],
                "component_count": int(len(components)),
            },
        )
