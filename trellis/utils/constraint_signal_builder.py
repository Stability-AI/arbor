from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
import torch

from .o_voxel_runtime import ensure_repo_o_voxel_on_path


_AABB = [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]


@dataclass
class ConstraintSignalStats:
    normal_match_ratio: float
    hull_voxel_count: int
    avoidance_voxel_count: int
    touchable_voxel_count: int
    active_voxel_count: int


@dataclass
class ConstraintSignalCache:
    resolution: int
    hull_normals_source_keys: Optional[torch.Tensor]
    hull_normals_source_values: Optional[torch.Tensor]
    avoidance_normals_source_keys: Optional[torch.Tensor]
    avoidance_normals_source_values: Optional[torch.Tensor]
    touchable_normals_source_keys: Optional[torch.Tensor]
    touchable_normals_source_values: Optional[torch.Tensor]
    components: List[Dict[str, torch.Tensor]]
    all_hull: bool
    all_avoidance: bool
    all_touchable: bool


def _mesh_empty(mesh: Optional[o3d.geometry.TriangleMesh]) -> bool:
    return mesh is None or (not mesh.has_vertices()) or len(mesh.vertices) == 0 or len(mesh.triangles) == 0


def _coords_to_keys(coords: torch.Tensor) -> torch.Tensor:
    ensure_repo_o_voxel_on_path()
    ensure_repo_o_voxel_on_path()
    import o_voxel

    if coords.numel() == 0:
        return torch.empty((0,), dtype=torch.int64)
    coords_i32 = coords.to(dtype=torch.int32, device="cpu")
    return o_voxel.serialize.encode_seq(coords_i32).to(torch.int64)


def _lookup_values_by_keys(
    target_keys: torch.Tensor,
    source_keys: torch.Tensor,
    source_values: torch.Tensor,
    default_value: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map source values onto target key domain.

    Returns:
        out: [Nt, C]
        matched: [Nt] bool
    """
    if target_keys.numel() == 0:
        return (
            torch.empty((0, source_values.shape[1]), dtype=source_values.dtype),
            torch.empty((0,), dtype=torch.bool),
        )

    if source_keys.numel() == 0:
        out = torch.full(
            (target_keys.shape[0], source_values.shape[1]),
            float(default_value),
            dtype=source_values.dtype,
        )
        return out, torch.zeros((target_keys.shape[0],), dtype=torch.bool)

    order = torch.argsort(source_keys)
    src_sorted = source_keys[order]
    src_values_sorted = source_values[order]

    pos = torch.searchsorted(src_sorted, target_keys)
    valid = pos < src_sorted.shape[0]
    valid = valid & (src_sorted[pos.clamp(max=src_sorted.shape[0] - 1)] == target_keys)

    out = torch.full(
        (target_keys.shape[0], source_values.shape[1]),
        float(default_value),
        dtype=source_values.dtype,
    )
    if bool(valid.any()):
        out[valid] = src_values_sorted[pos[valid]]
    return out, valid


def _lookup_values_by_sorted_keys(
    target_keys: torch.Tensor,
    source_keys_sorted: torch.Tensor,
    source_values_sorted: torch.Tensor,
    default_value: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if target_keys.numel() == 0:
        return (
            torch.empty((0, source_values_sorted.shape[1]), dtype=source_values_sorted.dtype),
            torch.empty((0,), dtype=torch.bool),
        )

    if source_keys_sorted.numel() == 0:
        out = torch.full(
            (target_keys.shape[0], source_values_sorted.shape[1]),
            float(default_value),
            dtype=source_values_sorted.dtype,
        )
        return out, torch.zeros((target_keys.shape[0],), dtype=torch.bool)

    pos = torch.searchsorted(source_keys_sorted, target_keys)
    valid = pos < source_keys_sorted.shape[0]
    valid = valid & (source_keys_sorted[pos.clamp(max=source_keys_sorted.shape[0] - 1)] == target_keys)

    out = torch.full(
        (target_keys.shape[0], source_values_sorted.shape[1]),
        float(default_value),
        dtype=source_values_sorted.dtype,
    )
    if bool(valid.any()):
        out[valid] = source_values_sorted[pos[valid]]
    return out, valid


def _build_minimal_trimesh_scene(mesh: o3d.geometry.TriangleMesh):
    import trimesh
    import trimesh.visual
    import trimesh.visual.material

    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    if vertices.shape[0] == 0 or faces.shape[0] == 0:
        return None

    if not mesh.has_vertex_normals() or len(mesh.vertex_normals) != vertices.shape[0]:
        mesh = o3d.geometry.TriangleMesh(mesh)
        mesh.compute_vertex_normals()
    vertex_normals = np.asarray(mesh.vertex_normals, dtype=np.float32)

    tri = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if vertex_normals.shape[0] == vertices.shape[0]:
        tri.vertex_normals = vertex_normals

    uv = np.zeros((vertices.shape[0], 2), dtype=np.float32)
    material = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[255, 255, 255, 255],
        metallicFactor=0.0,
        roughnessFactor=1.0,
        alphaMode="OPAQUE",
        alphaCutoff=0.5,
    )
    tri.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return trimesh.Scene([tri])


def _volumetric_surface_normals_u8(
    mesh: o3d.geometry.TriangleMesh,
    target_coords: torch.Tensor,
    resolution: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample normals using O-Voxel volumetric-attribute rasterization.

    This matches Trellis2 texture/normal voxelization behavior.
    """
    ensure_repo_o_voxel_on_path()
    import o_voxel

    n = int(target_coords.shape[0])
    if n == 0:
        return torch.empty((0, 3), dtype=torch.uint8), torch.empty((0,), dtype=torch.bool)

    scene = _build_minimal_trimesh_scene(mesh)
    if scene is None:
        return torch.full((n, 3), 127, dtype=torch.uint8), torch.zeros((n,), dtype=torch.bool)

    coords_attr, attrs = o_voxel.convert.textured_mesh_to_volumetric_attr(
        scene,
        grid_size=int(resolution),
        aabb=_AABB,
        timing=False,
    )
    if coords_attr is None or coords_attr.numel() == 0 or "normal" not in attrs:
        return torch.full((n, 3), 127, dtype=torch.uint8), torch.zeros((n,), dtype=torch.bool)

    coords_attr = coords_attr.to(dtype=torch.int32, device="cpu")
    normals_attr = attrs["normal"].to(dtype=torch.uint8, device="cpu")

    src_keys = _coords_to_keys(coords_attr)
    tgt_keys = _coords_to_keys(target_coords.to(dtype=torch.int32, device="cpu"))
    mapped, matched = _lookup_values_by_keys(
        target_keys=tgt_keys,
        source_keys=src_keys,
        source_values=normals_attr.to(dtype=torch.float32),
        default_value=127.0,
    )
    return mapped.round().to(torch.uint8).contiguous(), matched


def _prepare_volumetric_surface_normals_cache(
    mesh: o3d.geometry.TriangleMesh,
    resolution: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    ensure_repo_o_voxel_on_path()
    import o_voxel

    scene = _build_minimal_trimesh_scene(mesh)
    if scene is None:
        return None, None

    coords_attr, attrs = o_voxel.convert.textured_mesh_to_volumetric_attr(
        scene,
        grid_size=int(resolution),
        aabb=_AABB,
        timing=False,
    )
    if coords_attr is None or coords_attr.numel() == 0 or "normal" not in attrs:
        return None, None

    coords_attr = coords_attr.to(dtype=torch.int32, device="cpu")
    normals_attr = attrs["normal"].to(dtype=torch.uint8, device="cpu")
    src_keys = _coords_to_keys(coords_attr)
    order = torch.argsort(src_keys)
    return src_keys[order].contiguous(), normals_attr[order].contiguous()


def _voxelize_mesh_coords(mesh: o3d.geometry.TriangleMesh, resolution: int) -> torch.Tensor:
    ensure_repo_o_voxel_on_path()
    import o_voxel

    if _mesh_empty(mesh):
        return torch.empty((0, 3), dtype=torch.int32)

    verts = torch.from_numpy(np.asarray(mesh.vertices, dtype=np.float32))
    faces = torch.from_numpy(np.asarray(mesh.triangles, dtype=np.int64))

    coords, _, _ = o_voxel.convert.mesh_to_flexible_dual_grid(
        verts,
        faces,
        grid_size=int(resolution),
        aabb=_AABB,
        face_weight=1.0,
        boundary_weight=0.2,
        regularization_weight=1e-2,
        timing=False,
    )
    return coords.to(dtype=torch.int32, device="cpu")


def _voxelize_mesh_keys(mesh: o3d.geometry.TriangleMesh, resolution: int) -> torch.Tensor:
    coords = _voxelize_mesh_coords(mesh, resolution=resolution)
    if coords.numel() == 0:
        return torch.empty((0,), dtype=torch.int64)
    keys = _coords_to_keys(coords)
    return torch.unique(keys, sorted=True).contiguous()


def _extract_constraint_components(geometry_constraint: Optional[Dict]) -> List[Dict]:
    if not isinstance(geometry_constraint, dict):
        return []
    comps = geometry_constraint.get("components")
    if not isinstance(comps, list):
        return []
    out = []
    for c in comps:
        if not isinstance(c, dict):
            continue
        mesh = c.get("mesh")
        if _mesh_empty(mesh):
            continue
        tag = str(c.get("tag", "hull")).lower()
        out.append({"mesh": mesh, "tag": tag, "name": c.get("name", "")})
    return out


def _default_component_from_merged_mesh(geometry_constraint: Optional[Dict]) -> List[Dict]:
    if not isinstance(geometry_constraint, dict):
        return []
    merged = geometry_constraint.get("mesh")
    if _mesh_empty(merged):
        return []
    return [{"mesh": merged, "tag": "hull", "name": "MergedConstraint"}]


def _merge_component_meshes_by_tag(components: Sequence[Dict], tag: str) -> Optional[o3d.geometry.TriangleMesh]:
    meshes = [
        o3d.geometry.TriangleMesh(component["mesh"])
        for component in components
        if str(component.get("tag", "hull")).lower() == str(tag).lower() and not _mesh_empty(component.get("mesh"))
    ]
    if len(meshes) == 0:
        return None

    merged = o3d.geometry.TriangleMesh()
    vert_offset = 0
    merged_vertices = []
    merged_triangles = []
    merged_vertex_normals = []
    for mesh in meshes:
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        triangles = np.asarray(mesh.triangles, dtype=np.int32)
        if vertices.shape[0] == 0 or triangles.shape[0] == 0:
            continue
        merged_vertices.append(vertices)
        merged_triangles.append(triangles + int(vert_offset))
        if mesh.has_vertex_normals() and len(mesh.vertex_normals) == vertices.shape[0]:
            merged_vertex_normals.append(np.asarray(mesh.vertex_normals, dtype=np.float64))
        else:
            merged_vertex_normals.append(None)
        vert_offset += int(vertices.shape[0])

    if len(merged_vertices) == 0:
        return None

    merged.vertices = o3d.utility.Vector3dVector(np.concatenate(merged_vertices, axis=0))
    merged.triangles = o3d.utility.Vector3iVector(np.concatenate(merged_triangles, axis=0))
    if all(normals is not None for normals in merged_vertex_normals):
        merged.vertex_normals = o3d.utility.Vector3dVector(np.concatenate(merged_vertex_normals, axis=0))
    return merged


def build_constraint_signal_cache(
    geometry_constraint: Optional[Dict],
    resolution: int,
) -> ConstraintSignalCache:
    comps = _extract_constraint_components(geometry_constraint)
    if len(comps) == 0:
        comps = _default_component_from_merged_mesh(geometry_constraint)

    hull_mesh = _merge_component_meshes_by_tag(comps, "hull")
    avoidance_mesh = _merge_component_meshes_by_tag(comps, "avoidance")
    touchable_mesh = _merge_component_meshes_by_tag(comps, "touchable")

    hull_normals_source_keys = None
    hull_normals_source_values = None
    avoidance_normals_source_keys = None
    avoidance_normals_source_values = None
    touchable_normals_source_keys = None
    touchable_normals_source_values = None
    if not _mesh_empty(hull_mesh):
        hull_normals_source_keys, hull_normals_source_values = _prepare_volumetric_surface_normals_cache(
            hull_mesh,
            resolution=int(resolution),
        )
    if not _mesh_empty(avoidance_mesh):
        avoidance_normals_source_keys, avoidance_normals_source_values = _prepare_volumetric_surface_normals_cache(
            avoidance_mesh,
            resolution=int(resolution),
        )
    if not _mesh_empty(touchable_mesh):
        touchable_normals_source_keys, touchable_normals_source_values = _prepare_volumetric_surface_normals_cache(
            touchable_mesh,
            resolution=int(resolution),
        )

    has_hull = any(str(comp.get("tag", "hull")).lower() == "hull" for comp in comps)
    has_avoid = any(str(comp.get("tag", "hull")).lower() == "avoidance" for comp in comps)
    has_touch = any(str(comp.get("tag", "hull")).lower() == "touchable" for comp in comps)

    cached_components: List[Dict[str, torch.Tensor]] = []
    if not (
        (has_hull and not has_avoid and not has_touch)
        or (has_avoid and not has_hull and not has_touch)
        or (has_touch and not has_hull and not has_avoid)
    ):
        for comp in comps:
            comp_keys = _voxelize_mesh_keys(comp["mesh"], resolution=resolution)
            if comp_keys.numel() == 0:
                continue
            cached_components.append(
                {
                    "tag": str(comp.get("tag", "hull")).lower(),
                    "keys": comp_keys,
                }
            )

    return ConstraintSignalCache(
        resolution=int(resolution),
        hull_normals_source_keys=hull_normals_source_keys,
        hull_normals_source_values=hull_normals_source_values,
        avoidance_normals_source_keys=avoidance_normals_source_keys,
        avoidance_normals_source_values=avoidance_normals_source_values,
        touchable_normals_source_keys=touchable_normals_source_keys,
        touchable_normals_source_values=touchable_normals_source_values,
        components=cached_components,
        all_hull=bool(has_hull and not has_avoid and not has_touch),
        all_avoidance=bool(has_avoid and not has_hull and not has_touch),
        all_touchable=bool(has_touch and not has_hull and not has_avoid),
    )


def build_constraint_signal_attrs_for_ovoxel(
    voxel_indices: torch.Tensor,
    geometry_constraint: Optional[Dict],
    resolution: int,
    signal_cache: Optional[ConstraintSignalCache] = None,
) -> Tuple[torch.Tensor, ConstraintSignalStats]:
    """Build 6-channel signal attrs per active O-Voxel index.

    Channel layout:
      c0:c2 = normals (uint8 in [0,255])
      c3    = hull-positive flag (0 or 255)
      c4    = avoidance-negative flag (0 or 255)
      c5    = touchable-support flag (0 or 255)
    """
    target_coords = voxel_indices.to(dtype=torch.int32, device="cpu")
    n = int(target_coords.shape[0])
    if n == 0:
        empty = torch.empty((0, 6), dtype=torch.uint8)
        stats = ConstraintSignalStats(0.0, 0, 0, 0, 0)
        return empty, stats

    tgt_keys = _coords_to_keys(target_coords)
    normals_u8 = torch.full((n, 3), 127, dtype=torch.uint8)
    matched = torch.zeros((n,), dtype=torch.bool)

    cache = signal_cache
    if cache is None or int(cache.resolution) != int(resolution):
        cache = build_constraint_signal_cache(geometry_constraint, resolution=resolution)

    hull_mask = torch.zeros((n,), dtype=torch.bool)
    avoid_mask = torch.zeros((n,), dtype=torch.bool)
    touch_mask = torch.zeros((n,), dtype=torch.bool)

    if cache.all_hull:
        hull_mask = torch.ones((n,), dtype=torch.bool)
    elif cache.all_avoidance:
        avoid_mask = torch.ones((n,), dtype=torch.bool)
    elif cache.all_touchable:
        touch_mask = torch.ones((n,), dtype=torch.bool)
    else:
        for comp in cache.components:
            membership, _ = _lookup_values_by_keys(
                target_keys=tgt_keys,
                source_keys=comp["keys"],
                source_values=torch.ones((comp["keys"].shape[0], 1), dtype=torch.float32),
                default_value=0.0,
            )
            m = membership[:, 0] > 0.5
            tag = str(comp["tag"]).lower()
            if tag == "avoidance":
                avoid_mask |= m
            elif tag == "touchable":
                touch_mask |= m
            else:
                hull_mask |= m

    def _assign_normals(
        active_mask: torch.Tensor,
        source_keys: Optional[torch.Tensor],
        source_values: Optional[torch.Tensor],
    ) -> None:
        nonlocal normals_u8, matched
        if source_keys is None or source_values is None or not bool(active_mask.any()):
            return
        active_idx = torch.nonzero(active_mask, as_tuple=False).view(-1)
        mapped, local_matched = _lookup_values_by_sorted_keys(
            target_keys=tgt_keys[active_idx],
            source_keys_sorted=source_keys,
            source_values_sorted=source_values.to(dtype=torch.float32),
            default_value=127.0,
        )
        normals_u8[active_idx] = mapped.round().to(torch.uint8).contiguous()
        matched[active_idx] = local_matched

    touch_priority_mask = touch_mask
    avoidance_priority_mask = avoid_mask & (~touch_priority_mask)
    hull_priority_mask = hull_mask & (~touch_priority_mask) & (~avoidance_priority_mask)

    _assign_normals(
        touch_priority_mask,
        cache.touchable_normals_source_keys,
        cache.touchable_normals_source_values,
    )
    _assign_normals(
        avoidance_priority_mask,
        cache.avoidance_normals_source_keys,
        cache.avoidance_normals_source_values,
    )
    _assign_normals(
        hull_priority_mask,
        cache.hull_normals_source_keys,
        cache.hull_normals_source_values,
    )

    flags = torch.zeros((n, 3), dtype=torch.uint8)
    flags[:, 0] = hull_mask.to(torch.uint8) * 255
    flags[:, 1] = avoid_mask.to(torch.uint8) * 255
    flags[:, 2] = touch_mask.to(torch.uint8) * 255

    attrs = torch.cat([normals_u8, flags], dim=1).contiguous()

    stats = ConstraintSignalStats(
        normal_match_ratio=float(matched.float().mean().item()) if n > 0 else 0.0,
        hull_voxel_count=int(hull_mask.sum().item()),
        avoidance_voxel_count=int(avoid_mask.sum().item()),
        touchable_voxel_count=int(touch_mask.sum().item()),
        active_voxel_count=n,
    )
    return attrs, stats


def align_features_by_coords(
    target_coords: torch.Tensor,
    source_coords: torch.Tensor,
    source_feats: torch.Tensor,
    default_value: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Align source feats onto target coords via serialized voxel keys.

    Returns:
      aligned_feats: [Nt, C]
      matched_mask: [Nt] bool
    """
    tgt_xyz = target_coords[:, -3:].to(dtype=torch.int32, device="cpu")
    src_xyz = source_coords[:, -3:].to(dtype=torch.int32, device="cpu")
    tgt_keys = _coords_to_keys(tgt_xyz)
    src_keys = _coords_to_keys(src_xyz)

    aligned, matched = _lookup_values_by_keys(
        target_keys=tgt_keys,
        source_keys=src_keys,
        source_values=source_feats.to(device="cpu"),
        default_value=float(default_value),
    )
    return aligned.to(device=source_feats.device, dtype=source_feats.dtype), matched.to(source_feats.device)
