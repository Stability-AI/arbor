"""Core mixins for local Trellis2 geometry-constraint latents."""

from typing import Dict, Optional, Tuple

import time

import numpy as np
import open3d as o3d
import torch

from ..utils import trellis2_local
from ..utils.constraint_signal_builder import build_constraint_signal_attrs_for_ovoxel, build_constraint_signal_cache
from ..utils.constraint_targets import build_constraint_eval_targets


def mesh_o3d_from_vertices_faces(vertices: torch.Tensor, faces: torch.Tensor) -> o3d.geometry.TriangleMesh:
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices.detach().cpu().numpy())
    mesh.triangles = o3d.utility.Vector3iVector(faces.detach().cpu().numpy())
    return mesh


def coords_to_unit_pos(coords: torch.Tensor, grid_size: int) -> torch.Tensor:
    """Convert integer grid coords in [0, grid_size) to normalized [-0.5, 0.5]."""
    return (coords.float() + 0.5) / float(grid_size) - 0.5


def unit_pos_to_grid_coords(points: np.ndarray, grid_size: int) -> np.ndarray:
    """Map normalized [-0.5, 0.5] positions to nearest integer grid coordinates."""
    grid = np.rint((points + 0.5) * float(grid_size) - 0.5).astype(np.int32)
    return np.clip(grid, 0, grid_size - 1)


def voxelize_mesh_surface(mesh: o3d.geometry.TriangleMesh, resolution: int) -> torch.Tensor:
    """Voxelize mesh surface to dense occupancy [R, R, R] in canonical [-0.5, 0.5]^3."""
    occ = torch.zeros((resolution, resolution, resolution), dtype=torch.bool)
    if mesh is None or not mesh.has_vertices() or len(mesh.vertices) == 0:
        return occ

    voxel_size = 1.0 / float(resolution)
    voxel_grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        mesh,
        voxel_size=voxel_size,
        min_bound=(-0.5, -0.5, -0.5),
        max_bound=(0.5, 0.5, 0.5),
    )

    voxels = voxel_grid.get_voxels()
    if len(voxels) == 0:
        return occ

    indices = np.asarray([v.grid_index for v in voxels], dtype=np.int64)
    indices = np.clip(indices, 0, resolution - 1)
    occ[indices[:, 0], indices[:, 1], indices[:, 2]] = True
    return occ


def _downsample_faces_deterministic(faces: np.ndarray, max_faces: int) -> np.ndarray:
    """Deterministically subsample triangle rows to bound worst-case encode cost."""
    if faces.shape[0] <= max_faces:
        return faces
    idx = np.linspace(0, faces.shape[0] - 1, num=max_faces, dtype=np.int64)
    return faces[idx]


class GeometryConstraintLatentMixin:
    """Encodes constraint meshes into frozen Trellis2 latent space in-process."""

    def __init__(
        self,
        *args,
        constraint_latent_resolution: int = 512,
        constraint_eval_resolution: int = 64,
        trellis2_model_name: str = "microsoft/TRELLIS.2-4B",
        trellis2_device: str = "cuda",
        encode_constraint_in_collate: bool = True,
        trellis2_batch_voxelize_workers: Optional[int] = None,
        max_constraint_faces: Optional[int] = None,
        **kwargs,
    ):
        if not encode_constraint_in_collate:
            # Per-item encoding in __getitem__ is not supported: constraint meshes are voxelized
            # in collate_fn and encoded by the trainer (prepare_batch_for_trainer).
            raise ValueError("encode_constraint_in_collate must be True")
        super().__init__(*args, **kwargs)
        self.constraint_latent_resolution = int(constraint_latent_resolution)
        self.constraint_eval_resolution = int(constraint_eval_resolution)
        self.trellis2_model_name = trellis2_model_name
        self.trellis2_device = trellis2_device
        self.encode_constraint_in_collate = bool(encode_constraint_in_collate)
        self.trellis2_batch_voxelize_workers = (
            None if trellis2_batch_voxelize_workers is None else int(trellis2_batch_voxelize_workers)
        )
        self.max_constraint_faces = None if max_constraint_faces is None else int(max_constraint_faces)
        self._max_faces_warned = False

    def _mesh_to_tensors(self, mesh: o3d.geometry.TriangleMesh) -> Tuple[torch.Tensor, torch.Tensor]:
        verts_np = np.asarray(mesh.vertices, dtype=np.float32)
        tris_np = np.asarray(mesh.triangles, dtype=np.int64)

        max_faces = self.max_constraint_faces
        if max_faces is not None and tris_np.shape[0] > max_faces:
            tris_np = _downsample_faces_deterministic(tris_np, max_faces)
            used = np.unique(tris_np.reshape(-1))
            remap = np.full((verts_np.shape[0],), -1, dtype=np.int64)
            remap[used] = np.arange(used.shape[0], dtype=np.int64)
            verts_np = verts_np[used]
            tris_np = remap[tris_np]
            if not self._max_faces_warned:
                print(
                    f"[GEO TOKENS] Downsampling constraint mesh faces to max_constraint_faces={max_faces}."
                )
                self._max_faces_warned = True

        verts = torch.from_numpy(verts_np)
        tris = torch.from_numpy(tris_np)
        return verts, tris

    @staticmethod
    def _pack_constraint_ovoxel(constraint_ovoxel: Dict, signal_attrs: Optional[torch.Tensor] = None) -> Dict:
        packed = {
            "voxel_indices": constraint_ovoxel["voxel_indices"].cpu(),
            "attributes": {
                k: v.cpu() if hasattr(v, "cpu") else v
                for k, v in constraint_ovoxel["attributes"].items()
            },
            "aabb": constraint_ovoxel.get("aabb", [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]),
        }
        if signal_attrs is not None:
            packed["signal_attrs"] = signal_attrs.cpu()
        return packed

    def _encode_constraint_mesh(self, pack: Dict, verts: torch.Tensor, tris: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict, Dict]:
        shape_feats, shape_coords, constraint_ovoxel = trellis2_local.encode_constraint_mesh_local(
            verts,
            tris,
            resolution=self.constraint_latent_resolution,
            device=self.trellis2_device,
            model_name=self.trellis2_model_name,
        )

        signal_cache = pack.get("_constraint_signal_cache")
        if signal_cache is None:
            signal_cache = build_constraint_signal_cache(
                pack.get("geometry_constraint"),
                resolution=self.constraint_latent_resolution,
            )
            pack["_constraint_signal_cache"] = signal_cache

        signal_attrs, signal_stats = build_constraint_signal_attrs_for_ovoxel(
            voxel_indices=constraint_ovoxel["voxel_indices"],
            geometry_constraint=pack.get("geometry_constraint"),
            resolution=self.constraint_latent_resolution,
            signal_cache=signal_cache,
        )

        signal_feats_list, signal_coords_list, _ = trellis2_local.encode_signal_ovoxel_batch_local(
            [constraint_ovoxel["voxel_indices"]],
            [signal_attrs],
            device=self.trellis2_device,
            model_name=self.trellis2_model_name,
            return_timing=True,
        )
        signal_feats = signal_feats_list[0]
        signal_coords = signal_coords_list[0]

        return (
            shape_feats.cpu(),
            shape_coords.cpu(),
            signal_feats.cpu(),
            signal_coords.cpu(),
            self._pack_constraint_ovoxel(constraint_ovoxel, signal_attrs=signal_attrs),
            {
                "normal_match_ratio": float(signal_stats.normal_match_ratio),
                "hull_voxel_count": float(signal_stats.hull_voxel_count),
                "avoidance_voxel_count": float(signal_stats.avoidance_voxel_count),
                "touchable_voxel_count": float(signal_stats.touchable_voxel_count),
                "active_voxel_count": float(signal_stats.active_voxel_count),
            },
        )

    def _attach_constraint_encoding(self, pack: Dict, verts: torch.Tensor, tris: torch.Tensor) -> None:
        shape_feats, shape_coords, signal_feats, signal_coords, ovx, sig_stats = self._encode_constraint_mesh(pack, verts, tris)
        pack["constraint_shape_latent"] = shape_feats
        pack["constraint_shape_latent_coords"] = shape_coords
        pack["constraint_signal_latent"] = signal_feats
        pack["constraint_signal_latent_coords"] = signal_coords
        pack["constraint_ovoxel"] = ovx
        pack["constraint_signal_stats"] = sig_stats

    def ensure_constraint_encoding(self, pack: Dict) -> Dict:
        if (
            pack.get("constraint_shape_latent") is not None
            and pack.get("constraint_shape_latent_coords") is not None
            and pack.get("constraint_signal_latent") is not None
            and pack.get("constraint_signal_latent_coords") is not None
        ):
            return pack

        mesh_tensors = pack.get("_constraint_mesh_tensors")
        if mesh_tensors is None:
            gc = pack.get("geometry_constraint")
            mesh = None if gc is None else gc.get("mesh")
            if mesh is None or not mesh.has_vertices() or len(mesh.vertices) == 0:
                raise RuntimeError("Constraint mesh is empty")
            verts, tris = self._mesh_to_tensors(mesh)
            mesh_tensors = {"verts": verts, "faces": tris}
            pack["_constraint_mesh_tensors"] = mesh_tensors

        self._attach_constraint_encoding(pack, mesh_tensors["verts"], mesh_tensors["faces"])
        return pack

    def _build_constraint_targets(self, geometry_constraint: Optional[Dict]) -> Dict[str, object]:
        return build_constraint_eval_targets(
            geometry_constraint=geometry_constraint,
            resolution=self.constraint_eval_resolution,
        )

    def _attach_constraint_targets(self, pack: Dict, geometry_constraint: Optional[Dict]) -> None:
        t0 = time.perf_counter()
        targets = self._build_constraint_targets(geometry_constraint)
        pack["constraint_surface"] = targets["hull_surface"]
        pack["constraint_avoidance_surface"] = targets["avoidance_surface"]
        pack["constraint_avoidance_volume"] = targets["avoidance_volume"]
        pack["constraint_touchable_surface"] = targets["touchable_surface"]
        pack["constraint_touchable_forbidden_volume"] = targets["touchable_forbidden_volume"]
        perf = pack.setdefault("_perf", {})
        if isinstance(perf, dict):
            perf["constraint_targets_build_s"] = float(time.perf_counter() - t0)

    def ensure_constraint_targets(self, pack: Dict) -> Dict:
        if (
            pack.get("constraint_surface") is not None
            and pack.get("constraint_avoidance_surface") is not None
            and pack.get("constraint_avoidance_volume") is not None
            and pack.get("constraint_touchable_surface") is not None
            and pack.get("constraint_touchable_forbidden_volume") is not None
        ):
            return pack
        gc = pack.get("geometry_constraint")
        if gc is None:
            return pack
        self._attach_constraint_targets(pack, gc)
        return pack

    def get_instance(self, root, instance):
        pack = super().get_instance(root, instance)
        gc = pack.get("geometry_constraint")
        if gc is None:
            return pack

        mesh = gc.get("mesh")
        if mesh is None or not mesh.has_vertices() or len(mesh.vertices) == 0:
            raise RuntimeError("Constraint mesh is empty")

        verts, tris = self._mesh_to_tensors(mesh)
        pack["_constraint_mesh_tensors"] = {"verts": verts, "faces": tris}
        self._attach_constraint_targets(pack, gc)
        return pack


class GeometryConstraintLatentVisMixin:
    """Visualization helpers for true Trellis2 dual-latent decode."""

    def decode_constraint_shape_latent(
        self,
        latent_feats: torch.Tensor,
        latent_coords: torch.Tensor,
        resolution: int = 512,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return trellis2_local.decode_constraint_latent_local(
            latent_feats,
            latent_coords,
            resolution=resolution,
            device=getattr(self, "trellis2_device", "cuda"),
            model_name=getattr(self, "trellis2_model_name", "microsoft/TRELLIS.2-4B"),
        )

    def decode_constraint_signal_latent(
        self,
        latent_feats: torch.Tensor,
        latent_coords: torch.Tensor,
        shape_latent_feats: Optional[torch.Tensor] = None,
        shape_latent_coords: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return trellis2_local.decode_signal_latent_local(
            latent_feats,
            latent_coords,
            device=getattr(self, "trellis2_device", "cuda"),
            model_name=getattr(self, "trellis2_model_name", "microsoft/TRELLIS.2-4B"),
            shape_latent_feats=shape_latent_feats,
            shape_latent_coords=shape_latent_coords,
        )

    def _decode_shape_latent_to_mesh(self, pack: Dict, decode_resolution: int = 512):
        pack = self.ensure_constraint_encoding(pack)
        feats = pack.get("constraint_shape_latent")
        coords = pack.get("constraint_shape_latent_coords")
        if feats is None or coords is None:
            return None

        vertices, faces = self.decode_constraint_shape_latent(feats, coords, resolution=decode_resolution)
        if vertices.numel() == 0 or faces.numel() == 0:
            return None
        return mesh_o3d_from_vertices_faces(vertices, faces)

    def _decode_signal_latent_to_sparse(self, pack: Dict):
        pack = self.ensure_constraint_encoding(pack)
        feats = pack.get("constraint_signal_latent")
        coords = pack.get("constraint_signal_latent_coords")
        shape_feats = pack.get("constraint_shape_latent")
        shape_coords = pack.get("constraint_shape_latent_coords")
        if feats is None or coords is None:
            return None, None
        dec_coords, dec_attrs = self.decode_constraint_signal_latent(
            feats,
            coords,
            shape_latent_feats=shape_feats,
            shape_latent_coords=shape_coords,
        )
        if dec_coords.numel() == 0 or dec_attrs.numel() == 0:
            return None, None
        return dec_coords, dec_attrs

    @staticmethod
    def _build_sparse_voxel_representation(coords_xyz: torch.Tensor, grid_size: int, colors: torch.Tensor, device: torch.device):
        from ..representations.octree import DfsOctree as Octree

        rep = Octree(
            depth=10,
            aabb=[-0.5, -0.5, -0.5, 1, 1, 1],
            device="cuda",
            primitive="voxel",
            sh_degree=0,
            primitive_config={"solid": True},
        )
        pos = coords_xyz.float().to(device=device) / float(grid_size)
        rep.position = pos
        rep.depth = torch.full(
            (pos.shape[0], 1),
            int(np.log2(grid_size)),
            dtype=torch.uint8,
            device=device,
        )
        return rep, colors.to(device=device, dtype=torch.float32)

    def _render_decoded_signal_snapshot(self, dec_coords: torch.Tensor, colors: torch.Tensor, resolution: int) -> torch.Tensor:
        if dec_coords is None or dec_coords.numel() == 0:
            return torch.zeros(3, resolution * 2, resolution * 2)

        if not torch.cuda.is_available():
            return torch.zeros(3, resolution * 2, resolution * 2)

        coords_xyz = dec_coords[:, -3:].contiguous()
        rep, c = self._build_sparse_voxel_representation(
            coords_xyz=coords_xyz,
            grid_size=getattr(self, "constraint_latent_resolution", 512),
            colors=colors,
            device=torch.device("cuda"),
        )
        from ..utils.render_utils import render_snapshot

        result = render_snapshot(
            rep,
            resolution=resolution,
            bg_color=(0, 0, 0),
            offset=(-16 / 180 * np.pi, 20 / 180 * np.pi),
            r=10,
            fov=8,
            near=1,
            far=100,
            colors_overwrite=c,
            verbose=False,
        )

        image = torch.zeros(3, resolution * 2, resolution * 2)
        frames = result.get("color", [])
        for j, frame in enumerate(frames[:4]):
            rr, cc = j // 2, j % 2
            frame_t = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
            image[:, rr * resolution:(rr + 1) * resolution, cc * resolution:(cc + 1) * resolution] = frame_t
        return image

    def _render_decoded_signal_video(self, dec_coords: torch.Tensor, colors: torch.Tensor, num_frames: int, resolution: int):
        if dec_coords is None or dec_coords.numel() == 0:
            return []
        if not torch.cuda.is_available():
            return []

        coords_xyz = dec_coords[:, -3:].contiguous()
        rep, c = self._build_sparse_voxel_representation(
            coords_xyz=coords_xyz,
            grid_size=getattr(self, "constraint_latent_resolution", 512),
            colors=colors,
            device=torch.device("cuda"),
        )
        from ..utils.render_utils import render_video

        result = render_video(
            rep,
            resolution=resolution,
            bg_color=(0, 0, 0),
            num_frames=num_frames,
            r=10,
            fov=8,
            near=1,
            far=100,
            colors_overwrite=c,
            verbose=False,
        )
        return [np.clip(frame, 0, 255).astype(np.uint8) for frame in result.get("color", [])]

    @staticmethod
    def _copy_mesh(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
        return o3d.geometry.TriangleMesh(mesh)

    def _get_encoded_signal_sparse(self, pack: Dict):
        pack = self.ensure_constraint_encoding(pack)
        ovx = pack.get("constraint_ovoxel")
        if not isinstance(ovx, dict):
            return None, None
        coords = ovx.get("voxel_indices")
        attrs = ovx.get("signal_attrs")
        if coords is None or attrs is None:
            return None, None
        if not isinstance(coords, torch.Tensor):
            coords = torch.as_tensor(coords)
        if not isinstance(attrs, torch.Tensor):
            attrs = torch.as_tensor(attrs)
        if coords.numel() == 0 or attrs.numel() == 0:
            return None, None
        if attrs.dtype != torch.uint8:
            attrs = attrs.round().clamp(0, 255).to(torch.uint8)
        return coords.cpu(), attrs.cpu()

    def _paint_mesh_with_sparse_signal_colors(
        self,
        mesh: o3d.geometry.TriangleMesh,
        coords: Optional[torch.Tensor],
        colors: Optional[torch.Tensor],
        grid_size: int,
        background=(0.02, 0.02, 0.02),
    ) -> o3d.geometry.TriangleMesh:
        painted = self._copy_mesh(mesh)
        verts = np.asarray(painted.vertices, dtype=np.float32)
        if verts.shape[0] == 0 or coords is None or colors is None or coords.numel() == 0:
            return painted

        coords_xyz = coords[:, -3:].to(dtype=torch.int32).cpu().numpy()
        signal_colors = colors.to(dtype=torch.float32).cpu().numpy()
        vertex_grid = unit_pos_to_grid_coords(verts, grid_size=grid_size)

        color_map = {
            (int(c[0]), int(c[1]), int(c[2])): signal_colors[i]
            for i, c in enumerate(coords_xyz)
        }

        offsets = [(0, 0, 0)]
        for radius in (1, 2):
            local = []
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    for dz in range(-radius, radius + 1):
                        dist2 = dx * dx + dy * dy + dz * dz
                        if dist2 == 0 or dist2 > radius * radius:
                            continue
                        local.append((dist2, dx, dy, dz))
            local.sort(key=lambda item: item[0])
            offsets.extend((dx, dy, dz) for _, dx, dy, dz in local)

        bg = np.asarray(background, dtype=np.float32)
        vertex_colors = np.repeat(bg[None, :], verts.shape[0], axis=0)
        for idx, base in enumerate(vertex_grid):
            bx, by, bz = int(base[0]), int(base[1]), int(base[2])
            for dx, dy, dz in offsets:
                key = (bx + dx, by + dy, bz + dz)
                color = color_map.get(key)
                if color is not None:
                    vertex_colors[idx] = color
                    break

        painted.vertex_colors = o3d.utility.Vector3dVector(vertex_colors.astype(np.float64))
        return painted

    @staticmethod
    def _decoded_signal_mask_colors(attrs_u8: torch.Tensor) -> torch.Tensor:
        hull = attrs_u8[:, 3] > 127
        avoid = attrs_u8[:, 4] > 127
        touch = attrs_u8[:, 5] > 127

        colors = torch.zeros((attrs_u8.shape[0], 3), dtype=torch.float32)
        any_mask = hull | avoid | touch
        colors[hull & ~avoid & ~touch] = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
        colors[avoid & ~hull & ~touch] = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
        colors[touch & ~hull & ~avoid] = torch.tensor([1.0, 0.75, 0.0], dtype=torch.float32)
        colors[hull & avoid & ~touch] = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)
        colors[hull & touch & ~avoid] = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float32)
        colors[avoid & touch & ~hull] = torch.tensor([1.0, 0.35, 1.0], dtype=torch.float32)
        colors[hull & avoid & touch] = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
        colors[~any_mask] = torch.tensor([0.1, 0.2, 1.0], dtype=torch.float32)
        return colors

    @staticmethod
    def _decoded_signal_normal_colors(attrs_u8: torch.Tensor) -> torch.Tensor:
        # Decode to signed normal vectors, normalize direction, and re-map to RGB.
        normals = attrs_u8[:, 0:3].float() / 255.0 * 2.0 - 1.0
        denom = torch.linalg.norm(normals, dim=1, keepdim=True).clamp(min=1e-6)
        normals = normals / denom
        colors = torch.clamp(normals * 0.5 + 0.5, 0.0, 1.0)

        # Hide voxels outside explicit constraint masks to avoid speckled background noise.
        active = (attrs_u8[:, 3] > 127) | (attrs_u8[:, 4] > 127) | (attrs_u8[:, 5] > 127)
        if bool(active.any()):
            colors = colors.clone()
            colors[~active] = torch.tensor([0.02, 0.02, 0.02], dtype=torch.float32)
        return colors

    @torch.no_grad()
    def get_constraint_signal_normals_snapshot(self, pack: Dict, resolution: int = 512):
        dec_coords, dec_attrs = self._decode_signal_latent_to_sparse(pack)
        if dec_coords is None:
            return torch.zeros(3, resolution * 2, resolution * 2)
        colors = self._decoded_signal_normal_colors(dec_attrs)
        decode_res = getattr(self, "constraint_latent_resolution", 512)
        mesh = self._decode_shape_latent_to_mesh(pack, decode_resolution=decode_res)
        if mesh is None:
            return torch.zeros(3, resolution * 2, resolution * 2)
        painted = self._paint_mesh_with_sparse_signal_colors(
            mesh,
            dec_coords,
            colors,
            grid_size=getattr(self, "constraint_latent_resolution", 512),
        )
        from ..utils.render_utils import render_mesh_o3d_snapshot

        return render_mesh_o3d_snapshot(painted, resolution=resolution, mesh_channel="color")

    @torch.no_grad()
    def get_constraint_encoded_signal_normals_snapshot(self, pack: Dict, resolution: int = 512):
        enc_coords, enc_attrs = self._get_encoded_signal_sparse(pack)
        if enc_coords is None:
            return torch.zeros(3, resolution * 2, resolution * 2)
        colors = self._decoded_signal_normal_colors(enc_attrs)
        gc = pack.get("geometry_constraint", {})
        mesh = gc.get("mesh") if isinstance(gc, dict) else None
        if mesh is None:
            return torch.zeros(3, resolution * 2, resolution * 2)
        painted = self._paint_mesh_with_sparse_signal_colors(
            mesh,
            enc_coords,
            colors,
            grid_size=getattr(self, "constraint_latent_resolution", 512),
        )
        from ..utils.render_utils import render_mesh_o3d_snapshot

        return render_mesh_o3d_snapshot(painted, resolution=resolution, mesh_channel="color")

    @torch.no_grad()
    def get_constraint_signal_mask_snapshot(self, pack: Dict, resolution: int = 512):
        dec_coords, dec_attrs = self._decode_signal_latent_to_sparse(pack)
        if dec_coords is None:
            return torch.zeros(3, resolution * 2, resolution * 2)
        colors = self._decoded_signal_mask_colors(dec_attrs)
        decode_res = getattr(self, "constraint_latent_resolution", 512)
        mesh = self._decode_shape_latent_to_mesh(pack, decode_resolution=decode_res)
        if mesh is None:
            return torch.zeros(3, resolution * 2, resolution * 2)
        painted = self._paint_mesh_with_sparse_signal_colors(
            mesh,
            dec_coords,
            colors,
            grid_size=getattr(self, "constraint_latent_resolution", 512),
            background=(0.05, 0.05, 0.05),
        )
        from ..utils.render_utils import render_mesh_o3d_snapshot

        return render_mesh_o3d_snapshot(painted, resolution=resolution, mesh_channel="color")

    @torch.no_grad()
    def get_constraint_encoded_signal_mask_snapshot(self, pack: Dict, resolution: int = 512):
        enc_coords, enc_attrs = self._get_encoded_signal_sparse(pack)
        if enc_coords is None:
            return torch.zeros(3, resolution * 2, resolution * 2)
        colors = self._decoded_signal_mask_colors(enc_attrs)
        gc = pack.get("geometry_constraint", {})
        mesh = gc.get("mesh") if isinstance(gc, dict) else None
        if mesh is None:
            return torch.zeros(3, resolution * 2, resolution * 2)
        painted = self._paint_mesh_with_sparse_signal_colors(
            mesh,
            enc_coords,
            colors,
            grid_size=getattr(self, "constraint_latent_resolution", 512),
            background=(0.05, 0.05, 0.05),
        )
        from ..utils.render_utils import render_mesh_o3d_snapshot

        return render_mesh_o3d_snapshot(painted, resolution=resolution, mesh_channel="color")

    @torch.no_grad()
    def get_constraint_signal_normals_video(self, pack: Dict, num_frames: int = 120, resolution: int = 512):
        dec_coords, dec_attrs = self._decode_signal_latent_to_sparse(pack)
        if dec_coords is None:
            return []
        colors = self._decoded_signal_normal_colors(dec_attrs)
        return self._render_decoded_signal_video(dec_coords, colors, num_frames=num_frames, resolution=resolution)

    @torch.no_grad()
    def get_constraint_signal_mask_video(self, pack: Dict, num_frames: int = 120, resolution: int = 512):
        dec_coords, dec_attrs = self._decode_signal_latent_to_sparse(pack)
        if dec_coords is None:
            return []
        colors = self._decoded_signal_mask_colors(dec_attrs)
        return self._render_decoded_signal_video(dec_coords, colors, num_frames=num_frames, resolution=resolution)

    @torch.no_grad()
    def get_constraint_shape_latent_snapshot(self, pack: Dict, resolution: int = 512):
        decode_res = getattr(self, "constraint_latent_resolution", 512)
        mesh = self._decode_shape_latent_to_mesh(pack, decode_resolution=decode_res)
        if mesh is None:
            return torch.zeros(3, resolution * 2, resolution * 2)
        from ..utils.render_utils import render_mesh_o3d_snapshot

        return render_mesh_o3d_snapshot(mesh, resolution=resolution)

    @staticmethod
    def _tile_quad_snapshots(top_left: torch.Tensor, top_right: torch.Tensor, bottom_left: torch.Tensor, bottom_right: torch.Tensor) -> torch.Tensor:
        top = torch.cat([top_left, top_right], dim=2)
        bottom = torch.cat([bottom_left, bottom_right], dim=2)
        return torch.cat([top, bottom], dim=1)

    @torch.no_grad()
    def get_constraint_decode_summary_snapshot(self, pack: Dict, resolution: int = 512):
        return self.get_constraint_signal_normals_snapshot(pack, resolution=resolution)

    @torch.no_grad()
    def get_constraint_shape_latent_video(self, pack: Dict, num_frames: int = 120, resolution: int = 512):
        decode_res = getattr(self, "constraint_latent_resolution", 512)
        mesh = self._decode_shape_latent_to_mesh(pack, decode_resolution=decode_res)
        if mesh is None:
            return []
        from ..utils.render_utils import render_mesh_o3d_to_video_frames

        return render_mesh_o3d_to_video_frames(mesh, num_frames=num_frames, resolution=resolution)
