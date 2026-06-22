
"""CUDA rasterized mesh snapshots used by Arbor inspection panels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import sys
from typing import Mapping, Sequence

import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
import utils3d

import nvdiffrast.torch as dr

DEFAULT_SNAPSHOT_VIEWS: tuple[dict[str, float], ...] = (
    {"yaw_deg": -16.0, "pitch_deg": 20.0},
    {"yaw_deg": 74.0, "pitch_deg": 20.0},
    {"yaw_deg": 164.0, "pitch_deg": 20.0},
    {"yaw_deg": 254.0, "pitch_deg": 20.0},
)


@dataclass
class MeshExtractResult:
    vertices: torch.Tensor
    faces: torch.Tensor
    vertex_attrs: torch.Tensor | None = None

    def __post_init__(self) -> None:
        self.faces = self.faces.long()
        self.face_normal = self.compute_face_normals(self.vertices, self.faces)

    @staticmethod
    def compute_face_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
        if vertices.numel() == 0 or faces.numel() == 0:
            return torch.zeros((0, 3, 3), dtype=torch.float32, device=vertices.device)
        i0 = faces[..., 0].long()
        i1 = faces[..., 1].long()
        i2 = faces[..., 2].long()
        v0 = vertices[i0, :]
        v1 = vertices[i1, :]
        v2 = vertices[i2, :]
        normals = torch.cross(v1 - v0, v2 - v0, dim=-1)
        normals = torch.nn.functional.normalize(normals, dim=1)
        return normals[:, None, :].repeat(1, 3, 1)


def mesh_o3d_to_representation(
    mesh: o3d.geometry.TriangleMesh,
    *,
    device: str = "cuda",
    use_vertex_colors: bool = True,
    default_color: tuple[float, float, float] = (0.7, 0.7, 0.7),
) -> MeshExtractResult:
    vertices_np = np.asarray(mesh.vertices, dtype=np.float32)
    faces_np = np.asarray(mesh.triangles, dtype=np.int64)
    vertices = torch.tensor(vertices_np, dtype=torch.float32, device=device)
    faces = torch.tensor(faces_np, dtype=torch.long, device=device)
    vertex_attrs = None
    if use_vertex_colors:
        if mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(mesh.vertices):
            colors_np = np.asarray(mesh.vertex_colors, dtype=np.float32)
        else:
            colors_np = np.full((vertices_np.shape[0], 3), np.asarray(default_color, dtype=np.float32), dtype=np.float32)
        vertex_attrs = torch.tensor(colors_np, dtype=torch.float32, device=device)
    return MeshExtractResult(vertices=vertices, faces=faces, vertex_attrs=vertex_attrs)


def intrinsics_to_projection(intrinsics: torch.Tensor, near: float, far: float) -> torch.Tensor:
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    projection = torch.zeros((4, 4), dtype=intrinsics.dtype, device=intrinsics.device)
    projection[0, 0] = 2 * fx
    projection[1, 1] = 2 * fy
    projection[0, 2] = 2 * cx - 1
    projection[1, 2] = -2 * cy + 1
    projection[2, 2] = far / (far - near)
    projection[2, 3] = near * far / (near - far)
    projection[3, 2] = 1.0
    return projection


class MeshRenderer:
    def __init__(self, *, device: str = "cuda", resolution: int = 512, near: float = 1.0, far: float = 100.0, ssaa: int = 4):
        candidates = [str(Path(sys.executable).parent), str(Path(sys.executable).resolve().parent)]
        try:
            import ninja

            candidates.append(str(getattr(ninja, "BIN_DIR", "")))
        except Exception:
            pass
        path_entries = [entry for entry in os.environ.get("PATH", "").split(os.pathsep) if entry]
        for candidate in reversed([entry for entry in candidates if entry]):
            if candidate not in path_entries:
                path_entries.insert(0, candidate)
        os.environ["PATH"] = os.pathsep.join(path_entries)
        self.device = device
        self.resolution = int(resolution)
        self.near = float(near)
        self.far = float(far)
        self.ssaa = int(ssaa)
        self.glctx = dr.RasterizeCudaContext(device=device)

    def render(
        self,
        mesh: MeshExtractResult,
        extrinsics: torch.Tensor,
        intrinsics: torch.Tensor,
        return_types: list[str],
    ) -> dict[str, torch.Tensor]:
        resolution = self.resolution
        ssaa = self.ssaa
        if mesh.vertices.shape[0] == 0 or mesh.faces.shape[0] == 0:
            default = torch.zeros((1, resolution, resolution, 3), dtype=torch.float32, device=self.device)
            return {name: default if name in {"normal", "color"} else default[..., :1] for name in return_types}

        perspective = intrinsics_to_projection(intrinsics, self.near, self.far)
        rt = extrinsics.unsqueeze(0)
        full_projection = (perspective @ extrinsics).unsqueeze(0)
        vertices = mesh.vertices.unsqueeze(0)
        vertices_homo = torch.cat([vertices, torch.ones_like(vertices[..., :1])], dim=-1)
        vertices_camera = torch.bmm(vertices_homo, rt.transpose(-1, -2))
        vertices_clip = torch.bmm(vertices_homo, full_projection.transpose(-1, -2))
        faces_int = mesh.faces.int()
        rast, _ = dr.rasterize(self.glctx, vertices_clip, faces_int, (resolution * ssaa, resolution * ssaa))

        out: dict[str, torch.Tensor] = {}
        for name in return_types:
            if name == "mask":
                image = dr.antialias((rast[..., -1:] > 0).float(), rast, vertices_clip, faces_int)
            elif name == "normal":
                image = dr.interpolate(
                    mesh.face_normal.reshape(1, -1, 3),
                    rast,
                    torch.arange(mesh.faces.shape[0] * 3, device=self.device, dtype=torch.int).reshape(-1, 3),
                )[0]
                image = dr.antialias(image, rast, vertices_clip, faces_int)
                image = (image + 1.0) * 0.5
            elif name == "color":
                attrs = mesh.vertex_attrs
                if attrs is None:
                    attrs = torch.full((mesh.vertices.shape[0], 3), 0.7, dtype=torch.float32, device=self.device)
                image = dr.interpolate(attrs.contiguous(), rast, faces_int)[0]
                image = dr.antialias(image, rast, vertices_clip, faces_int)
            else:
                raise ValueError(f"Unsupported render output: {name}")

            if ssaa > 1:
                image = F.interpolate(
                    image.permute(0, 3, 1, 2),
                    (resolution, resolution),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                ).squeeze()
            else:
                image = image.permute(0, 3, 1, 2).squeeze()
            out[name] = image
        return out


def yaw_pitch_to_camera(
    *,
    yaw_deg: float,
    pitch_deg: float,
    radius: float,
    fov_deg: float,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    yaw = torch.deg2rad(torch.tensor(float(yaw_deg), device=device))
    pitch = torch.deg2rad(torch.tensor(float(pitch_deg), device=device))
    fov = torch.deg2rad(torch.tensor(float(fov_deg), device=device))
    origin = torch.tensor(
        [
            torch.sin(yaw) * torch.cos(pitch),
            torch.cos(yaw) * torch.cos(pitch),
            torch.sin(pitch),
        ],
        device=device,
    ) * float(radius)
    extrinsics = utils3d.torch.extrinsics_look_at(
        origin,
        torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=device),
        torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=device),
    )
    intrinsics = utils3d.torch.intrinsics_from_fov_xy(fov, fov)
    return extrinsics, intrinsics


def _tensor_to_uint8_hwc(image: torch.Tensor) -> np.ndarray:
    array = image.detach().cpu().numpy()
    if array.ndim == 2:
        array = array[..., None]
    elif array.ndim == 3 and array.shape[0] in {1, 3, 4}:
        array = np.transpose(array, (1, 2, 0))
    elif array.ndim != 3:
        raise ValueError(f"Unsupported renderer output shape: {array.shape}")
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)


def render_mesh_rgba(
    mesh: o3d.geometry.TriangleMesh,
    *,
    resolution: int,
    mode: str = "color",
    device: str | None = None,
    yaw_deg: float = -16.0,
    pitch_deg: float = 20.0,
    radius: float = 10.0,
    fov_deg: float = 8.0,
    ssaa: int = 4,
) -> np.ndarray:
    views = ({"yaw_deg": yaw_deg, "pitch_deg": pitch_deg, "radius": radius, "fov_deg": fov_deg},)
    return render_mesh_rgba_views(mesh, resolution=resolution, mode=mode, device=device, views=views, ssaa=ssaa)[0]


def render_mesh_rgba_views(
    mesh: o3d.geometry.TriangleMesh,
    *,
    resolution: int,
    mode: str = "color",
    device: str | None = None,
    views: Sequence[Mapping[str, float]] = DEFAULT_SNAPSHOT_VIEWS,
    radius: float = 10.0,
    fov_deg: float = 8.0,
    ssaa: int = 4,
) -> list[np.ndarray]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device != "cuda":
        raise RuntimeError("CUDA is required for Arbor raster rendering.")
    views = tuple(views) or DEFAULT_SNAPSHOT_VIEWS
    if not mesh.has_vertices() or not mesh.has_triangles() or len(mesh.triangles) == 0:
        return [np.zeros((resolution, resolution, 4), dtype=np.uint8) for _ in views]

    representation = mesh_o3d_to_representation(mesh, device=device, use_vertex_colors=(mode == "color"))
    renderer = MeshRenderer(device=device, resolution=int(resolution), ssaa=int(ssaa))
    render_type = "normal" if mode == "normal" else "color"
    frames: list[np.ndarray] = []
    for view in views:
        extrinsics, intrinsics = yaw_pitch_to_camera(
            yaw_deg=float(view.get("yaw_deg", 0.0)),
            pitch_deg=float(view.get("pitch_deg", 20.0)),
            radius=float(view.get("radius", radius)),
            fov_deg=float(view.get("fov_deg", fov_deg)),
            device=device,
        )
        result = renderer.render(representation, extrinsics, intrinsics, return_types=["mask", render_type])
        color = _tensor_to_uint8_hwc(result[render_type])
        mask = _tensor_to_uint8_hwc(result["mask"])
        if color.shape[2] == 1:
            color = np.repeat(color, 3, axis=2)
        if mask.shape[2] != 1:
            mask = mask[..., :1]
        frames.append(np.concatenate([color, mask], axis=2))
    return frames
