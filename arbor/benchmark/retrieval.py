"""Prompt-retrieval term (PR).

Each object is rendered from 4 fixed views with normal shading (vertex normals mapped to RGB),
composited on white and converted to grey. CLIP ViT-L/14 embeds the 4 views (averaged, L2-normalised)
and all prompts of the split. rank_auc = share of the other prompts that score strictly below the
object's own prompt; PR = max(0, 2 * rank_auc - 1), so chance level is 0 and a perfect rank is 1.

Renderer: the paper rendered with nvdiffrast (CUDA). ``render_views`` uses nvdiffrast when CUDA and
nvdiffrast are available (bit-for-bit the paper setup) and otherwise a CPU ray caster (open3d) with
the same cameras, 4x supersampling and the same downsampling; see docs/benchmark.md for how close the
CPU renders and PR values are.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np

CLIP_MODEL = "openai/clip-vit-large-patch14"
RESOLUTION = 512
SSAA = 4
RADIUS = 10.0
FOV_DEG = 8.0
VIEWS = (  # yaw, pitch in degrees; z-up; camera on a sphere looking at the origin
    (35.0, 20.0),
    (145.0, 20.0),
    (-35.0, -20.0),
    (-145.0, -20.0),
)


# ------------------------------------------------------------------------------------------------
# Rendering
# ------------------------------------------------------------------------------------------------


def _camera(yaw_deg: float, pitch_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV-style world->camera rotation R (rows x, y, z) and eye position."""
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    eye = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)]) * RADIUS
    up = np.array([0.0, 0.0, 1.0])
    z = -eye
    x = np.cross(-up, z)
    y = np.cross(z, x)
    R = np.stack([x / np.linalg.norm(x), y / np.linalg.norm(y), z / np.linalg.norm(z)])
    return R, eye


def normal_colored_mesh(mesh):
    """Copy of a cleaned mesh with vertex colours = (vertex normal + 1) / 2."""
    import open3d as o3d

    m = o3d.geometry.TriangleMesh()
    m.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices))
    m.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.triangles))
    if len(m.triangles) == 0:
        return m
    m.compute_vertex_normals()
    n = np.asarray(m.vertex_normals, dtype=np.float32)
    m.vertex_colors = o3d.utility.Vector3dVector(np.clip((n + 1.0) * 0.5, 0.0, 1.0).astype(np.float64))
    return m


def _downsample(img: np.ndarray, size: int) -> np.ndarray:
    """[H,W,C] float -> [size,size,C], bilinear with antialiasing (as the paper renderer)."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(img, np.float32)).permute(2, 0, 1)[None]
    t = F.interpolate(t, (size, size), mode="bilinear", align_corners=False, antialias=True)
    return t[0].permute(1, 2, 0).numpy()


def _to_rgba_u8(color: np.ndarray, mask: np.ndarray) -> np.ndarray:
    c = np.clip(color * 255.0, 0, 255).astype(np.uint8)
    a = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
    return np.concatenate([c, a[..., :1]], axis=2)


def _render_cpu(mesh) -> list[np.ndarray]:
    import open3d as o3d

    hi = RESOLUTION * SSAA
    from .metrics import raycasting_scene

    scene = raycasting_scene(mesh)
    cols = np.asarray(mesh.vertex_colors, np.float32)
    tris = np.asarray(mesh.triangles, np.int64)
    f = 0.5 / math.tan(math.radians(FOV_DEG) / 2)   # normalised focal length
    s = (np.arange(hi, dtype=np.float64) + 0.5) / hi * 2.0 - 1.0   # NDC of pixel centres
    xs, ys = np.meshgrid(s / (2 * f), s / (2 * f), indexing="xy")  # row index -> camera y (down)
    d_cam = np.stack([xs, ys, np.ones_like(xs)], -1).reshape(-1, 3)
    frames = []
    for yaw, pitch in VIEWS:
        R, eye = _camera(yaw, pitch)
        d = d_cam @ R              # camera -> world (R is orthonormal)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        rays = np.concatenate([np.broadcast_to(eye, d.shape), d], 1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))
        pid = hit["primitive_ids"].numpy().astype(np.int64)
        uv = hit["primitive_uvs"].numpy()
        ok = pid != o3d.t.geometry.RaycastingScene.INVALID_ID
        color = np.zeros((hi * hi, 3), np.float32)
        t = tris[pid[ok]]
        u, v = uv[ok, 0:1], uv[ok, 1:2]
        color[ok] = (1 - u - v) * cols[t[:, 0]] + u * cols[t[:, 1]] + v * cols[t[:, 2]]
        img = np.concatenate([color, ok[:, None].astype(np.float32)], 1).reshape(hi, hi, 4)
        small = _downsample(img, RESOLUTION)
        frames.append(_to_rgba_u8(small[..., :3], small[..., 3:]))
    return frames


def _render_cuda(mesh) -> list[np.ndarray]:
    import nvdiffrast.torch as dr
    import torch

    dev = "cuda"
    hi = RESOLUTION * SSAA
    V = torch.tensor(np.asarray(mesh.vertices, np.float32), device=dev)
    Fc = torch.tensor(np.asarray(mesh.triangles, np.int64), device=dev).int()
    C = torch.tensor(np.asarray(mesh.vertex_colors, np.float32), device=dev)
    f = 0.5 / math.tan(math.radians(FOV_DEG) / 2)
    near, far = 1.0, 100.0
    P = torch.zeros((4, 4), device=dev)
    P[0, 0] = 2 * f; P[1, 1] = 2 * f; P[0, 2] = 0.0; P[1, 2] = 0.0
    P[2, 2] = far / (far - near); P[2, 3] = near * far / (near - far); P[3, 2] = 1.0
    ctx = dr.RasterizeCudaContext(device=dev)
    frames = []
    for yaw, pitch in VIEWS:
        R, eye = _camera(yaw, pitch)
        E = torch.eye(4, device=dev)
        E[:3, :3] = torch.tensor(R, dtype=torch.float32, device=dev)
        E[:3, 3] = -E[:3, :3] @ torch.tensor(eye, dtype=torch.float32, device=dev)
        vh = torch.cat([V, torch.ones_like(V[:, :1])], 1)[None]
        clip = vh @ (P @ E).T
        rast, _ = dr.rasterize(ctx, clip, Fc, (hi, hi))
        mask = dr.antialias((rast[..., -1:] > 0).float(), rast, clip, Fc)
        col = dr.antialias(dr.interpolate(C[None].contiguous(), rast, Fc)[0], rast, clip, Fc)
        img = torch.cat([col, mask], -1)[0].cpu().numpy()
        small = _downsample(img, RESOLUTION)
        frames.append(_to_rgba_u8(small[..., :3], small[..., 3:]))
    return frames


def render_views(mesh_clean, backend: str = "auto") -> list[np.ndarray]:
    """Four RGBA uint8 [512,512,4] normal-shaded views of a cleaned mesh (see metrics.load_clean_mesh)."""
    if len(mesh_clean.triangles) == 0:
        return [np.zeros((RESOLUTION, RESOLUTION, 4), np.uint8) for _ in VIEWS]
    m = normal_colored_mesh(mesh_clean)
    if backend == "auto":
        backend = "cpu"
        try:
            import torch
            import nvdiffrast.torch  # noqa: F401

            if torch.cuda.is_available():
                backend = "cuda"
        except Exception:
            pass
    return _render_cuda(m) if backend == "cuda" else _render_cpu(m)


def grey_on_white(rgba: np.ndarray):
    """RGBA -> PIL RGB image: composite on white, convert to luminance, back to 3 channels."""
    from PIL import Image

    im = Image.fromarray(rgba, mode="RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, im).convert("RGB").convert("L").convert("RGB")


# ------------------------------------------------------------------------------------------------
# CLIP retrieval
# ------------------------------------------------------------------------------------------------


class ClipRetrieval:
    def __init__(self, model: str = CLIP_MODEL, device: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(model)

    def image_embedding(self, images: Sequence) -> np.ndarray:
        """Mean of the L2-normalised view embeddings, normalised again."""
        with self.torch.no_grad():
            x = self.proc(images=list(images), return_tensors="pt").to(self.device)
            e = self.model.visual_projection(self.model.vision_model(pixel_values=x["pixel_values"]).pooler_output)
            e = e / e.norm(dim=-1, keepdim=True)
            m = e.mean(0)
            return (m / m.norm()).cpu().numpy()

    def text_embeddings(self, prompts: Sequence[str]) -> np.ndarray:
        with self.torch.no_grad():
            x = self.proc(text=list(prompts), return_tensors="pt", padding=True, truncation=True).to(self.device)
            e = self.model.text_projection(
                self.model.text_model(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).pooler_output)
            return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()


def rank_scores(image_emb: np.ndarray, text_emb: np.ndarray, own: Sequence[int]) -> list[dict]:
    """Per object: cosine to own prompt, rank_auc against all other prompts, PR."""
    S = image_emb @ text_emb.T
    out = []
    for i, j in enumerate(own):
        s = S[i]
        others = np.delete(s, j)
        auc = float((others < s[j]).mean())
        out.append(dict(cos=float(s[j]), rank_auc=auc, pr=max(0.0, 2.0 * auc - 1.0)))
    return out


def prompt_retrieval(view_sets: Sequence[Sequence], prompts: Sequence[str], all_prompts: Sequence[str],
                     clip: ClipRetrieval | None = None) -> list[dict]:
    """view_sets[i]: the 4 PIL views of object i; prompts[i]: its prompt; all_prompts: every prompt of the split."""
    clip = clip or ClipRetrieval()
    vocab = sorted(set(all_prompts))
    idx = {p: k for k, p in enumerate(vocab)}
    T = clip.text_embeddings(vocab)
    E = np.stack([clip.image_embedding(v) for v in view_sets])
    return rank_scores(E, T, [idx[p] for p in prompts])
