import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from threading import Lock
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .o_voxel_runtime import ensure_repo_o_voxel_on_path


class EmptyVoxelizationError(RuntimeError):
    """Raised when a constraint mesh voxelizes to zero occupied cells."""

    def __init__(self, batch_index: int):
        self.batch_index = int(batch_index)
        super().__init__(f"Empty voxelization from constraint mesh at batch index {self.batch_index}")


_VOXELIZE_EXECUTORS: Dict[int, ThreadPoolExecutor] = {}
_VOXELIZE_EXECUTORS_LOCK = Lock()


# Optional local third_party path for dev mode before installation.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ensure_repo_o_voxel_on_path()
for _p in [
    os.path.join(_REPO_ROOT, "third_party", "flex_gemm"),
]:
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


def _select_sparse_backend() -> str:
    """Pick a sparse conv backend for frozen Trellis2 components.

    Preference order:
    1) explicit `SPARSE_CONV_BACKEND`
    2) `spconv` (more stable for our use)
    3) `flex_gemm` (fallback)
    """
    env_backend = os.environ.get("SPARSE_CONV_BACKEND")
    if env_backend:
        return env_backend

    try:
        import spconv.pytorch  # noqa: F401

        os.environ["SPARSE_CONV_BACKEND"] = "spconv"
        return "spconv"
    except Exception:
        pass

    try:
        import flex_gemm  # noqa: F401

        os.environ["SPARSE_CONV_BACKEND"] = "flex_gemm"
        return "flex_gemm"
    except Exception as exc:
        raise RuntimeError(
            "Neither spconv nor flex_gemm is importable. Run setup.sh to build/install sparse backends."
        ) from exc


def _find_cached_ckpt(model_name: str, ckpt_prefix: str) -> Optional[str]:
    """Return local checkpoint prefix if present in common HF cache locations."""
    if "/" not in model_name:
        return None

    org, repo = model_name.split("/", 1)
    rel = os.path.join(f"models--{org}--{repo}", "snapshots")
    candidates = []

    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        candidates.append(os.path.join(hf_home, "hub", rel))

    candidates.extend(
        [
            os.path.expanduser(os.path.join("~", ".cache", "huggingface", "hub", rel)),
            os.path.expanduser(os.path.join("~", ".cache", "hub", rel)),
        ]
    )
    extra_cache = os.environ.get("TRELLIS2_HF_CACHE")
    if extra_cache:
        candidates.append(os.path.join(extra_cache, rel))

    for snapshot_root in candidates:
        if not os.path.isdir(snapshot_root):
            continue
        for snap in sorted(os.listdir(snapshot_root), reverse=True):
            prefix = os.path.join(snapshot_root, snap, "ckpts", ckpt_prefix)
            if os.path.exists(prefix + ".json") and os.path.exists(prefix + ".safetensors"):
                return prefix
    return None


def _load_model_from_ckpt_prefix(
    model_name: str,
    ckpt_prefix: str,
    override_env: Optional[str],
    device: str,
):
    _select_sparse_backend()
    from ..trellis2 import models as trellis2_models

    override = os.environ.get(override_env) if override_env else None
    if override:
        model_path = override
    else:
        cached = _find_cached_ckpt(model_name, ckpt_prefix)
        model_path = cached if cached else f"{model_name}/ckpts/{ckpt_prefix}"

    model = trellis2_models.from_pretrained(model_path)
    return model.to(device).eval()


@lru_cache(maxsize=1)
def _shape_encoder(model_name: str, device: str):
    return _load_model_from_ckpt_prefix(
        model_name=model_name,
        ckpt_prefix="shape_enc_next_dc_f16c32_fp16",
        override_env="TRELLIS2_SHAPE_ENCODER_PATH",
        device=device,
    )


@lru_cache(maxsize=1)
def _shape_decoder(model_name: str, device: str):
    return _load_model_from_ckpt_prefix(
        model_name=model_name,
        ckpt_prefix="shape_dec_next_dc_f16c32_fp16",
        override_env="TRELLIS2_SHAPE_DECODER_PATH",
        device=device,
    )


@lru_cache(maxsize=1)
def _tex_encoder(model_name: str, device: str):
    return _load_model_from_ckpt_prefix(
        model_name=model_name,
        ckpt_prefix="tex_enc_next_dc_f16c32_fp16",
        override_env="TRELLIS2_TEX_ENCODER_PATH",
        device=device,
    )


@lru_cache(maxsize=1)
def _tex_decoder(model_name: str, device: str):
    return _load_model_from_ckpt_prefix(
        model_name=model_name,
        ckpt_prefix="tex_dec_next_dc_f16c32_fp16",
        override_env="TRELLIS2_TEX_DECODER_PATH",
        device=device,
    )


def _mesh_to_ovoxel(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    resolution: int,
    device: str,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    ensure_repo_o_voxel_on_path()
    import o_voxel

    vertices, faces = _normalize_mesh_cpu_inputs(vertices, faces)

    aabb = [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]
    voxel_indices, dual_vertices, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
        vertices,
        faces,
        grid_size=resolution,
        aabb=aabb,
        face_weight=1.0,
        boundary_weight=0.2,
        regularization_weight=1e-2,
        timing=False,
    )

    voxel_indices = voxel_indices.to(device)
    dual_vertices = dual_vertices.to(device)
    intersected = intersected.to(device)

    # Stable ordering for deterministic tokenization.
    vid = o_voxel.serialize.encode_seq(voxel_indices)
    mapping = torch.argsort(vid)
    voxel_indices = voxel_indices[mapping]
    dual_vertices = dual_vertices[mapping]
    intersected = intersected[mapping]

    dv_packed = (dual_vertices * resolution - voxel_indices).clamp(0, 1) * 255
    dv_packed = dv_packed.to(torch.uint8)
    int_packed = (
        intersected[:, 0:1] + 2 * intersected[:, 1:2] + 4 * intersected[:, 2:3]
    ).to(torch.uint8)
    return voxel_indices, {"dual_vertices": dv_packed, "intersected": int_packed}


def voxelize_mesh_surface_local(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    resolution: int = 64,
    device: str = "cpu",
) -> torch.Tensor:
    """Voxelize mesh surface into a dense boolean grid [R, R, R]."""
    if device is None:
        device = "cpu"

    voxel_indices, _ = _mesh_to_ovoxel(vertices, faces, resolution, device)
    occ = torch.zeros((resolution, resolution, resolution), dtype=torch.bool, device=device)
    if voxel_indices.numel() > 0:
        occ[voxel_indices[:, 0], voxel_indices[:, 1], voxel_indices[:, 2]] = True
    return occ


def _latent_sparse_tensor(latent_feats: torch.Tensor, latent_coords: torch.Tensor, device: str):
    from ..trellis2.modules import sparse as sp

    feats = latent_feats.to(device).float()
    coords = latent_coords.to(device).int()
    if coords.shape[-1] == 3:
        coords = torch.cat(
            [torch.zeros(coords.shape[0], 1, dtype=torch.int32, device=device), coords],
            dim=-1,
        )
    return sp.SparseTensor(feats, coords)


def _split_latent_by_batch(
    latent_feats: torch.Tensor,
    latent_coords: torch.Tensor,
    batch_size: int,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    feats_list: List[torch.Tensor] = []
    coords_list: List[torch.Tensor] = []

    for i in range(batch_size):
        mask = latent_coords[:, 0] == i
        feats_i = latent_feats[mask]
        coords_i = latent_coords[mask].clone()
        if coords_i.numel() > 0:
            coords_i[:, 0] = 0
        feats_list.append(feats_i)
        coords_list.append(coords_i)

    return feats_list, coords_list


def _resolve_voxelize_workers(voxelize_workers: Optional[int], batch_size: int) -> int:
    if voxelize_workers is None:
        env_v = os.environ.get("ARBOR_GEO_OVOXEL_THREADS")
        voxelize_workers = int(env_v) if env_v is not None else 0
    return max(0, min(int(voxelize_workers), max(1, batch_size)))


def _normalize_mesh_cpu_inputs(
    vertices: torch.Tensor,
    faces: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if vertices.device.type != "cpu":
        vertices = vertices.cpu()
    if faces.device.type != "cpu":
        faces = faces.cpu()

    if vertices.dtype != torch.float32:
        vertices = vertices.float()
    if faces.dtype != torch.int64:
        faces = faces.long()

    if not vertices.is_contiguous():
        vertices = vertices.contiguous()
    if not faces.is_contiguous():
        faces = faces.contiguous()
    return vertices, faces


def _get_voxelize_executor(workers: int) -> ThreadPoolExecutor:
    if workers <= 1:
        raise ValueError("workers must be > 1")
    with _VOXELIZE_EXECUTORS_LOCK:
        executor = _VOXELIZE_EXECUTORS.get(workers)
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"geo-ovx-{workers}")
            _VOXELIZE_EXECUTORS[workers] = executor
        return executor


def _mesh_to_ovoxel_cpu_timed(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    resolution: int,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], float]:
    t0 = time.perf_counter()
    voxel_indices, attributes = _mesh_to_ovoxel(vertices, faces, resolution, device="cpu")
    dt = time.perf_counter() - t0
    return voxel_indices, attributes, dt


def _mesh_to_ovoxel_batch_cpu(
    vertices_list: Sequence[torch.Tensor],
    faces_list: Sequence[torch.Tensor],
    resolution: int,
    workers: int,
) -> Tuple[List[torch.Tensor], List[Dict[str, torch.Tensor]], List[float]]:
    batch_size = len(vertices_list)
    voxel_indices_list: List[torch.Tensor] = [None] * batch_size  # type: ignore[assignment]
    attributes_list: List[Dict[str, torch.Tensor]] = [None] * batch_size  # type: ignore[assignment]
    mesh_times: List[float] = [0.0] * batch_size

    if workers > 1 and batch_size > 1:
        executor = _get_voxelize_executor(workers)
        futures = {
            executor.submit(_mesh_to_ovoxel_cpu_timed, v, f, resolution): i
            for i, (v, f) in enumerate(zip(vertices_list, faces_list))
        }
        for future in as_completed(futures):
            idx = futures[future]
            voxel_indices, attributes, dt = future.result()
            voxel_indices_list[idx] = voxel_indices
            attributes_list[idx] = attributes
            mesh_times[idx] = dt
    else:
        for i, (verts, faces) in enumerate(zip(vertices_list, faces_list)):
            voxel_indices, attributes, dt = _mesh_to_ovoxel_cpu_timed(verts, faces, resolution)
            voxel_indices_list[i] = voxel_indices
            attributes_list[i] = attributes
            mesh_times[i] = dt

    return voxel_indices_list, attributes_list, mesh_times


def _encode_batched_shape_ovoxels(
    voxel_indices_list: Sequence[torch.Tensor],
    attributes_list: Sequence[Dict[str, torch.Tensor]],
    encoder,
    device: str,
):
    from ..trellis2.modules import sparse as sp

    all_coords = []
    all_vertices = []
    all_intersections = []

    for batch_idx, (voxel_indices, attributes) in enumerate(zip(voxel_indices_list, attributes_list)):
        n = voxel_indices.shape[0]
        if n == 0:
            continue

        batch_col = torch.full((n, 1), batch_idx, dtype=torch.int32, device=device)
        coords = torch.cat([batch_col, voxel_indices.to(device=device, dtype=torch.int32)], dim=-1)
        all_coords.append(coords)

        dv = attributes["dual_vertices"].to(device=device, dtype=torch.float32) / 255.0
        all_vertices.append(dv)

        int_packed = attributes["intersected"].to(device=device, dtype=torch.uint8)
        int_unpacked = torch.cat(
            [
                (int_packed % 2).float(),
                (int_packed // 2 % 2).float(),
                (int_packed // 4 % 2).float(),
            ],
            dim=-1,
        )
        all_intersections.append(int_unpacked)

    if len(all_coords) == 0:
        raise RuntimeError("Empty voxelization batch")

    coords = torch.cat(all_coords, dim=0)
    vertices = torch.cat(all_vertices, dim=0)
    intersections = torch.cat(all_intersections, dim=0)

    vertices_sp = sp.SparseTensor(vertices, coords)
    intersected_sp = sp.SparseTensor(intersections, coords)

    with torch.no_grad():
        latent = encoder(vertices_sp, intersected_sp, sample_posterior=False)
    return latent


def _encode_batched_signal_ovoxels(
    voxel_indices_list: Sequence[torch.Tensor],
    signal_attrs_list: Sequence[torch.Tensor],
    encoder,
    device: str,
):
    from ..trellis2.modules import sparse as sp

    all_coords = []
    all_feats = []

    for batch_idx, (voxel_indices, attrs_u8) in enumerate(zip(voxel_indices_list, signal_attrs_list)):
        n = voxel_indices.shape[0]
        if n == 0:
            continue
        if attrs_u8.shape[0] != n:
            raise ValueError(
                f"Signal attrs row count mismatch: voxels={n}, attrs={attrs_u8.shape[0]} at batch idx={batch_idx}"
            )

        batch_col = torch.full((n, 1), batch_idx, dtype=torch.int32, device=device)
        coords = torch.cat([batch_col, voxel_indices.to(device=device, dtype=torch.int32)], dim=-1)
        all_coords.append(coords)

        feats = attrs_u8.to(device=device, dtype=torch.float32) / 255.0 * 2.0 - 1.0
        all_feats.append(feats)

    if len(all_coords) == 0:
        raise RuntimeError("Empty signal voxel batch")

    coords = torch.cat(all_coords, dim=0)
    feats = torch.cat(all_feats, dim=0)
    x = sp.SparseTensor(feats, coords)

    with torch.no_grad():
        latent = encoder(x, sample_posterior=False)
    return latent


def mesh_to_ovoxel_batch_local(
    vertices_list: Sequence[torch.Tensor],
    faces_list: Sequence[torch.Tensor],
    resolution: int = 512,
    voxelize_workers: Optional[int] = None,
    return_timing: bool = False,
):
    """Batched mesh -> O-Voxel only (CPU), without running the Trellis2 encoder."""
    if len(vertices_list) != len(faces_list):
        raise ValueError("vertices_list and faces_list must have same length")
    if len(vertices_list) == 0:
        raise ValueError("Batch is empty")

    batch_size = len(vertices_list)
    workers = _resolve_voxelize_workers(voxelize_workers, batch_size)

    t_total = time.perf_counter()
    voxel_indices_list, attributes_list, mesh_times = _mesh_to_ovoxel_batch_cpu(
        vertices_list,
        faces_list,
        resolution,
        workers,
    )

    for i, voxel_indices in enumerate(voxel_indices_list):
        if voxel_indices is None or voxel_indices.numel() == 0:
            raise EmptyVoxelizationError(i)

    ovoxel_list = [
        {
            "voxel_indices": voxel_indices,
            "attributes": attributes,
            "aabb": [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        }
        for voxel_indices, attributes in zip(voxel_indices_list, attributes_list)
    ]

    if return_timing:
        total_input_voxels = int(sum(v.shape[0] for v in voxel_indices_list))
        wall_s = float(time.perf_counter() - t_total)
        timing = {
            "mesh_to_ovoxel_total_s": float(sum(mesh_times)),
            "mesh_to_ovoxel_avg_s": float(sum(mesh_times) / max(1, len(mesh_times))),
            "mesh_to_ovoxel_wall_s": wall_s,
            "total_s": wall_s,
            "num_meshes": int(batch_size),
            "num_input_voxels": total_input_voxels,
            "voxelize_workers": int(workers),
        }
        return ovoxel_list, timing

    return ovoxel_list


def encode_ovoxel_batch_local(
    voxel_indices_list: Sequence[torch.Tensor],
    attributes_list: Sequence[Dict[str, torch.Tensor]],
    device: str = "cuda",
    model_name: str = "microsoft/TRELLIS.2-4B",
    return_timing: bool = False,
):
    """Batched O-Voxel -> latent for frozen Trellis2 shape encoder."""
    if len(voxel_indices_list) != len(attributes_list):
        raise ValueError("voxel_indices_list and attributes_list must have same length")
    if len(voxel_indices_list) == 0:
        raise ValueError("Batch is empty")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    for i, voxel_indices in enumerate(voxel_indices_list):
        if voxel_indices is None or voxel_indices.numel() == 0:
            raise EmptyVoxelizationError(i)

    encoder = _shape_encoder(model_name=model_name, device=device)

    t_total = time.perf_counter()
    t_enc0 = time.perf_counter()
    latent = _encode_batched_shape_ovoxels(voxel_indices_list, attributes_list, encoder=encoder, device=device)
    t_enc = time.perf_counter() - t_enc0

    latent_feats_list, latent_coords_list = _split_latent_by_batch(
        latent.feats,
        latent.coords,
        batch_size=len(voxel_indices_list),
    )

    if return_timing:
        total_latent_tokens = int(sum(z.shape[0] for z in latent_feats_list))
        timing = {
            "encoder_forward_s": float(t_enc),
            "total_s": float(time.perf_counter() - t_total),
            "num_meshes": int(len(voxel_indices_list)),
            "num_latent_tokens": total_latent_tokens,
        }
        return latent_feats_list, latent_coords_list, timing

    return latent_feats_list, latent_coords_list


def encode_signal_ovoxel_batch_local(
    voxel_indices_list: Sequence[torch.Tensor],
    signal_attrs_list: Sequence[torch.Tensor],
    device: str = "cuda",
    model_name: str = "microsoft/TRELLIS.2-4B",
    return_timing: bool = False,
):
    """Batched O-Voxel signal attrs -> latent for frozen Trellis2 texture encoder."""
    if len(voxel_indices_list) != len(signal_attrs_list):
        raise ValueError("voxel_indices_list and signal_attrs_list must have same length")
    if len(voxel_indices_list) == 0:
        raise ValueError("Batch is empty")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    for i, voxel_indices in enumerate(voxel_indices_list):
        if voxel_indices is None or voxel_indices.numel() == 0:
            raise EmptyVoxelizationError(i)

    encoder = _tex_encoder(model_name=model_name, device=device)

    t_total = time.perf_counter()
    t_enc0 = time.perf_counter()
    latent = _encode_batched_signal_ovoxels(voxel_indices_list, signal_attrs_list, encoder=encoder, device=device)
    t_enc = time.perf_counter() - t_enc0

    latent_feats_list, latent_coords_list = _split_latent_by_batch(
        latent.feats,
        latent.coords,
        batch_size=len(voxel_indices_list),
    )

    if return_timing:
        total_latent_tokens = int(sum(z.shape[0] for z in latent_feats_list))
        timing = {
            "tex_encoder_forward_s": float(t_enc),
            "total_s": float(time.perf_counter() - t_total),
            "num_meshes": int(len(voxel_indices_list)),
            "num_latent_tokens": total_latent_tokens,
        }
        return latent_feats_list, latent_coords_list, timing

    return latent_feats_list, latent_coords_list


def encode_dual_ovoxel_batch_local(
    voxel_indices_list: Sequence[torch.Tensor],
    shape_attributes_list: Sequence[Dict[str, torch.Tensor]],
    signal_attrs_list: Sequence[torch.Tensor],
    device: str = "cuda",
    model_name: str = "microsoft/TRELLIS.2-4B",
    return_timing: bool = False,
):
    """Encode both shape and signal O-Voxel streams in one batched call."""
    if len(voxel_indices_list) != len(shape_attributes_list) or len(voxel_indices_list) != len(signal_attrs_list):
        raise ValueError("Input lists must have same length")
    if len(voxel_indices_list) == 0:
        raise ValueError("Batch is empty")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    shape_encoder = _shape_encoder(model_name=model_name, device=device)
    tex_encoder = _tex_encoder(model_name=model_name, device=device)

    t_total = time.perf_counter()

    t_shape = time.perf_counter()
    shape_latent = _encode_batched_shape_ovoxels(
        voxel_indices_list,
        shape_attributes_list,
        encoder=shape_encoder,
        device=device,
    )
    t_shape = time.perf_counter() - t_shape

    t_tex = time.perf_counter()
    tex_latent = _encode_batched_signal_ovoxels(
        voxel_indices_list,
        signal_attrs_list,
        encoder=tex_encoder,
        device=device,
    )
    t_tex = time.perf_counter() - t_tex

    shape_feats_list, shape_coords_list = _split_latent_by_batch(
        shape_latent.feats,
        shape_latent.coords,
        batch_size=len(voxel_indices_list),
    )
    tex_feats_list, tex_coords_list = _split_latent_by_batch(
        tex_latent.feats,
        tex_latent.coords,
        batch_size=len(voxel_indices_list),
    )

    if return_timing:
        timing = {
            "shape_encoder_forward_s": float(t_shape),
            "tex_encoder_forward_s": float(t_tex),
            "total_s": float(time.perf_counter() - t_total),
            "num_meshes": int(len(voxel_indices_list)),
            "shape_num_latent_tokens": int(sum(z.shape[0] for z in shape_feats_list)),
            "tex_num_latent_tokens": int(sum(z.shape[0] for z in tex_feats_list)),
        }
        return shape_feats_list, shape_coords_list, tex_feats_list, tex_coords_list, timing

    return shape_feats_list, shape_coords_list, tex_feats_list, tex_coords_list


def encode_constraint_mesh_batch_local(
    vertices_list: Sequence[torch.Tensor],
    faces_list: Sequence[torch.Tensor],
    resolution: int = 512,
    device: str = "cuda",
    model_name: str = "microsoft/TRELLIS.2-4B",
    voxelize_workers: Optional[int] = None,
    return_timing: bool = False,
):
    """Legacy shape-only batch encoding entrypoint (kept as low-level utility)."""
    if len(vertices_list) != len(faces_list):
        raise ValueError("vertices_list and faces_list must have same length")
    if len(vertices_list) == 0:
        raise ValueError("Batch is empty")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    batch_size = len(vertices_list)
    workers = _resolve_voxelize_workers(voxelize_workers, batch_size)

    t_total = time.perf_counter()
    voxel_indices_list: List[torch.Tensor] = [None] * batch_size  # type: ignore[assignment]
    attributes_list: List[Dict[str, torch.Tensor]] = [None] * batch_size  # type: ignore[assignment]
    mesh_times: List[float] = [0.0] * batch_size

    if workers > 1 and batch_size > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_mesh_to_ovoxel_cpu_timed, v, f, resolution): i
                for i, (v, f) in enumerate(zip(vertices_list, faces_list))
            }
            for future, idx in list(futures.items()):
                voxel_indices, attributes, dt = future.result()
                voxel_indices_list[idx] = voxel_indices
                attributes_list[idx] = attributes
                mesh_times[idx] = dt
    else:
        for i, (verts, faces) in enumerate(zip(vertices_list, faces_list)):
            voxel_indices, attributes, dt = _mesh_to_ovoxel_cpu_timed(verts, faces, resolution)
            voxel_indices_list[i] = voxel_indices
            attributes_list[i] = attributes
            mesh_times[i] = dt

    for i, voxel_indices in enumerate(voxel_indices_list):
        if voxel_indices is None or voxel_indices.numel() == 0:
            raise EmptyVoxelizationError(i)

    encoder = _shape_encoder(model_name=model_name, device=device)

    t_enc0 = time.perf_counter()
    latent = _encode_batched_shape_ovoxels(voxel_indices_list, attributes_list, encoder=encoder, device=device)
    t_enc = time.perf_counter() - t_enc0

    latent_feats_list, latent_coords_list = _split_latent_by_batch(
        latent.feats,
        latent.coords,
        batch_size=batch_size,
    )

    ovoxel_list = [
        {
            "voxel_indices": voxel_indices,
            "attributes": attributes,
            "aabb": [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        }
        for voxel_indices, attributes in zip(voxel_indices_list, attributes_list)
    ]

    if return_timing:
        total_input_voxels = int(sum(v.shape[0] for v in voxel_indices_list))
        total_latent_tokens = int(sum(z.shape[0] for z in latent_feats_list))
        timing = {
            "mesh_to_ovoxel_total_s": float(sum(mesh_times)),
            "mesh_to_ovoxel_avg_s": float(sum(mesh_times) / max(1, len(mesh_times))),
            "encoder_forward_s": float(t_enc),
            "total_s": float(time.perf_counter() - t_total),
            "num_meshes": int(batch_size),
            "num_input_voxels": total_input_voxels,
            "num_latent_tokens": total_latent_tokens,
            "voxelize_workers": int(workers),
        }
        return latent_feats_list, latent_coords_list, ovoxel_list, timing

    return latent_feats_list, latent_coords_list, ovoxel_list


def decode_constraint_latent_local(
    latent_feats: torch.Tensor,
    latent_coords: torch.Tensor,
    resolution: int = 512,
    device: str = "cuda",
    model_name: str = "microsoft/TRELLIS.2-4B",
):
    """Decode shape latent tokens to mesh tuple `(vertices, faces)` using local Trellis2 decoder."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dec = _shape_decoder(model_name=model_name, device=device)
    if hasattr(dec, "set_resolution"):
        dec.set_resolution(int(resolution))

    z = _latent_sparse_tensor(latent_feats, latent_coords, device)

    with torch.no_grad():
        meshes = dec(z)

    if isinstance(meshes, tuple):
        meshes = meshes[0]
    if not isinstance(meshes, list) or len(meshes) == 0:
        raise RuntimeError("Trellis2 decoder returned no mesh output")

    mesh0 = meshes[0]
    if not isinstance(mesh0, (tuple, list)) or len(mesh0) < 2:
        raise RuntimeError("Unexpected Trellis2 decoder mesh format")

    vertices, faces = mesh0[0], mesh0[1]
    return vertices.detach().cpu(), faces.detach().cpu()


def decode_signal_latent_local(
    latent_feats: torch.Tensor,
    latent_coords: torch.Tensor,
    device: str = "cuda",
    model_name: str = "microsoft/TRELLIS.2-4B",
    shape_latent_feats: Optional[torch.Tensor] = None,
    shape_latent_coords: Optional[torch.Tensor] = None,
):
    """Decode signal latent to sparse voxel attrs.

    The texture decoder requires subdivision guidance (guide_subs).
    We derive it from the shape decoder when shape latents are provided.

    Returns:
      coords: [N,4] int tensor
      attrs_u8: [N,6] uint8 tensor
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dec_tex = _tex_decoder(model_name=model_name, device=device)
    z_tex = _latent_sparse_tensor(latent_feats, latent_coords, device)

    guide_subs = None
    if shape_latent_feats is not None and shape_latent_coords is not None:
        dec_shape = _shape_decoder(model_name=model_name, device=device)
        z_shape = _latent_sparse_tensor(shape_latent_feats, shape_latent_coords, device)
        with torch.no_grad():
            shape_out = dec_shape(z_shape, return_subs=True)
        if isinstance(shape_out, tuple) and len(shape_out) >= 2:
            guide_subs = shape_out[1]

    with torch.no_grad():
        if guide_subs is not None:
            y = dec_tex(z_tex, guide_subs=guide_subs)
        else:
            y = dec_tex(z_tex)

    coords = y.coords.detach().cpu().int()
    attrs = y.feats.detach().cpu().float()
    attrs_u8 = torch.clamp((attrs * 0.5 + 0.5) * 255.0, 0, 255).to(torch.uint8)
    return coords, attrs_u8


def encode_constraint_mesh_local(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    resolution: int = 512,
    device: str = "cuda",
    model_name: str = "microsoft/TRELLIS.2-4B",
    return_timing: bool = False,
):
    """Mesh -> O-Voxel -> latent using local, frozen Trellis2 shape encoder."""
    out = encode_constraint_mesh_batch_local(
        [vertices.float()],
        [faces.long()],
        resolution=resolution,
        device=device,
        model_name=model_name,
        voxelize_workers=0,
        return_timing=return_timing,
    )

    if return_timing:
        feats_list, coords_list, ovoxel_list, timing = out
        return feats_list[0], coords_list[0], ovoxel_list[0], timing

    feats_list, coords_list, ovoxel_list = out
    return feats_list[0], coords_list[0], ovoxel_list[0]
