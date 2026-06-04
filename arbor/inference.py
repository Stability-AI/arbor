"""Inference-only Arbor pipeline."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_MODEL_REPO = "StabilityLabs/arbor"
DEFAULT_MODEL_DIR = Path("artifacts/model")
DEFAULT_CONFIG_NAME = "arbor_sparse_structure_config.json"
DEFAULT_SLAT_CONFIG_NAME = "slat_flow_txt_dit_B_64l8p2_geo_router_v1_ft_fp16.json"
DEFAULT_CHECKPOINT_NAME = "denoiser_ema0.9999_step0053000.pt"
DEFAULT_SLAT_PIPELINE = "microsoft/TRELLIS-text-base"

_PUBLIC_MODEL_FILES = [DEFAULT_CONFIG_NAME, DEFAULT_SLAT_CONFIG_NAME, DEFAULT_CHECKPOINT_NAME]

_CUBE_CORNERS = np.asarray(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=np.float32,
)
_FACE_SPECS = (
    ((-1, 0, 0), (0, 4, 7, 3)),
    ((1, 0, 0), (1, 2, 6, 5)),
    ((0, -1, 0), (0, 1, 5, 4)),
    ((0, 1, 0), (3, 7, 6, 2)),
    ((0, 0, -1), (0, 3, 2, 1)),
    ((0, 0, 1), (4, 5, 6, 7)),
)


@dataclass(frozen=True)
class ConstraintSet:
    hull: tuple[Path, ...]
    avoidance: tuple[Path, ...] = ()
    touch: tuple[Path, ...] = ()
    source_mesh: Path | None = None


@dataclass(frozen=True)
class ArborResult:
    output_dir: Path
    mesh_path: Path | None
    sparse_structure_path: Path
    info_path: Path
    empty: bool
    runtime_s: float
    warnings: tuple[str, ...] = field(default_factory=tuple)


def _read_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _runtime_block(config: Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(config.get("runtime"), dict):
        return dict(config["runtime"])
    dataset_args = dict(config.get("dataset", {}).get("args", {}))
    trainer_args = dict(config.get("trainer", {}).get("args", {}))
    return {
        "pretrained_ss_dec": dataset_args.get("pretrained_ss_dec", "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16"),
        "constraint_latent_resolution": dataset_args.get("constraint_latent_resolution", 512),
        "max_geo_tokens": dataset_args.get("max_geo_tokens", 2048),
        "use_geo_router": dataset_args.get("use_geo_router", True),
        "trellis2_model_name": dataset_args.get("trellis2_model_name", "microsoft/TRELLIS.2-4B"),
        "text_cond_model": trainer_args.get("text_cond_model", "openai/clip-vit-large-patch14"),
        "sigma_min": trainer_args.get("sigma_min", 1e-5),
        "ss_normalization": dataset_args.get("normalization"),
    }


def _normalize_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    if state_dict and all(str(key).startswith("module.") for key in state_dict):
        return {str(key)[7:]: value for key, value in state_dict.items()}
    return state_dict


def _torch_load(path: str | Path):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _clean_mesh(mesh):
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    return mesh


def _merge_meshes(meshes):
    import open3d as o3d

    verts, faces, offset = [], [], 0
    for mesh in meshes:
        v = np.asarray(mesh.vertices)
        f = np.asarray(mesh.triangles)
        if v.size == 0 or f.size == 0:
            continue
        verts.append(v)
        faces.append(f + offset)
        offset += len(v)
    merged = o3d.geometry.TriangleMesh()
    if not verts:
        return merged
    merged.vertices = o3d.utility.Vector3dVector(np.concatenate(verts, axis=0))
    merged.triangles = o3d.utility.Vector3iVector(np.concatenate(faces, axis=0))
    return _clean_mesh(merged)


def _mesh_to_tensors(mesh):
    import torch

    return (
        torch.from_numpy(np.asarray(mesh.vertices, dtype=np.float32)),
        torch.from_numpy(np.asarray(mesh.triangles, dtype=np.int64)),
    )


def _coords_to_unit_pos(coords, grid_size: int):
    return (coords.float() + 0.5) / float(grid_size) - 0.5


def _latent_grid_size(coords) -> int:
    if coords.ndim != 2 or coords.shape[1] < 4 or coords.shape[0] == 0:
        raise ValueError(f"Cannot infer latent grid size from coords shape {tuple(coords.shape)}")
    return int(coords[:, -3:].max().item()) + 1


def _surface_mesh(occupancy: np.ndarray):
    import open3d as o3d

    occ = np.asarray(occupancy, dtype=bool)
    if occ.ndim != 3 or not occ.any():
        return o3d.geometry.TriangleMesh()
    resolution = int(occ.shape[0])
    voxel_size = 1.0 / float(resolution)
    vertices, faces = [], []
    for coord in np.argwhere(occ):
        min_corner = coord.astype(np.float32) * voxel_size - 0.5
        cube = min_corner[None, :] + _CUBE_CORNERS * voxel_size
        for delta, corner_ids in _FACE_SPECS:
            neighbor = coord + np.asarray(delta, dtype=np.int64)
            if np.all(neighbor >= 0) and np.all(neighbor < resolution) and occ[tuple(neighbor)]:
                continue
            base = len(vertices)
            vertices.extend(cube[np.asarray(corner_ids, dtype=np.int64)])
            faces.append([base, base + 1, base + 2])
            faces.append([base, base + 2, base + 3])
    mesh = o3d.geometry.TriangleMesh()
    if not vertices:
        return mesh
    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(vertices, dtype=np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(np.asarray(faces, dtype=np.int32))
    return _clean_mesh(mesh)


def _surface_to_slat_coords(surface: np.ndarray, pipeline: Any, device):
    import torch
    import open3d as o3d

    mesh = _surface_mesh(surface)
    if not mesh.has_vertices() or not mesh.has_triangles():
        return torch.zeros((0, 4), dtype=torch.int32, device=device)
    coords3 = pipeline.voxelize(o3d.geometry.TriangleMesh(mesh))
    coords3 = coords3.to(device=device, dtype=torch.int32) if torch.is_tensor(coords3) else torch.as_tensor(coords3, dtype=torch.int32, device=device)
    batch = torch.zeros((coords3.shape[0], 1), dtype=torch.int32, device=device)
    return torch.cat([batch, coords3], dim=1)


def _to_o3d_mesh(mesh: Any):
    import torch
    import open3d as o3d

    if isinstance(mesh, o3d.geometry.TriangleMesh):
        return _clean_mesh(o3d.geometry.TriangleMesh(mesh))
    vertices, faces = getattr(mesh, "vertices", None), getattr(mesh, "faces", None)
    out = o3d.geometry.TriangleMesh()
    if vertices is None or faces is None:
        return out
    v = vertices.detach().cpu().numpy() if torch.is_tensor(vertices) else np.asarray(vertices)
    f = faces.detach().cpu().numpy() if torch.is_tensor(faces) else np.asarray(faces)
    out.vertices = o3d.utility.Vector3dVector(np.asarray(v, dtype=np.float64))
    out.triangles = o3d.utility.Vector3iVector(np.asarray(f, dtype=np.int32))
    if out.has_triangles():
        out.compute_vertex_normals()
    return _clean_mesh(out)


def _is_model_prefix(path: str | Path) -> bool:
    prefix = Path(path)
    return Path(f"{prefix}.json").exists() and Path(f"{prefix}.safetensors").exists()


def _resolve_model_ref(pipeline_root: Path, value: str | Path) -> str:
    raw = str(value).strip()
    candidate = Path(raw).expanduser()
    local = (pipeline_root / candidate).resolve()
    if candidate.is_absolute() and _is_model_prefix(candidate):
        return str(candidate)
    if _is_model_prefix(local):
        return str(local)
    if _is_model_prefix(candidate):
        return str(candidate.resolve())
    return raw


def _is_hf_repo_id(value: str | Path | None) -> bool:
    if value in (None, "") or Path(str(value)).exists():
        return False
    parts = str(value).split("/")
    return len(parts) == 2 and all(parts)


class ArborPipeline:
    def __init__(
        self,
        *,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        model_repo: str = DEFAULT_MODEL_REPO,
        checkpoint: str | Path | None = None,
        config: str | Path | None = None,
        slat_pipeline: str = DEFAULT_SLAT_PIPELINE,
        slat_checkpoint: str | Path | None = None,
        slat_mesh_decoder: str | Path | None = None,
        device: str = "cuda",
        download: bool = True,
    ) -> None:
        self.repo_root = Path(__file__).resolve().parents[1]
        self.model_repo = model_repo
        self.model_dir = Path(model_dir).expanduser()
        if not self.model_dir.is_absolute():
            self.model_dir = (self.repo_root / self.model_dir).resolve()
        self.model_dir = self._ensure_model_dir(download)
        self.config_path = Path(config).expanduser().resolve() if config else self.model_dir / DEFAULT_CONFIG_NAME
        self.checkpoint_path = Path(checkpoint).expanduser().resolve() if checkpoint else self.model_dir / DEFAULT_CHECKPOINT_NAME
        self.slat_config_path = self.model_dir / DEFAULT_SLAT_CONFIG_NAME
        if not self.slat_config_path.exists():
            self.slat_config_path = self.repo_root / "configs" / DEFAULT_SLAT_CONFIG_NAME
        self.slat_pipeline_path = slat_pipeline
        self.slat_checkpoint_path = Path(slat_checkpoint).expanduser().resolve() if slat_checkpoint else None
        self.slat_mesh_decoder_path = str(slat_mesh_decoder) if slat_mesh_decoder else None
        self.device_arg = device
        self._runtime_loaded = False

    def _ensure_model_dir(self, download: bool) -> Path:
        if (self.model_dir / DEFAULT_CONFIG_NAME).exists() and (self.model_dir / DEFAULT_CHECKPOINT_NAME).exists():
            return self.model_dir
        if not download:
            raise FileNotFoundError(f"Missing model files in {self.model_dir}")
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo_id=self.model_repo, local_dir=str(self.model_dir), allow_patterns=_PUBLIC_MODEL_FILES + ["README.md", "LICENSE*"])).resolve()

    def load(self) -> "ArborPipeline":
        if self._runtime_loaded:
            return self
        import open3d as o3d
        import torch
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, CLIPTextModel
        from huggingface_hub import snapshot_download

        if str(self.repo_root) not in sys.path:
            sys.path.insert(0, str(self.repo_root))
        import trellis.models as models_mod
        import trellis.pipelines.samplers as samplers_mod
        from trellis.pipelines.trellis_text_to_3d import TrellisTextTo3DPipeline
        from trellis.utils.constraint_signal_builder import align_features_by_coords, build_constraint_signal_attrs_for_ovoxel
        from trellis.utils.trellis2_local import encode_constraint_mesh_local, encode_signal_ovoxel_batch_local

        self.o3d, self.torch = o3d, torch
        self.models_mod, self.samplers_mod = models_mod, samplers_mod
        self.TrellisTextTo3DPipeline = TrellisTextTo3DPipeline
        self.load_file, self.snapshot_download = load_file, snapshot_download
        self.AutoTokenizer, self.CLIPTextModel = AutoTokenizer, CLIPTextModel
        self.align_features_by_coords = align_features_by_coords
        self.build_constraint_signal_attrs_for_ovoxel = build_constraint_signal_attrs_for_ovoxel
        self.encode_constraint_mesh_local = encode_constraint_mesh_local
        self.encode_signal_ovoxel_batch_local = encode_signal_ovoxel_batch_local

        self.config = _read_json(self.config_path)
        self.model_cfg = dict(self.config["models"]["denoiser"])
        self.runtime_cfg = _runtime_block(self.config)
        self.ss_normalization = self.runtime_cfg.get("ss_normalization")
        self.device = torch.device(self.device_arg if self.device_arg else "cuda")
        if self.device.type != "cuda":
            raise RuntimeError("Arbor inference currently requires CUDA.")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        self.denoiser = self._load_denoiser().to(self.device).eval()
        self.ss_decoder = self.models_mod.from_pretrained(self.runtime_cfg["pretrained_ss_dec"]).to(self.device).eval()
        text_model = self.runtime_cfg.get("text_cond_model", "openai/clip-vit-large-patch14")
        self.tokenizer = self.AutoTokenizer.from_pretrained(text_model)
        self.text_model = self.CLIPTextModel.from_pretrained(text_model).to(self.device).eval()
        self.null_cond = self._encode_prompts([""])
        self.sampler = self.samplers_mod.FlowEulerCfgSampler(float(self.runtime_cfg.get("sigma_min", 1e-5)))
        self._load_slat_runtime()
        self._runtime_loaded = True
        return self

    def _load_pretrained_partial(self, model, pretrained_path: str) -> None:
        if _is_model_prefix(pretrained_path):
            model_file = f"{pretrained_path}.safetensors"
        else:
            parts = pretrained_path.split("/")
            if len(parts) < 3:
                raise ValueError(f"Expected HF model prefix org/repo/path, got {pretrained_path}")
            repo_id = f"{parts[0]}/{parts[1]}"
            model_name = "/".join(parts[2:])
            from huggingface_hub import hf_hub_download
            model_file = hf_hub_download(repo_id, f"{model_name}.safetensors")
        state_dict = self.load_file(model_file)
        model_state, loaded = model.state_dict(), 0
        for key, value in state_dict.items():
            if key in model_state and model_state[key].shape == value.shape:
                model_state[key] = value
                loaded += 1
        if loaded == 0:
            raise RuntimeError(f"Partial pretrained load matched zero tensors from {pretrained_path}")
        model.load_state_dict(model_state, strict=False)

    def _load_denoiser(self):
        model = getattr(self.models_mod, self.model_cfg["name"])(**self.model_cfg["args"])
        pretrained = self.model_cfg.get("pretrained")
        if pretrained:
            if self.model_cfg.get("allow_partial_pretrained", False):
                self._load_pretrained_partial(model, pretrained)
            else:
                model.load_state_dict(self.models_mod.from_pretrained(pretrained).state_dict(), strict=True)
        state_dict = _torch_load(self.checkpoint_path)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        load_result = model.load_state_dict(_normalize_state_dict(state_dict), strict=False)
        self.checkpoint_missing_keys = sorted(load_result.missing_keys)
        self.checkpoint_unexpected_keys = sorted(load_result.unexpected_keys)
        if len(self.checkpoint_missing_keys) + len(self.checkpoint_unexpected_keys) > 32:
            raise RuntimeError(f"Checkpoint/model mismatch: missing={len(self.checkpoint_missing_keys)} unexpected={len(self.checkpoint_unexpected_keys)}")
        return model

    def _load_slat_runtime(self) -> None:
        source = str(self.slat_pipeline_path)
        if _is_hf_repo_id(source):
            source = self.snapshot_download(repo_id=source)
        pipeline_root = Path(source).expanduser().resolve()
        args = _read_json(pipeline_root / "pipeline.json").get("args", {})
        refs = dict(args.get("models", {}))
        sampler_spec = dict(args.get("slat_sampler", {}))
        sampler = getattr(self.samplers_mod, sampler_spec["name"])(**dict(sampler_spec.get("args", {})))
        slat_flow_ref = _resolve_model_ref(pipeline_root, refs.get("slat_flow_model", ""))
        mesh_decoder_ref = self.slat_mesh_decoder_path or _resolve_model_ref(pipeline_root, refs.get("slat_decoder_mesh", ""))
        slat_flow = self.models_mod.from_pretrained(slat_flow_ref).to(self.device).eval()
        mesh_decoder = self.models_mod.from_pretrained(mesh_decoder_ref).to(self.device).eval()
        self.slat_pipeline = self.TrellisTextTo3DPipeline(
            models={"slat_flow_model": slat_flow, "slat_decoder_mesh": mesh_decoder},
            sparse_structure_sampler=None,
            slat_sampler=sampler,
            slat_normalization=dict(args.get("slat_normalization", {})),
            text_cond_model=args.get("text_cond_model", self.runtime_cfg.get("text_cond_model")),
        )
        self.slat_pipeline.slat_sampler_params = dict(sampler_spec.get("params", {}))
        self.slat_pipeline.sparse_structure_sampler_params = {}

    def _encode_prompts(self, prompts: Sequence[str]):
        with self.torch.no_grad():
            enc = self.tokenizer(list(prompts), max_length=77, padding="max_length", truncation=True, return_tensors="pt")
            return self.text_model(input_ids=enc["input_ids"].to(self.device)).last_hidden_state

    def _build_geo_tokens(self, shape_feats, shape_coords, signal_feats, signal_coords):
        signal_aligned, signal_match = self.align_features_by_coords(shape_coords, signal_coords, signal_feats, default_value=0.0)
        dual_feats = self.torch.cat([shape_feats, signal_aligned], dim=-1)
        raw_count = int(dual_feats.shape[0])
        grid_size = _latent_grid_size(shape_coords)
        pos_scale = self.torch.tensor([float(grid_size)], dtype=self.torch.float32, device=self.device)
        if self.runtime_cfg.get("use_geo_router", True):
            stats = {"raw_count": float(raw_count), "used_count": float(raw_count), "truncated_count": 0.0, "signal_match_ratio": float(signal_match.float().mean().item()), "latent_grid_size": float(grid_size)}
            return {
                "flat_feats": dual_feats.to(self.device, dtype=self.torch.float32),
                "flat_coords": shape_coords[:, 1:].to(self.device, dtype=self.torch.long),
                "flat_pos": _coords_to_unit_pos(shape_coords[:, 1:], grid_size).to(self.device, dtype=self.torch.float32),
                "flat_batch_index": self.torch.zeros(raw_count, dtype=self.torch.long, device=self.device),
                "counts": self.torch.tensor([raw_count], dtype=self.torch.long, device=self.device),
                "pos_scale": pos_scale,
                "raw_count": self.torch.tensor(float(raw_count), dtype=self.torch.float32, device=self.device),
                "truncated_count": self.torch.tensor(0.0, dtype=self.torch.float32, device=self.device),
                "signal_match_ratio": self.torch.tensor(stats["signal_match_ratio"], dtype=self.torch.float32, device=self.device),
            }, stats
        used = min(raw_count, int(self.runtime_cfg.get("max_geo_tokens", 2048)))
        stats = {"raw_count": float(raw_count), "used_count": float(used), "truncated_count": float(max(0, raw_count - used)), "signal_match_ratio": float(signal_match[:used].float().mean().item()), "latent_grid_size": float(grid_size)}
        return {"feats": dual_feats[:used].to(self.device, dtype=self.torch.float32).unsqueeze(0), "pos": _coords_to_unit_pos(shape_coords[:used, 1:], grid_size).to(self.device, dtype=self.torch.float32).unsqueeze(0), "mask": self.torch.ones(1, used, dtype=self.torch.bool, device=self.device), "pos_scale": pos_scale}, stats

    def _decode_ss_logits(self, latent):
        if self.ss_normalization:
            mean = self.torch.as_tensor(self.ss_normalization["mean"], device=latent.device, dtype=latent.dtype).reshape(1, -1, 1, 1, 1)
            std = self.torch.as_tensor(self.ss_normalization["std"], device=latent.device, dtype=latent.dtype).reshape(1, -1, 1, 1, 1)
            latent = latent * std + mean
        return self.ss_decoder(latent)[:, 0]

    def _geometry_constraint(self, constraints: ConstraintSet) -> dict[str, Any]:
        components = []
        source_mesh = None
        if constraints.source_mesh and Path(constraints.source_mesh).exists():
            source_mesh = self.o3d.io.read_triangle_mesh(str(constraints.source_mesh))
        for tag, paths in [("hull", constraints.hull), ("avoidance", constraints.avoidance), ("touchable", constraints.touch)]:
            for i, path in enumerate(paths):
                mesh = self.o3d.io.read_triangle_mesh(str(path))
                if not mesh.has_vertices() or not mesh.has_triangles():
                    raise ValueError(f"{tag} constraint mesh is empty or invalid: {path}")
                components.append({"name": f"{tag}_{i}", "tag": tag, "mesh": mesh, "aux": {}})
        merged = _merge_meshes([c["mesh"] for c in components])
        if source_mesh is None or not source_mesh.has_vertices() or not source_mesh.has_triangles():
            source_mesh = _merge_meshes([c["mesh"] for c in components if c["tag"] == "hull"])
        return {"mesh": merged, "source_mesh": source_mesh, "components": components, "aux": {}}

    def run(self, *, prompt: str, constraints: ConstraintSet, output_dir: str | Path, seed: int = 1, steps: int = 50, cfg_text_strength: float = 3.0, cfg_geo_strength: float = 1.5, cfg_cross_strength: float = 0.0, occ_threshold: float = 0.0, slat_steps: int | None = None, slat_cfg_strength: float | None = None) -> ArborResult:
        self.load()
        if not constraints.hull:
            raise ValueError("Arbor requires at least one hull constraint mesh.")
        t0 = time.perf_counter()
        output_dir = Path(output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        random.seed(seed)
        np.random.seed(seed)
        self.torch.manual_seed(seed)
        self.torch.cuda.manual_seed_all(seed)

        geometry_constraint = self._geometry_constraint(constraints)
        verts, faces = _mesh_to_tensors(geometry_constraint["mesh"])
        shape_feats, shape_coords, ovx = self.encode_constraint_mesh_local(verts, faces, resolution=int(self.runtime_cfg.get("constraint_latent_resolution", 512)), device=str(self.device), model_name=self.runtime_cfg.get("trellis2_model_name", "microsoft/TRELLIS.2-4B"), return_timing=False)
        signal_attrs, signal_stats = self.build_constraint_signal_attrs_for_ovoxel(ovx["voxel_indices"], geometry_constraint, resolution=int(self.runtime_cfg.get("constraint_latent_resolution", 512)))
        signal_feats_list, signal_coords_list = self.encode_signal_ovoxel_batch_local([ovx["voxel_indices"]], [signal_attrs], device=str(self.device), model_name=self.runtime_cfg.get("trellis2_model_name", "microsoft/TRELLIS.2-4B"), return_timing=False)
        geo_tokens, token_stats = self._build_geo_tokens(shape_feats, shape_coords, signal_feats_list[0], signal_coords_list[0])

        with self.torch.no_grad():
            cond = self._encode_prompts([prompt])
            neg_cond = self.null_cond.expand(cond.shape[0], -1, -1)
            reso = int(self.model_cfg["args"]["resolution"])
            gen = self.torch.Generator(device=self.device)
            gen.manual_seed(int(seed))
            noise = self.torch.randn((1, int(self.model_cfg["args"]["in_channels"]), reso, reso, reso), device=self.device, dtype=self.torch.float32, generator=gen)
            sampled = self.sampler.sample(self.denoiser, noise=noise, cond=cond, neg_cond=neg_cond, steps=int(steps), cfg_strength=float(cfg_text_strength), cfg_text_strength=float(cfg_text_strength), cfg_geo_strength=float(cfg_geo_strength), cfg_cross_strength=float(cfg_cross_strength), geo_tokens=geo_tokens, verbose=False)
            logits = self._decode_ss_logits(sampled.samples)
        surface = (logits[0] > float(occ_threshold)).detach().cpu().numpy().astype(bool)
        ss_path = output_dir / "ss_surface.npz"
        np.savez_compressed(ss_path, surface=surface.astype(np.uint8))

        mesh_path = None
        warning = ""
        slat_params: dict[str, Any] = {}
        if surface.any():
            coords = _surface_to_slat_coords(surface, self.slat_pipeline, self.device)
            cond = self.slat_pipeline.get_cond([prompt])
            self.torch.manual_seed(int(seed))
            self.torch.cuda.manual_seed_all(int(seed))
            if slat_steps and slat_steps > 0:
                slat_params["steps"] = int(slat_steps)
            if slat_cfg_strength is not None and slat_cfg_strength >= 0:
                slat_params["cfg_strength"] = float(slat_cfg_strength)
            slat = self.slat_pipeline.sample_slat(cond, coords, sampler_params=slat_params)
            out = self.slat_pipeline.decode_slat(slat, formats=["mesh"]).get("mesh")
            pred_mesh = _to_o3d_mesh(out[0] if isinstance(out, list) and out else out)
            if pred_mesh.has_vertices() and pred_mesh.has_triangles():
                mesh_path = output_dir / "mesh.ply"
                self.o3d.io.write_triangle_mesh(str(mesh_path), pred_mesh)
            else:
                warning = "Arbor produced a sparse structure but no extractable mesh."
        else:
            warning = "Arbor produced an empty sparse-structure surface."

        info_path = output_dir / "generation_info.json"
        _write_json(info_path, {
            "prompt": prompt,
            "seed": int(seed),
            "model_repo": self.model_repo,
            "model_files": {"checkpoint": self.checkpoint_path.name, "config": self.config_path.name, "slat_pipeline": str(self.slat_pipeline_path), "slat_config": self.slat_config_path.name},
            "parameters": {"steps": int(steps), "cfg_text_strength": float(cfg_text_strength), "cfg_geo_strength": float(cfg_geo_strength), "cfg_cross_strength": float(cfg_cross_strength), "occ_threshold": float(occ_threshold), "slat_steps": slat_steps, "slat_cfg_strength": slat_cfg_strength},
            "token_stats": token_stats,
            "signal_stats": {"normal_match_ratio": float(signal_stats.normal_match_ratio), "hull_voxel_count": int(signal_stats.hull_voxel_count), "avoidance_voxel_count": int(signal_stats.avoidance_voxel_count), "touchable_voxel_count": int(getattr(signal_stats, "touchable_voxel_count", 0)), "active_voxel_count": int(signal_stats.active_voxel_count)},
            "slat_sampler_params": slat_params,
            "checkpoint_missing_keys": getattr(self, "checkpoint_missing_keys", []),
            "checkpoint_unexpected_keys": getattr(self, "checkpoint_unexpected_keys", []),
            "warning": warning,
        })
        return ArborResult(output_dir=output_dir, mesh_path=mesh_path, sparse_structure_path=ss_path, info_path=info_path, empty=mesh_path is None, runtime_s=float(time.perf_counter() - t0), warnings=(warning,) if warning else ())


def _paths(values: Sequence[str] | None) -> tuple[Path, ...]:
    return tuple(Path(v).expanduser().resolve() for v in (values or []))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Arbor text + geometry constrained 3D inference.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--hull", action="append", required=True)
    parser.add_argument("--avoidance", action="append", default=[])
    parser.add_argument("--touch", action="append", default=[])
    parser.add_argument("--source-mesh", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg-text-strength", type=float, default=3.0)
    parser.add_argument("--cfg-geo-strength", type=float, default=1.5)
    parser.add_argument("--cfg-cross-strength", type=float, default=0.0)
    parser.add_argument("--occ-threshold", type=float, default=0.0)
    parser.add_argument("--slat-steps", type=int, default=0)
    parser.add_argument("--slat-cfg-strength", type=float, default=-1.0)
    parser.add_argument("--model-repo", default=DEFAULT_MODEL_REPO)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--config", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-download", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    constraints = ConstraintSet(_paths(args.hull), _paths(args.avoidance), _paths(args.touch), Path(args.source_mesh).expanduser().resolve() if args.source_mesh else None)
    pipeline = ArborPipeline(model_dir=args.model_dir, model_repo=args.model_repo, checkpoint=args.checkpoint or None, config=args.config or None, device=args.device, download=not args.no_download)
    result = pipeline.run(prompt=args.prompt, constraints=constraints, output_dir=args.output_dir, seed=args.seed, steps=args.steps, cfg_text_strength=args.cfg_text_strength, cfg_geo_strength=args.cfg_geo_strength, cfg_cross_strength=args.cfg_cross_strength, occ_threshold=args.occ_threshold, slat_steps=args.slat_steps if args.slat_steps > 0 else None, slat_cfg_strength=args.slat_cfg_strength if args.slat_cfg_strength >= 0 else None)
    print(f"output_dir={result.output_dir}")
    print(f"mesh={result.mesh_path or ''}")
    print(f"sparse_structure={result.sparse_structure_path}")
    print(f"info={result.info_path}")
    print("status=empty" if result.empty else "status=success")
    return 2 if result.empty else 0


if __name__ == "__main__":
    raise SystemExit(main())
