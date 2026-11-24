"""Arbor inference: text + geometry constrained 3D generation.

Two stages, as in TRELLIS:
1. Sparse structure (16^3 latent -> 64^3 occupancy) from the Arbor flow model, conditioned on the
   prompt and on constraint tokens (TRELLIS.2 shape + signal latents of the constraint meshes,
   optional part labels).
2. Structured latent (SLAT) from the TRELLIS-text-xlarge SLAT flow on that occupancy, decoded to a
   mesh by the Arbor hull decoder (TRELLIS mesh decoder + geometry adapter that reads the same
   constraint tokens) and to Gaussians by the stock TRELLIS decoder for the texture bake.
"""

from __future__ import annotations

import json
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_MODEL_REPO = "StabilityLabs/arbor"
PIPELINE_CONFIG_NAME = "pipeline.json"
_REPO_ROOT = Path(__file__).resolve().parents[1]

# GLB files are y-up; Arbor/TRELLIS meshes are z-up.
_ZUP_TO_YUP = np.asarray(
    [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    dtype=np.float64,
)


# ----------------------------------------------------------------------------------------------
# Public inputs and outputs
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PartLabel:
    """A text label for a region of the hull, e.g. ``PartLabel("seat.ply", "seat")``.

    Constraint tokens that fall inside ``mesh`` get the label's CLIP embedding. The mesh only
    marks the region; its geometry is not added to the constraint.
    """

    mesh: Path
    text: str


@dataclass(frozen=True)
class ConstraintSet:
    """Constraint meshes in the object frame (z-up, object inside [-0.5, 0.5]^3).

    hull:      surfaces the object should cover (at least one).
    avoidance: volumes the object must stay out of.
    touch:     patches the object should reach (contact points).
    labels:    optional part labels for regions of the hull (the first 3 are used; on overlap the
               earlier label wins).
    """

    hull: tuple[Path, ...]
    avoidance: tuple[Path, ...] = ()
    touch: tuple[Path, ...] = ()
    labels: tuple[PartLabel, ...] = ()

    def __post_init__(self) -> None:
        for name in ("hull", "avoidance", "touch"):
            object.__setattr__(self, name, tuple(Path(p).expanduser() for p in getattr(self, name)))
        object.__setattr__(self, "labels", tuple(PartLabel(Path(l.mesh).expanduser(), str(l.text)) for l in self.labels))
        if not self.hull:
            raise ValueError("Arbor needs at least one hull mesh.")


@dataclass(frozen=True)
class ArborResult:
    output_dir: Path
    mesh_path: Path | None
    glb_path: Path | None
    sparse_structure_path: Path
    info_path: Path
    runtime_s: float
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def empty(self) -> bool:
        return self.mesh_path is None


# ----------------------------------------------------------------------------------------------
# Mesh helpers (open3d)
# ----------------------------------------------------------------------------------------------


def _clean_mesh(mesh):
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    return mesh


def _merge_meshes(meshes):
    """Concatenate meshes without welding or cleaning (the constraint encoder sees them as is)."""
    import open3d as o3d

    verts, faces, offset = [], [], 0
    for mesh in meshes:
        v, f = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
        if v.size == 0 or f.size == 0:
            continue
        verts.append(v)
        faces.append(f + offset)
        offset += len(v)
    merged = o3d.geometry.TriangleMesh()
    if verts:
        merged.vertices = o3d.utility.Vector3dVector(np.concatenate(verts, axis=0))
        merged.triangles = o3d.utility.Vector3iVector(np.concatenate(faces, axis=0))
    return merged


def _read_mesh(path: Path, what: str):
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(path))
    if not mesh.has_vertices() or not mesh.has_triangles():
        raise ValueError(f"{what} mesh is empty or unreadable: {path}")
    return mesh


def _to_o3d_mesh(mesh: Any):
    import open3d as o3d
    import torch

    out = o3d.geometry.TriangleMesh()
    vertices, faces = getattr(mesh, "vertices", None), getattr(mesh, "faces", None)
    if vertices is None or faces is None:
        return out
    v = vertices.detach().float().cpu().numpy() if torch.is_tensor(vertices) else np.asarray(vertices)
    f = faces.detach().cpu().numpy() if torch.is_tensor(faces) else np.asarray(faces)
    out.vertices = o3d.utility.Vector3dVector(np.asarray(v, dtype=np.float64))
    out.triangles = o3d.utility.Vector3iVector(np.asarray(f, dtype=np.int32))
    return _clean_mesh(out)


def _voxel_coords_in_unit_cube(mesh, resolution: int):
    """Surface voxels of a mesh on a ``resolution``^3 grid over [-0.5, 0.5]^3, as [N, 3] int32."""
    import open3d as o3d
    import torch

    grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        mesh, voxel_size=1.0 / float(resolution), min_bound=(-0.5, -0.5, -0.5), max_bound=(0.5, 0.5, 0.5)
    )
    voxels = grid.get_voxels()
    if not voxels:
        return torch.zeros((0, 3), dtype=torch.int32)
    idx = np.clip(np.asarray([v.grid_index for v in voxels], dtype=np.int64), 0, resolution - 1)
    return torch.as_tensor(idx, dtype=torch.int32)


# ----------------------------------------------------------------------------------------------
# Config / weights
# ----------------------------------------------------------------------------------------------


def _read_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def _resolve_model_ref(root: Path, ref: str) -> str:
    """``ckpts/x`` relative to the Arbor model folder, or an ``org/repo/path`` TRELLIS-style id."""
    local = root / ref
    if Path(f"{local}.json").exists() and Path(f"{local}.safetensors").exists():
        return str(local)
    return ref


class ArborPipeline:
    """Load once, then call :meth:`run` per prompt and constraint set.

    ``model`` is a Hugging Face repo id or a local folder that contains ``pipeline.json`` and
    ``ckpts/``. The frozen parts (TRELLIS-text-xlarge, TRELLIS.2 encoders, CLIP) are downloaded
    from their own repositories on first use.
    """

    def __init__(self, model: str | Path = DEFAULT_MODEL_REPO, *, device: str = "cuda") -> None:
        self.model = str(model)
        self.device_arg = device
        self._loaded = False

    # -- loading ---------------------------------------------------------------------------

    def _model_root(self) -> Path:
        local = Path(self.model).expanduser()
        if (local / PIPELINE_CONFIG_NAME).exists():
            return local.resolve()
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo_id=self.model, allow_patterns=[PIPELINE_CONFIG_NAME, "ckpts/*"]))

    def load(self) -> "ArborPipeline":
        if self._loaded:
            return self
        import torch
        from transformers import AutoTokenizer, CLIPTextModel

        if str(_REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(_REPO_ROOT))
        from trellis import models
        from trellis.pipelines import TrellisTextTo3DPipeline, samplers

        self.torch = torch
        self.root = self._model_root()
        self.cfg = _read_json(self.root / PIPELINE_CONFIG_NAME)["args"]
        self.device = torch.device(self.device_arg)
        if self.device.type != "cuda":
            raise RuntimeError("Arbor needs a CUDA GPU.")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        refs = self.cfg["models"]
        self.ss_flow = models.from_pretrained(_resolve_model_ref(self.root, refs["ss_flow"])).to(self.device).eval()
        self.ss_decoder = models.from_pretrained(_resolve_model_ref(self.root, refs["ss_decoder"])).to(self.device).eval()
        self.hull_decoder = models.from_pretrained(_resolve_model_ref(self.root, refs["hull_decoder"])).to(self.device).eval()

        text_model = self.cfg["text_cond_model"]
        self.tokenizer = AutoTokenizer.from_pretrained(text_model)
        self.text_model = CLIPTextModel.from_pretrained(text_model).to(self.device).eval()
        self.null_cond = self._encode_text([""])
        self.ss_sampler = samplers.FlowEulerGuidanceIntervalSampler(sigma_min=float(self.cfg["ss_sampler"].get("sigma_min", 1e-5)))

        # SLAT stage: stock TRELLIS-text-xlarge flow + stock Gaussian decoder (texture bake). Only the
        # parts Arbor uses are loaded (not the stock structure model or the radiance-field decoder).
        from huggingface_hub import snapshot_download

        slat_root = Path(snapshot_download(repo_id=self.cfg["slat_pipeline"], allow_patterns=["pipeline.json", "ckpts/slat_*"]))
        slat_args = _read_json(slat_root / "pipeline.json")["args"]
        slat_refs = slat_args["models"]
        spec = slat_args["slat_sampler"]
        self.slat_pipeline = TrellisTextTo3DPipeline(
            models={
                "slat_flow_model": models.from_pretrained(_resolve_model_ref(slat_root, slat_refs["slat_flow_model"])),
                "slat_decoder_gs": models.from_pretrained(_resolve_model_ref(slat_root, slat_refs["slat_decoder_gs"])),
            },
            sparse_structure_sampler=None,
            slat_sampler=getattr(samplers, spec["name"])(**spec.get("args", {})),
            slat_normalization=slat_args["slat_normalization"],
            text_cond_model=slat_args["text_cond_model"],
        )
        self.slat_pipeline.slat_sampler_params = dict(spec.get("params", {}))
        self.slat_pipeline.sparse_structure_sampler_params = {}
        self.slat_pipeline.to(self.device)
        self._loaded = True
        return self

    # -- conditioning ----------------------------------------------------------------------

    def _encode_text(self, prompts: Sequence[str]):
        with self.torch.no_grad():
            enc = self.tokenizer(list(prompts), max_length=77, padding="max_length", truncation=True, return_tensors="pt")
            return self.text_model(input_ids=enc["input_ids"].to(self.device)).last_hidden_state

    def _encode_text_pooled(self, texts: Sequence[str]):
        with self.torch.no_grad():
            enc = self.tokenizer(list(texts), max_length=77, padding="max_length", truncation=True, return_tensors="pt")
            out = self.text_model(input_ids=enc["input_ids"].to(self.device))
            pooled = getattr(out, "pooler_output", None)
            return pooled if pooled is not None else out.last_hidden_state[:, 0]

    def _constraint_latents(self, constraints: ConstraintSet):
        """TRELLIS.2 shape and signal latents of all constraint meshes (frozen encoders)."""
        from trellis.utils.constraint_signal_builder import build_constraint_signal_attrs_for_ovoxel
        from trellis.utils.trellis2_local import encode_constraint_mesh_local, encode_signal_ovoxel_batch_local

        ccfg = self.cfg["constraints"]
        components = []
        for tag, paths in (("hull", constraints.hull), ("avoidance", constraints.avoidance), ("touchable", constraints.touch)):
            for i, path in enumerate(paths):
                components.append({"name": f"{tag}_{i}", "tag": tag, "mesh": _read_mesh(path, tag), "aux": {}})
        merged = _merge_meshes([c["mesh"] for c in components])
        geometry = {"mesh": merged, "source_mesh": merged, "components": components, "aux": {}}

        verts = self.torch.from_numpy(np.asarray(merged.vertices, dtype=np.float32))
        faces = self.torch.from_numpy(np.asarray(merged.triangles, dtype=np.int64))
        resolution, encoder = int(ccfg["latent_resolution"]), self.cfg["trellis2_model"]
        shape_feats, shape_coords, ovx = encode_constraint_mesh_local(
            verts, faces, resolution=resolution, device=str(self.device), model_name=encoder, return_timing=False
        )
        signal_attrs, signal_stats = build_constraint_signal_attrs_for_ovoxel(
            voxel_indices=ovx["voxel_indices"], geometry_constraint=geometry, resolution=resolution
        )
        signal_feats, signal_coords = encode_signal_ovoxel_batch_local(
            voxel_indices_list=[ovx["voxel_indices"]], signal_attrs_list=[signal_attrs],
            device=str(self.device), model_name=encoder, return_timing=False,
        )
        stats = {
            "hull_voxels": int(signal_stats.hull_voxel_count),
            "avoidance_voxels": int(signal_stats.avoidance_voxel_count),
            "touch_voxels": int(getattr(signal_stats, "touchable_voxel_count", 0)),
        }
        return shape_feats, shape_coords, signal_feats[0], signal_coords[0], stats

    def _geo_tokens(self, shape_feats, shape_coords, signal_feats, signal_coords, grid_size: int):
        """Router token pack: one token per shape-latent voxel, [shape | signal] features."""
        from trellis.utils.constraint_signal_builder import align_features_by_coords

        torch = self.torch
        signal_aligned, match = align_features_by_coords(
            target_coords=shape_coords, source_coords=signal_coords, source_feats=signal_feats, default_value=0.0
        )
        feats = torch.cat([shape_feats, signal_aligned], dim=-1).to(self.device, dtype=torch.float32)
        n = int(feats.shape[0])
        if n == 0:
            raise RuntimeError("The constraint meshes produced no tokens (are they inside [-0.5, 0.5]^3?).")
        coords = shape_coords[:, 1:]
        match_ratio = float(match.float().mean().item())
        return {
            "flat_feats": feats,
            "flat_coords": coords.to(self.device, dtype=torch.long),
            "flat_pos": ((coords.float() + 0.5) / float(grid_size) - 0.5).to(self.device, dtype=torch.float32),
            "flat_batch_index": torch.zeros(n, dtype=torch.long, device=self.device),
            "counts": torch.tensor([n], dtype=torch.long, device=self.device),
            "pos_scale": torch.tensor([float(grid_size)], dtype=torch.float32, device=self.device),
            "raw_count": torch.tensor(float(n), dtype=torch.float32, device=self.device),
            "truncated_count": torch.tensor(0.0, dtype=torch.float32, device=self.device),
            "signal_match_ratio": torch.tensor(match_ratio, dtype=torch.float32, device=self.device),
        }, {"tokens": n, "signal_match_ratio": match_ratio}

    def _label_tokens(self, labels: Sequence[PartLabel], shape_coords):
        """Part-label conditioning: CLIP embedding per label + a label slot per constraint token."""
        torch = self.torch
        ccfg = self.cfg["constraints"]
        max_labels = int(ccfg["max_part_labels"])
        # Labels are used in the given order and the first label wins where regions overlap. Training
        # ordered them by labeller confidence, then text; the benchmark files store them in that order.
        chosen = list(labels)[:max_labels]
        if not chosen:
            return None, []
        resolution, down = int(ccfg["latent_resolution"]), int(ccfg["latent_downsample"])
        token_coords = shape_coords[:, 1:].long().cpu()
        grid = max(resolution // down, int(token_coords.max().item()) + 1)
        token_keys = token_coords[:, 0] * grid * grid + token_coords[:, 1] * grid + token_coords[:, 2]
        slots = torch.full((token_coords.shape[0],), -1, dtype=torch.long)
        for slot, label in enumerate(chosen):
            vox = _voxel_coords_in_unit_cube(_clean_mesh(_read_mesh(label.mesh, "label")), resolution)
            if vox.numel() == 0:
                continue
            buckets = torch.unique(vox.long() // down, dim=0)
            keys = buckets[:, 0] * grid * grid + buckets[:, 1] * grid + buckets[:, 2]
            slots[(slots < 0) & torch.isin(token_keys, keys)] = slot
        slots = slots.to(self.device)
        texts = [l.text for l in chosen]
        return {
            "label_texts": [texts],
            "label_confidences": [[1.0] * len(texts)],
            "label_embeddings": self._encode_text_pooled(texts).unsqueeze(0),
            "flat_token_label_slot": slots,
            "token_label_slot": slots.unsqueeze(0),
        }, texts

    # -- generation ------------------------------------------------------------------------

    def run(
        self,
        *,
        prompt: str,
        constraints: ConstraintSet,
        output_dir: str | Path,
        seed: int = 0,
        texture: bool = True,
        token_grid: str = "extent",
    ) -> ArborResult:
        """Generate one object.

        token_grid: how constraint-token positions are normalised. ``"extent"`` (default) divides by
        the constraint's own extent on the 32^3 token grid (max coordinate + 1), which is what produced
        the paper numbers; ``"fixed"`` divides by 32, which is what the training data used.
        """
        self.load()
        torch = self.torch
        t0 = time.perf_counter()
        out = Path(output_dir).expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        warnings: list[str] = []

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        shape_feats, shape_coords, signal_feats, signal_coords, signal_stats = self._constraint_latents(constraints)
        fixed_grid = int(self.cfg["constraints"]["latent_resolution"]) // int(self.cfg["constraints"]["latent_downsample"])
        if token_grid == "extent":
            ss_grid = int(shape_coords[:, 1:].max().item()) + 1
        elif token_grid == "fixed":
            ss_grid = fixed_grid
        else:
            raise ValueError(f"token_grid must be 'extent' or 'fixed', got {token_grid!r}")
        ss_tokens, token_stats = self._geo_tokens(shape_feats, shape_coords, signal_feats, signal_coords, ss_grid)
        label_tokens, used_labels = self._label_tokens(constraints.labels, shape_coords)
        if len(constraints.labels) > len(used_labels):
            warnings.append(f"Only {len(used_labels)} of {len(constraints.labels)} part labels are used (model limit).")

        # Stage 1: sparse structure.
        s = self.cfg["ss_sampler"]
        with torch.no_grad():
            cond = self._encode_text([prompt])
            res = int(self.ss_flow.resolution)
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))
            noise = torch.randn((1, int(self.ss_flow.in_channels), res, res, res), device=self.device, dtype=torch.float32, generator=gen)
            latent = self.ss_sampler.sample(
                self.ss_flow, noise=noise, cond=cond, neg_cond=self.null_cond,
                steps=int(s["steps"]), cfg_strength=float(s["cfg_strength"]), cfg_interval=tuple(s["cfg_interval"]),
                rescale_t=float(s["rescale_t"]), geo_tokens=ss_tokens, geo_token_semantics=label_tokens, verbose=False,
            ).samples
            occupancy = self.ss_decoder(latent)[0, 0] > 0
        ss_path = out / "ss_surface.npz"
        np.savez_compressed(ss_path, surface=occupancy.cpu().numpy().astype(np.uint8))

        mesh_path = glb_path = None
        if not bool(occupancy.any()):
            warnings.append("The sparse structure is empty; no mesh was decoded.")
        else:
            # Stage 2: SLAT on the occupancy. Coords must be contiguous int32 rows, as TRELLIS makes them.
            coords = torch.argwhere(occupancy[None, None])[:, [0, 2, 3, 4]].int().contiguous()
            with torch.no_grad():
                slat_cond = self.slat_pipeline.get_cond([prompt])
                torch.manual_seed(int(seed))
                torch.cuda.manual_seed_all(int(seed))
                slat = self.slat_pipeline.sample_slat(slat_cond, coords, sampler_params={})
                dec_tokens, _ = self._geo_tokens(shape_feats, shape_coords, signal_feats, signal_coords, fixed_grid)
                hull_mesh = self.hull_decoder(slat, geo_tokens=dec_tokens)[0]
            mesh = _to_o3d_mesh(hull_mesh)
            if mesh.has_triangles():
                import open3d as o3d

                mesh_path = out / "mesh.ply"
                o3d.io.write_triangle_mesh(str(mesh_path), mesh)
                if texture:
                    glb_path = self._export_glb(slat, hull_mesh, out / "mesh.glb", warnings)
            else:
                warnings.append("The decoder returned an empty mesh.")

        info = {
            "prompt": prompt,
            "seed": int(seed),
            "model": self.model,
            "constraints": {
                "hull": [str(p) for p in constraints.hull],
                "avoidance": [str(p) for p in constraints.avoidance],
                "touch": [str(p) for p in constraints.touch],
                "labels": used_labels,
            },
            "token_grid": token_grid,
            "tokens": token_stats,
            "signal": signal_stats,
            "ss_sampler": s,
            "ss_voxels": int(occupancy.sum().item()),
            "runtime_s": round(time.perf_counter() - t0, 2),
            "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated(self.device) / 1024**3, 2),
            "warnings": warnings,
        }
        info_path = out / "generation_info.json"
        _write_json(info_path, info)
        return ArborResult(out, mesh_path, glb_path, ss_path, info_path, float(time.perf_counter() - t0), tuple(warnings))

    def _export_glb(self, slat, hull_mesh, path: Path, warnings: list[str]) -> Path | None:
        """Bake the stock TRELLIS Gaussians onto the hull-decoder mesh and save a y-up GLB."""
        from trellis.utils import postprocessing_utils

        try:
            with self.torch.no_grad():
                gaussian = self.slat_pipeline.decode_slat(slat, formats=["gaussian"])["gaussian"][0]
            glb = postprocessing_utils.to_glb(gaussian, hull_mesh, simplify=0.95, texture_size=1024, verbose=False)
            glb.apply_transform(_ZUP_TO_YUP)
            glb.export(path)
            return path
        except Exception as exc:  # the untextured mesh.ply is still written
            warnings.append(f"Texture bake failed, only mesh.ply was written: {exc}")
            return None
