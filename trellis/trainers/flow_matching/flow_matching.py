from typing import *

import copy
import hashlib
import inspect
import os
import math

import numpy as np
import torch
import torch.nn.functional as F
from easydict import EasyDict as edict
from torch.utils.data import DataLoader, Subset

from ..basic import BasicTrainer
from ...metrics import (
    CORE_AVOIDANCE_METRICS,
    CORE_CONSTRAINT_METRICS,
    CORE_TOUCHABLE_METRICS,
    GAIN_CONSTRAINT_METRICS,
    GAIN_TOUCHABLE_METRICS,
    REDUCTION_AVOIDANCE_METRICS,
    REDUCTION_TOUCHABLE_METRICS,
)
from ...pipelines import samplers
from ...utils.data_utils import recursive_to_device
from ...utils.general_utils import dict_reduce
from .mixins.classifier_free_guidance import ClassifierFreeGuidanceMixin
from .mixins.text_conditioned import TextConditionedMixin


def _has_geo_conditioning(model_kwargs: Dict[str, Any]) -> bool:
    return model_kwargs.get("geo_tokens") is not None


def _clear_geo_conditioning(model_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    cleared = dict(model_kwargs)
    cleared["geo_tokens"] = None
    if "geo_token_semantics" in cleared:
        cleared["geo_token_semantics"] = None
    return cleared


class FlowMatchingTrainer(BasicTrainer):
    """Trainer for diffusion models with flow matching objective."""

    def __init__(
        self,
        *args,
        t_schedule: dict = {
            "name": "logitNormal",
            "args": {
                "mean": 0.0,
                "std": 1.0,
            },
        },
        sigma_min: float = 1e-5,
        snapshot_sampling_steps: int = 50,
        snapshot_cfg_strength: float = 3.0,
        snapshot_cfg_interval: Sequence[float] = (0.0, 1.0),
        snapshot_rescale_t: float = 1.0,
        snapshot_metric_root_counts: Optional[Dict[str, int]] = None,
        snapshot_fixed_rank_instances: Optional[Dict[Union[str, int], Sequence[Dict[str, str]]]] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.t_schedule = t_schedule
        self.sigma_min = sigma_min
        # Snapshot sampling only (visualisation and snapshot metrics); not part of the
        # training objective. Guidance is the two-branch TRELLIS CFG, see docs/training.md.
        self.snapshot_sampling_steps = int(snapshot_sampling_steps)
        self.snapshot_cfg_strength = float(snapshot_cfg_strength)
        self.snapshot_cfg_interval = tuple(float(v) for v in snapshot_cfg_interval)
        self.snapshot_rescale_t = float(snapshot_rescale_t)
        self.snapshot_metric_root_counts = (
            {
                str(name).lower(): int(count)
                for name, count in snapshot_metric_root_counts.items()
                if int(count) > 0
            }
            if snapshot_metric_root_counts is not None
            else None
        )
        self.snapshot_fixed_rank_instances = (
            {
                int(rank): tuple(
                    {
                        "root_basename": str(spec.get("root_basename", spec.get("root", ""))).lower(),
                        "instance": str(spec["instance"]),
                    }
                    for spec in specs
                    if spec is not None and spec.get("instance") is not None
                )
                for rank, specs in snapshot_fixed_rank_instances.items()
            }
            if snapshot_fixed_rank_instances is not None
            else None
        )

    def diffuse(self, x_0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Sample from q(x_t | x_0)."""
        if noise is None:
            noise = torch.randn_like(x_0)
        assert noise.shape == x_0.shape, "noise must have same shape as x_0"

        t = t.view(-1, *[1 for _ in range(len(x_0.shape) - 1)])
        x_t = (1 - t) * x_0 + (self.sigma_min + (1 - self.sigma_min) * t) * noise
        return x_t

    def reverse_diffuse(self, x_t: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Get x_0 from noisy sample x_t under timestep t."""
        assert noise.shape == x_t.shape, "noise must have same shape as x_t"
        t = t.view(-1, *[1 for _ in range(len(x_t.shape) - 1)])
        x_0 = (x_t - (self.sigma_min + (1 - self.sigma_min) * t) * noise) / (1 - t)
        return x_0

    def get_v(self, x_0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Compute velocity target for flow matching."""
        return (1 - self.sigma_min) * noise - x_0

    def get_cond(self, cond, **kwargs):
        return cond

    def get_inference_cond(self, cond, **kwargs):
        return {"cond": cond, **kwargs}

    def _filter_model_kwargs(self, model, kwargs: Dict) -> Dict:
        """Keep only kwargs accepted by model.forward.

        Handles wrapped models (DDP/EMA wrappers) by inspecting the underlying module.
        """
        if not hasattr(self, "_model_forward_keys_cache"):
            self._model_forward_keys_cache = {}

        target_model = model.module if hasattr(model, "module") else model
        cache_key = id(target_model)
        if cache_key not in self._model_forward_keys_cache:
            signature = inspect.signature(target_model.forward)

            # Elastic wrappers expose a generic forward(*args, **kwargs). Walk the MRO
            # to find the first concrete model forward that declares named kwargs.
            params = signature.parameters
            only_varargs = True
            for param in params.values():
                if param.name == "self":
                    continue
                if param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                    only_varargs = False
                    break

            if only_varargs:
                for cls in target_model.__class__.mro():
                    forward = cls.__dict__.get("forward")
                    if forward is None:
                        continue
                    signature = inspect.signature(forward)
                    params = signature.parameters
                    explicit = [
                        param
                        for param in params.values()
                        if param.name != "self"
                        and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                    ]
                    if len(explicit) > 0:
                        break

            keys = {k for k in params.keys() if k not in {"self", "x", "t", "cond"}}
            self._model_forward_keys_cache[cache_key] = keys

        allowed = self._model_forward_keys_cache[cache_key]
        return {k: v for k, v in kwargs.items() if k in allowed}

    def get_sampler(self, **kwargs) -> samplers.FlowEulerSampler:
        return samplers.FlowEulerSampler(self.sigma_min)

    def vis_cond(self, **kwargs):
        visuals = {}
        if "constraint_surface" in kwargs and hasattr(self.dataset, "visualize_constraint_surface_grid"):
            try:
                vis = self.dataset.visualize_constraint_surface_grid(kwargs["constraint_surface"])
                visuals["constraint_voxel"] = {
                    "value": vis,
                    "type": "image",
                }
            except Exception as exc:
                print(f"[SNAPSHOT] Failed to visualize constraint surface: {exc}")
        return visuals

    def sample_t(self, batch_size: int) -> torch.Tensor:
        if self.t_schedule["name"] == "uniform":
            return torch.rand(batch_size)
        if self.t_schedule["name"] == "logitNormal":
            mean = self.t_schedule["args"]["mean"]
            std = self.t_schedule["args"]["std"]
            return torch.sigmoid(torch.randn(batch_size) * std + mean)
        raise ValueError(f"Unknown t_schedule: {self.t_schedule[name]}")

    def training_losses(self, x_0: torch.Tensor, cond=None, **kwargs) -> Tuple[Dict, Dict]:
        noise = torch.randn_like(x_0)
        t = self.sample_t(x_0.shape[0]).to(x_0.device).float()
        x_t = self.diffuse(x_0, t, noise=noise)
        cond_pack = self.get_cond(cond, **kwargs)
        extra_model_kwargs = {}
        if isinstance(cond_pack, tuple):
            cond, extra_model_kwargs = cond_pack
        else:
            cond = cond_pack
        model_kwargs_raw = dict(kwargs)
        model_kwargs_raw.update(extra_model_kwargs)
        model_kwargs = self._filter_model_kwargs(self.training_models["denoiser"], model_kwargs_raw)

        pred = self.training_models["denoiser"](x_t, t * 1000, cond, **model_kwargs)
        assert pred.shape == noise.shape == x_0.shape
        target = self.get_v(x_0, noise, t)

        terms = edict()
        terms["mse"] = F.mse_loss(pred, target)
        terms["loss"] = terms["mse"]
        status = {}

        mse_per_instance = np.array([F.mse_loss(pred[i], target[i]).item() for i in range(x_0.shape[0])])
        time_bin = np.digitize(t.cpu().numpy(), np.linspace(0, 1, 11)) - 1
        for i in range(10):
            if (time_bin == i).sum() != 0:
                terms[f"bin_{i}"] = {"mse": mse_per_instance[time_bin == i].mean()}

        return terms, status

    @staticmethod
    def _slice_batch(obj, n):
        if isinstance(obj, torch.Tensor):
            return obj[:n]
        if isinstance(obj, dict):
            return {k: FlowMatchingTrainer._slice_batch(v, n) for k, v in obj.items()}
        if isinstance(obj, list):
            return obj[:n]
        if isinstance(obj, tuple):
            return obj[:n]
        return obj

    @staticmethod
    def _merge_visual_packs(visual_packs: List[Dict[str, torch.Tensor]]) -> Dict[str, Dict[str, torch.Tensor]]:
        merged = {}
        for vp in visual_packs:
            for key, value in vp.items():
                merged.setdefault(key, []).append(value)
        return {
            key: {
                "value": torch.cat(value_list, dim=0),
                "type": "image",
            }
            for key, value_list in merged.items()
        }

    @staticmethod
    def _slice_image_payloads(payloads: Dict[str, Dict], max_items: int) -> Dict[str, Dict]:
        for key, value in payloads.items():
            if value.get("type") == "image" and isinstance(value.get("value"), torch.Tensor):
                value["value"] = value["value"][:max_items]
        return payloads

    def _collect_constraint_eval(
        self,
        data: Dict,
        sample_batch: torch.Tensor,
        no_geo_batch: Optional[torch.Tensor],
        collect_visuals: bool = True,
    ) -> Tuple[Optional[Dict], Optional[Dict], Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        metrics_geo = None
        metrics_nogeo = None
        visuals_geo: Dict[str, torch.Tensor] = {}
        visuals_nogeo: Dict[str, torch.Tensor] = {}
        visuals_gt: Dict[str, torch.Tensor] = {}

        if "constraint_surface" not in data:
            return metrics_geo, metrics_nogeo, visuals_geo, visuals_nogeo, visuals_gt

        if hasattr(self.dataset, "decode_latent"):
            decoded_gt = self.dataset.decode_latent(data["x_0"], batch_size=4)
            gt_surface = decoded_gt[:, 0] > 0
            if collect_visuals and hasattr(self.dataset, "visualize_constraint_surface_grid"):
                visuals_gt["gt_voxel"] = self.dataset.visualize_constraint_surface_grid(
                    gt_surface,
                    image_size=256,
                )
        else:
            gt_surface = None

        if collect_visuals and hasattr(self.dataset, "evaluate_constraint_following_with_visuals"):
            eval_geo = self.dataset.evaluate_constraint_following_with_visuals(
                sample_batch,
                data["constraint_surface"],
                gt_surface=gt_surface,
                avoidance_volume=data.get("constraint_avoidance_volume"),
                touchable_surface=data.get("constraint_touchable_surface"),
                touchable_forbidden_volume=data.get("constraint_touchable_forbidden_volume"),
            )
            if eval_geo.get("metrics"):
                metrics_geo = eval_geo["metrics"]
            if eval_geo.get("visuals"):
                if "constraint_surface_pred64" in eval_geo["visuals"]:
                    visuals_geo["pred_geo_voxel"] = eval_geo["visuals"]["constraint_surface_pred64"]
                if "constraint_surface_overlap64" in eval_geo["visuals"]:
                    visuals_geo["pred_geo_overlap_voxel"] = eval_geo["visuals"]["constraint_surface_overlap64"]
                if "avoidance_volume_violation64" in eval_geo["visuals"]:
                    visuals_geo["pred_geo_avoidance_violation_voxel"] = eval_geo["visuals"]["avoidance_volume_violation64"]

            if no_geo_batch is not None:
                eval_nogeo = self.dataset.evaluate_constraint_following_with_visuals(
                    no_geo_batch,
                    data["constraint_surface"],
                    gt_surface=gt_surface,
                    avoidance_volume=data.get("constraint_avoidance_volume"),
                    touchable_surface=data.get("constraint_touchable_surface"),
                    touchable_forbidden_volume=data.get("constraint_touchable_forbidden_volume"),
                )
                if eval_nogeo.get("metrics"):
                    metrics_nogeo = eval_nogeo["metrics"]
                if eval_nogeo.get("visuals"):
                    if "constraint_surface_pred64" in eval_nogeo["visuals"]:
                        visuals_nogeo["pred_nogeo_voxel"] = eval_nogeo["visuals"]["constraint_surface_pred64"]
                    if "constraint_surface_overlap64" in eval_nogeo["visuals"]:
                        visuals_nogeo["pred_nogeo_overlap_voxel"] = eval_nogeo["visuals"]["constraint_surface_overlap64"]
                    if "avoidance_volume_violation64" in eval_nogeo["visuals"]:
                        visuals_nogeo["pred_nogeo_avoidance_violation_voxel"] = eval_nogeo["visuals"]["avoidance_volume_violation64"]

        elif hasattr(self.dataset, "evaluate_constraint_following"):
            metrics_geo = self.dataset.evaluate_constraint_following(
                sample_batch,
                data["constraint_surface"],
                gt_surface=gt_surface,
                avoidance_volume=data.get("constraint_avoidance_volume"),
                touchable_surface=data.get("constraint_touchable_surface"),
                touchable_forbidden_volume=data.get("constraint_touchable_forbidden_volume"),
            )
            if no_geo_batch is not None:
                metrics_nogeo = self.dataset.evaluate_constraint_following(
                    no_geo_batch,
                    data["constraint_surface"],
                    gt_surface=gt_surface,
                    avoidance_volume=data.get("constraint_avoidance_volume"),
                    touchable_surface=data.get("constraint_touchable_surface"),
                    touchable_forbidden_volume=data.get("constraint_touchable_forbidden_volume"),
                )

        elif hasattr(self.dataset, "evaluate_constraint_following_with_visuals"):
            eval_geo = self.dataset.evaluate_constraint_following_with_visuals(
                sample_batch,
                data["constraint_surface"],
                gt_surface=gt_surface,
                avoidance_volume=data.get("constraint_avoidance_volume"),
                touchable_surface=data.get("constraint_touchable_surface"),
                touchable_forbidden_volume=data.get("constraint_touchable_forbidden_volume"),
            )
            if eval_geo.get("metrics"):
                metrics_geo = eval_geo["metrics"]
            if no_geo_batch is not None:
                eval_nogeo = self.dataset.evaluate_constraint_following_with_visuals(
                    no_geo_batch,
                    data["constraint_surface"],
                    gt_surface=gt_surface,
                    avoidance_volume=data.get("constraint_avoidance_volume"),
                    touchable_surface=data.get("constraint_touchable_surface"),
                    touchable_forbidden_volume=data.get("constraint_touchable_forbidden_volume"),
                )
                if eval_nogeo.get("metrics"):
                    metrics_nogeo = eval_nogeo["metrics"]

        return metrics_geo, metrics_nogeo, visuals_geo, visuals_nogeo, visuals_gt

    @staticmethod
    def _setup_snapshot_indices(
        dataset_size: int,
        total_needed: int,
        replace: bool,
        fixed_eval: bool,
        fixed_seed: int,
        cache_key: Optional[Tuple[int, int, int]],
        cache_values: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, Optional[Tuple[int, int, int]]]:
        if fixed_eval:
            key = (dataset_size, total_needed, fixed_seed)
            if cache_key != key or cache_values is None:
                rng = np.random.default_rng(fixed_seed)
                sampled = rng.choice(dataset_size, size=total_needed, replace=replace)
                cache_values = np.asarray(sampled, dtype=np.int64)
                cache_key = key
            return cache_values, cache_key

        rng = np.random.default_rng()
        sampled = np.asarray(rng.choice(dataset_size, size=total_needed, replace=replace), dtype=np.int64)
        return sampled, cache_key

    @staticmethod
    def _root_seed(fixed_seed: int, root_basename: str) -> int:
        digest = hashlib.blake2b(
            f"{int(fixed_seed)}|{str(root_basename).lower()}".encode("utf-8"),
            digest_size=8,
        ).digest()
        return int.from_bytes(digest, "little") % (2**32)

    @staticmethod
    def _dataset_indices_by_root(snapshot_dataset) -> Dict[str, np.ndarray]:
        groups: Dict[str, List[int]] = {}
        for idx, (root, _instance) in enumerate(getattr(snapshot_dataset, "instances", [])):
            groups.setdefault(os.path.basename(root).lower(), []).append(int(idx))
        return {key: np.asarray(value, dtype=np.int64) for key, value in groups.items()}

    @staticmethod
    def _fixed_rank_indices_by_root(
        snapshot_dataset,
        *,
        fixed_specs: Sequence[Dict[str, str]],
    ) -> Dict[str, List[int]]:
        if not fixed_specs:
            return {}

        lookup: Dict[Tuple[str, str], int] = {}
        for idx, (root, instance) in enumerate(getattr(snapshot_dataset, "instances", [])):
            lookup[(os.path.basename(root).lower(), str(instance))] = int(idx)

        fixed_by_root: Dict[str, List[int]] = {}
        for spec in fixed_specs:
            root_basename = str(spec.get("root_basename", "")).lower()
            instance = str(spec.get("instance", ""))
            key = (root_basename, instance)
            if key not in lookup:
                raise RuntimeError(
                    f"Snapshot fixed instance not present in dataset: root='{root_basename}', instance='{instance}'"
                )
            fixed_by_root.setdefault(root_basename, []).append(lookup[key])
        return fixed_by_root

    def _setup_snapshot_rank_indices_balanced(
        self,
        snapshot_dataset,
        *,
        fixed_eval: bool,
        fixed_seed: int,
    ) -> np.ndarray:
        if not self.snapshot_metric_root_counts:
            raise RuntimeError("snapshot_metric_root_counts is not configured")

        root_groups = self._dataset_indices_by_root(snapshot_dataset)
        fixed_specs = ()
        if self.snapshot_fixed_rank_instances is not None:
            fixed_specs = self.snapshot_fixed_rank_instances.get(int(self.rank), ())
        fixed_by_root = self._fixed_rank_indices_by_root(snapshot_dataset, fixed_specs=fixed_specs)

        rank_indices: List[int] = []
        for root_basename, global_count in self.snapshot_metric_root_counts.items():
            if root_basename not in root_groups:
                raise RuntimeError(f"Snapshot root '{root_basename}' not present in dataset")
            root_indices = root_groups[root_basename]
            if root_indices.shape[0] == 0:
                raise RuntimeError(f"Snapshot root '{root_basename}' is empty")

            local_target = max(1, int(math.ceil(int(global_count) / int(self.world_size))))
            replace = root_indices.shape[0] < int(global_count)
            rng = (
                np.random.default_rng(self._root_seed(fixed_seed, root_basename))
                if fixed_eval
                else np.random.default_rng()
            )
            sampled_positions = rng.choice(root_indices.shape[0], size=int(global_count), replace=replace)
            sampled_root_indices = np.asarray(root_indices[sampled_positions], dtype=np.int64)

            root_rank_indices = sampled_root_indices[self.rank :: self.world_size]
            if root_rank_indices.shape[0] < local_target:
                if root_rank_indices.shape[0] == 0:
                    root_rank_indices = sampled_root_indices[:1]
                repeat = int(np.ceil(local_target / root_rank_indices.shape[0]))
                root_rank_indices = np.tile(root_rank_indices, repeat)
            root_rank_indices = root_rank_indices[:local_target]

            explicit = fixed_by_root.get(root_basename, [])
            if len(explicit) > local_target:
                raise RuntimeError(
                    f"Fixed snapshot instances for root '{root_basename}' exceed local target {local_target}"
                )
            if len(explicit) > 0:
                used = set(int(idx) for idx in explicit)
                existing = [int(idx) for idx in root_rank_indices.tolist() if int(idx) not in used]
                if len(existing) < (local_target - len(explicit)):
                    sampled_fill = [int(idx) for idx in sampled_root_indices.tolist() if int(idx) not in used]
                    for idx in sampled_fill:
                        if len(existing) >= (local_target - len(explicit)):
                            break
                        if idx not in existing:
                            existing.append(idx)
                root_rank_indices = np.asarray(explicit + existing[: (local_target - len(explicit))], dtype=np.int64)

            rank_indices.extend(int(idx) for idx in root_rank_indices.tolist())

        return np.asarray(rank_indices, dtype=np.int64)

    @torch.no_grad()
    def run_snapshot(self, num_samples: int, batch_size: int, verbose: bool = False) -> Dict:
        snapshot_dataset = copy.deepcopy(self.dataset)
        if hasattr(snapshot_dataset, "enable_snapshot_mesh_views"):
            # Mesh render snapshots are expensive; only rank 0 needs them for logging.
            snapshot_dataset.enable_snapshot_mesh_views = bool(self.is_master)
        if hasattr(snapshot_dataset, "constraint_seed") and getattr(self, "snapshot_constraint_seed", None) is not None:
            snapshot_dataset.constraint_seed = int(self.snapshot_constraint_seed)

        metric_num_samples = self.snapshot_metric_num_samples if self.snapshot_metric_num_samples is not None else num_samples
        # Treat snapshot_metric_num_samples as a GLOBAL target across all ranks.
        metric_num_samples = max(int(metric_num_samples), int(num_samples), 1)
        local_metric_num_samples = max(1, int(np.ceil(metric_num_samples / self.world_size)))

        dataset_size = len(snapshot_dataset)
        if dataset_size <= 0:
            raise RuntimeError('Snapshot dataset is empty.')

        total_needed = local_metric_num_samples * self.world_size
        replace = dataset_size < total_needed

        fixed_eval = bool(getattr(self, "snapshot_fixed_eval", True))
        fixed_seed = int(getattr(self, "snapshot_fixed_seed", 1234))
        fixed_noise = bool(getattr(self, "snapshot_fixed_noise", True))
        noise_seed = int(getattr(self, "snapshot_noise_seed", 1234))

        if self.snapshot_metric_root_counts:
            metric_num_samples = int(sum(self.snapshot_metric_root_counts.values()))
            local_metric_num_samples = int(
                sum(int(math.ceil(int(count) / int(self.world_size))) for count in self.snapshot_metric_root_counts.values())
            )
            rank_indices = self._setup_snapshot_rank_indices_balanced(
                snapshot_dataset,
                fixed_eval=fixed_eval,
                fixed_seed=fixed_seed,
            )
        else:
            global_indices, cache_key = self._setup_snapshot_indices(
                dataset_size=dataset_size,
                total_needed=total_needed,
                replace=replace,
                fixed_eval=fixed_eval,
                fixed_seed=fixed_seed,
                cache_key=getattr(self, "_snapshot_global_indices_cache_key", None),
                cache_values=getattr(self, "_snapshot_global_indices_cache", None),
            )
            self._snapshot_global_indices_cache = global_indices
            self._snapshot_global_indices_cache_key = cache_key

            rank_indices = global_indices[self.rank :: self.world_size]
            if rank_indices.shape[0] < local_metric_num_samples:
                if rank_indices.shape[0] == 0:
                    rank_indices = np.asarray([0], dtype=np.int64)
                repeat = int(np.ceil(local_metric_num_samples / rank_indices.shape[0]))
                rank_indices = np.tile(rank_indices, repeat)
            rank_indices = rank_indices[:local_metric_num_samples]

        snapshot_subset = Subset(snapshot_dataset, rank_indices.tolist())
        dataloader = DataLoader(
            snapshot_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=snapshot_dataset.collate_fn if hasattr(snapshot_dataset, "collate_fn") else None,
        )
        data_iterator = iter(dataloader)

        sampler = self.get_sampler()
        sample_geo_mesh = []
        sample_nogeo_mesh = []
        cond_vis = []
        snapshot_metrics_geo = []
        snapshot_metrics_nogeo = []
        snapshot_visuals_geo = []
        snapshot_visuals_nogeo = []
        snapshot_visuals_gt = []
        gt_mesh = []
        partsam = []
        partsam_semantic = []
        semantic_labels = []
        constraint = []
        constraint_decoded = []
        constraint_signal = []
        constraint_signal_decoded = []

        noise_generator = None
        if fixed_eval and fixed_noise:
            noise_generator = torch.Generator(device=self.device)
            noise_generator.manual_seed(noise_seed + int(self.rank) * 100003)

        for i in range(0, local_metric_num_samples, batch_size):
            batch = min(batch_size, local_metric_num_samples - i)
            try:
                data = next(data_iterator)
            except StopIteration:
                data_iterator = iter(dataloader)
                data = next(data_iterator)

            data = self._slice_batch(data, batch)
            if hasattr(snapshot_dataset, "prepare_batch_for_trainer"):
                data, _ = snapshot_dataset.prepare_batch_for_trainer(data, self.device)
            data = recursive_to_device(data, self.device)
            if noise_generator is not None:
                noise = torch.randn(
                    data["x_0"].shape,
                    device=data["x_0"].device,
                    dtype=data["x_0"].dtype,
                    generator=noise_generator,
                )
            else:
                noise = torch.randn_like(data["x_0"])

            if self.is_master:
                cond_vis.append(self.vis_cond(**data))
                if "gt_mesh" in data:
                    gt_mesh.append(data["gt_mesh"])
                if "partsam" in data:
                    partsam.append(data["partsam"])
                if "partsam_semantic" in data:
                    partsam_semantic.append(data["partsam_semantic"])
                if "semantic_labels" in data:
                    semantic_labels.append(data["semantic_labels"])
                if "constraint" in data:
                    constraint.append(data["constraint"])
                if "constraint_decoded" in data:
                    constraint_decoded.append(data["constraint_decoded"])
                if "constraint_signal" in data:
                    constraint_signal.append(data["constraint_signal"])
                if "constraint_signal_decoded" in data:
                    constraint_signal_decoded.append(data["constraint_signal_decoded"])

            model_kwargs = self._filter_model_kwargs(self.models["denoiser"], data)
            args = self.get_inference_cond(cond=data["cond"], **model_kwargs)

            res = sampler.sample(
                self.models["denoiser"],
                noise=noise,
                **args,
                steps=self.snapshot_sampling_steps,
                cfg_strength=self.snapshot_cfg_strength,
                cfg_interval=self.snapshot_cfg_interval,
                rescale_t=self.snapshot_rescale_t,
                verbose=verbose,
            )
            sample_batch = res.samples
            sample_geo_mesh.append(sample_batch)

            no_geo_batch = None
            if _has_geo_conditioning(args):
                args_no_geo = _clear_geo_conditioning(args)
                res_no_geo = sampler.sample(
                    self.models["denoiser"],
                    noise=noise,
                    **args_no_geo,
                    steps=self.snapshot_sampling_steps,
                    cfg_strength=self.snapshot_cfg_strength,
                    cfg_interval=self.snapshot_cfg_interval,
                    rescale_t=self.snapshot_rescale_t,
                    verbose=verbose,
                )
                no_geo_batch = res_no_geo.samples
                sample_nogeo_mesh.append(no_geo_batch)


            metrics_geo, metrics_nogeo, visuals_geo, visuals_nogeo, visuals_gt = self._collect_constraint_eval(
                data=data,
                sample_batch=sample_batch,
                no_geo_batch=no_geo_batch,
                collect_visuals=self.is_master,
            )
            if metrics_geo:
                snapshot_metrics_geo.append(metrics_geo)
            if metrics_nogeo:
                snapshot_metrics_nogeo.append(metrics_nogeo)
            if visuals_geo:
                snapshot_visuals_geo.append(visuals_geo)
            if visuals_nogeo:
                snapshot_visuals_nogeo.append(visuals_nogeo)
            if visuals_gt:
                snapshot_visuals_gt.append(visuals_gt)

        sample_geo_mesh = torch.cat(sample_geo_mesh, dim=0)
        sample_dict = {}

        if self.is_master:
            if len(gt_mesh) > 0:
                sample_dict["gt_mesh"] = {"value": torch.cat(gt_mesh, dim=0)[:num_samples], "type": "image"}
            if len(partsam) > 0:
                sample_dict["partsam"] = {"value": torch.cat(partsam, dim=0)[:num_samples], "type": "image"}
            if len(partsam_semantic) > 0:
                sample_dict["partsam_semantic"] = {"value": torch.cat(partsam_semantic, dim=0)[:num_samples], "type": "image"}
            if len(semantic_labels) > 0:
                sample_dict["semantic_labels"] = {"value": torch.cat(semantic_labels, dim=0)[:num_samples], "type": "image"}
            if len(constraint) > 0:
                sample_dict["constraint"] = {"value": torch.cat(constraint, dim=0)[:num_samples], "type": "image"}
            if len(constraint_decoded) > 0:
                sample_dict["constraint_decoded"] = {
                    "value": torch.cat(constraint_decoded, dim=0)[:num_samples],
                    "type": "image",
                }
            if len(constraint_signal) > 0:
                sample_dict["constraint_signal"] = {
                    "value": torch.cat(constraint_signal, dim=0)[:num_samples],
                    "type": "image",
                }
            if len(constraint_signal_decoded) > 0:
                sample_dict["constraint_signal_decoded"] = {
                    "value": torch.cat(constraint_signal_decoded, dim=0)[:num_samples],
                    "type": "image",
                }

            if len(cond_vis) > 0:
                cond_vis_reduced = dict_reduce(
                    cond_vis,
                    None,
                    {
                        "value": lambda x: torch.cat(x, dim=0),
                        "type": lambda x: x[0],
                    },
                )
                sample_dict.update(self._slice_image_payloads(cond_vis_reduced, num_samples))

            sample_dict.update(self._slice_image_payloads(self._merge_visual_packs(snapshot_visuals_gt), num_samples))
            sample_dict.update(self._slice_image_payloads(self._merge_visual_packs(snapshot_visuals_geo), num_samples))
            sample_dict.update(self._slice_image_payloads(self._merge_visual_packs(snapshot_visuals_nogeo), num_samples))

        metric_device = sample_geo_mesh.device
        if len(snapshot_metrics_geo) > 0:
            metric_geo = dict_reduce(snapshot_metrics_geo, lambda x: float(np.mean(x)))
            for key in CORE_CONSTRAINT_METRICS:
                if key in metric_geo:
                    sample_dict[f"constraint_geo_{key}"] = {
                        "value": torch.tensor([metric_geo[key]], device=metric_device, dtype=torch.float32),
                        "type": "metric",
                    }
                gt_key = f"gt_surface_{key}"
                if gt_key in metric_geo:
                    sample_dict[f"gt_surface_geo_{key}"] = {
                        "value": torch.tensor([metric_geo[gt_key]], device=metric_device, dtype=torch.float32),
                        "type": "metric",
                    }

            if len(snapshot_metrics_nogeo) > 0:
                metric_nogeo = dict_reduce(snapshot_metrics_nogeo, lambda x: float(np.mean(x)))
                for key in CORE_CONSTRAINT_METRICS:
                    if key in metric_nogeo:
                        sample_dict[f"constraint_nogeo_{key}"] = {
                            "value": torch.tensor([metric_nogeo[key]], device=metric_device, dtype=torch.float32),
                            "type": "metric",
                        }
                    gt_key = f"gt_surface_{key}"
                    if gt_key in metric_nogeo:
                        sample_dict[f"gt_surface_nogeo_{key}"] = {
                            "value": torch.tensor([metric_nogeo[gt_key]], device=metric_device, dtype=torch.float32),
                            "type": "metric",
                        }
                for key in GAIN_CONSTRAINT_METRICS:
                    if key in metric_geo and key in metric_nogeo:
                        sample_dict[f"constraint_gain_{key}"] = {
                            "value": torch.tensor([metric_geo[key] - metric_nogeo[key]], device=metric_device, dtype=torch.float32),
                            "type": "metric",
                        }
                    gt_key = f"gt_surface_{key}"
                    if gt_key in metric_geo and gt_key in metric_nogeo:
                        sample_dict[f"gt_surface_gain_{key}"] = {
                            "value": torch.tensor(
                                [metric_geo[gt_key] - metric_nogeo[gt_key]],
                                device=metric_device,
                                dtype=torch.float32,
                            ),
                            "type": "metric",
                        }
                for key in CORE_AVOIDANCE_METRICS:
                    source_key = f"avoidance_{key}"
                    if source_key in metric_geo:
                        sample_dict[f"avoidance_geo_{key}"] = {
                            "value": torch.tensor([metric_geo[source_key]], device=metric_device, dtype=torch.float32),
                            "type": "metric",
                        }
                    if source_key in metric_nogeo:
                        sample_dict[f"avoidance_nogeo_{key}"] = {
                            "value": torch.tensor([metric_nogeo[source_key]], device=metric_device, dtype=torch.float32),
                            "type": "metric",
                        }
                for key in REDUCTION_AVOIDANCE_METRICS:
                    source_key = f"avoidance_{key}"
                    if source_key in metric_geo and source_key in metric_nogeo:
                        sample_dict[f"avoidance_reduction_{key}"] = {
                            "value": torch.tensor([metric_nogeo[source_key] - metric_geo[source_key]], device=metric_device, dtype=torch.float32),
                            "type": "metric",
                        }
                for key in CORE_TOUCHABLE_METRICS:
                    source_key = f"touchable_{key}"
                    if source_key in metric_geo:
                        sample_dict[f"touchable_geo_{key}"] = {
                            "value": torch.tensor([metric_geo[source_key]], device=metric_device, dtype=torch.float32),
                            "type": "metric",
                        }
                    if source_key in metric_nogeo:
                        sample_dict[f"touchable_nogeo_{key}"] = {
                            "value": torch.tensor([metric_nogeo[source_key]], device=metric_device, dtype=torch.float32),
                            "type": "metric",
                        }
                for key in GAIN_TOUCHABLE_METRICS:
                    source_key = f"touchable_{key}"
                    if source_key in metric_geo and source_key in metric_nogeo:
                        sample_dict[f"touchable_gain_{key}"] = {
                            "value": torch.tensor([metric_geo[source_key] - metric_nogeo[source_key]], device=metric_device, dtype=torch.float32),
                            "type": "metric",
                        }
                for key in REDUCTION_TOUCHABLE_METRICS:
                    source_key = f"touchable_{key}"
                    if source_key in metric_geo and source_key in metric_nogeo:
                        sample_dict[f"touchable_reduction_{key}"] = {
                            "value": torch.tensor([metric_nogeo[source_key] - metric_geo[source_key]], device=metric_device, dtype=torch.float32),
                            "type": "metric",
                        }

        return sample_dict


class FlowMatchingCFGTrainer(ClassifierFreeGuidanceMixin, FlowMatchingTrainer):
    """Flow-matching trainer with classifier-free guidance."""

    pass


class TextConditionedFlowMatchingCFGTrainer(TextConditionedMixin, FlowMatchingCFGTrainer):
    """Text-conditioned flow-matching CFG trainer."""

    pass
