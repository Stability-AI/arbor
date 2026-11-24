from abc import abstractmethod
import os
import time
import json
import re

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
import numpy as np

from torchvision import utils
from torch.utils.tensorboard import SummaryWriter

from .utils import *
from ..utils.general_utils import *
from ..utils.data_utils import recursive_to_device, cycle, ResumableSampler, BalancedResumableSampler
from ..metrics import get_snapshot_constraint_metric_descriptions
from .geometry_logging import MASTER_COMPARISON_KEYS, add_object_labels, build_master_geometry_comparison


def _geometry_worker_init(worker_id: int):
    """Keep geometry dataloader workers CPU-only and bound their thread usage."""
    del worker_id
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    try:
        worker_info = torch.utils.data.get_worker_info()
    except Exception:
        worker_info = None
    dataset = worker_info.dataset if worker_info is not None else None
    if dataset is not None:
        for attr in ("trellis2_device",):
            if hasattr(dataset, attr):
                try:
                    setattr(dataset, attr, "cpu")
                except Exception:
                    pass


class Trainer:
    """
    Base class for training.
    """

    @staticmethod
    def _json_default(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if torch.is_tensor(value):
            if value.numel() == 1:
                return value.item()
            return value.detach().cpu().tolist()
        return str(value)

    def __init__(self,
        models,
        dataset,
        *,
        output_dir,
        load_dir,
        step,
        max_steps,
        batch_size=None,
        batch_size_per_gpu=None,
        batch_split=None,
        optimizer={},
        lr_scheduler=None,
        elastic=None,
        grad_clip=None,
        ema_rate=0.9999,
        fp16_mode='inflat_all',
        fp16_scale_growth=1e-3,
        finetune_ckpt=None,
        log_param_stats=False,
        prefetch_data=True,
        geo_dataloader_workers=None,
        i_print=1000,
        i_log=500,
        i_sample=10000,
        i_save=10000,
        i_ddpcheck=10000,
        trainable_param_patterns=None,
        snapshot_num_samples=64,
        snapshot_batch_size=4,
        dataset_snapshot_num_samples=100,
        snapshot_dataset_on_start=True,
        snapshot_init_on_start=True,
        final_snapshot_on_end=True,
        snapshot_metric_num_samples=None,
        snapshot_fixed_eval=True,
        snapshot_fixed_seed=1234,
        snapshot_fixed_noise=True,
        snapshot_noise_seed=1234,
        snapshot_constraint_seed=1234,
        **kwargs
    ):
        assert batch_size is not None or batch_size_per_gpu is not None, 'Either batch_size or batch_size_per_gpu must be specified.'

        self.models = models
        self.dataset = dataset
        self.batch_split = batch_split if batch_split is not None else 1
        self.max_steps = max_steps
        self.optimizer_config = optimizer
        self.lr_scheduler_config = lr_scheduler
        self.elastic_controller_config = elastic
        self.grad_clip = grad_clip
        self.ema_rate = [ema_rate] if isinstance(ema_rate, float) else ema_rate
        self.fp16_mode = fp16_mode
        self.fp16_scale_growth = fp16_scale_growth
        self.log_param_stats = log_param_stats
        self.prefetch_data = prefetch_data
        if self.prefetch_data:
            self._data_prefetched = None
        self._last_data_perf = {}
        self.geo_dataloader_workers = (
            None if geo_dataloader_workers is None else max(0, int(geo_dataloader_workers))
        )

        self.output_dir = output_dir
        self.load_dir = load_dir
        self.i_print = i_print
        self.i_log = i_log
        self.i_sample = i_sample
        self.i_save = i_save
        self.i_ddpcheck = i_ddpcheck
        self.trainable_param_patterns = trainable_param_patterns or []
        self._logged_metric_description_keys = set()
        self.snapshot_num_samples = int(snapshot_num_samples)
        self.snapshot_batch_size = int(snapshot_batch_size)
        self.dataset_snapshot_num_samples = int(dataset_snapshot_num_samples)
        self.snapshot_dataset_on_start = bool(snapshot_dataset_on_start)
        self.snapshot_init_on_start = bool(snapshot_init_on_start)
        self.final_snapshot_on_end = bool(final_snapshot_on_end)
        self.snapshot_metric_num_samples = (
            int(snapshot_metric_num_samples) if snapshot_metric_num_samples is not None else None
        )
        self.snapshot_fixed_eval = bool(snapshot_fixed_eval)
        self.snapshot_fixed_seed = int(snapshot_fixed_seed)
        self.snapshot_fixed_noise = bool(snapshot_fixed_noise)
        self.snapshot_noise_seed = int(snapshot_noise_seed)
        self.snapshot_constraint_seed = (
            None if snapshot_constraint_seed is None else int(snapshot_constraint_seed)
        )

        if dist.is_initialized():
            # Multi-GPU params
            self.world_size = dist.get_world_size()
            self.rank = dist.get_rank()
            self.local_rank = dist.get_rank() % torch.cuda.device_count()
            self.is_master = self.rank == 0
        else:
            # Single-GPU params
            self.world_size = 1
            self.rank = 0
            self.local_rank = 0
            self.is_master = True

        self.batch_size = batch_size if batch_size_per_gpu is None else batch_size_per_gpu * self.world_size
        self.batch_size_per_gpu = batch_size_per_gpu if batch_size_per_gpu is not None else batch_size // self.world_size
        assert self.batch_size % self.world_size == 0, 'Batch size must be divisible by the number of GPUs.'
        assert self.batch_size_per_gpu % self.batch_split == 0, 'Batch size per GPU must be divisible by batch split.'

        self._apply_trainable_param_patterns()
        self.init_models_and_more(**kwargs)
        self.prepare_dataloader(**kwargs)
        
        # Load checkpoint
        self.step = 0
        if load_dir is not None and step is not None:
            self.load(load_dir, step)
        elif finetune_ckpt is not None:
            self.finetune_from(finetune_ckpt)
        
        if self.is_master:
            os.makedirs(os.path.join(self.output_dir, 'ckpts'), exist_ok=True)
            os.makedirs(os.path.join(self.output_dir, 'samples'), exist_ok=True)
            self.writer = SummaryWriter(os.path.join(self.output_dir, 'tb_logs'), flush_secs=15)

        if self.world_size > 1:
            self.check_ddp()
            
        if self.is_master:
            print('\n\nTrainer initialized.')
            print(self)
            
    @property
    def device(self):
        for _, model in self.models.items():
            if hasattr(model, "device"):
                return model.device
        return next(list(self.models.values())[0].parameters()).device

    def _apply_trainable_param_patterns(self):
        if not self.trainable_param_patterns:
            return

        patterns = [re.compile(p) for p in self.trainable_param_patterns]
        total_params = 0
        trainable_params = 0
        for model_name, model in self.models.items():
            for param_name, param in model.named_parameters():
                full_name = f"{model_name}.{param_name}"
                is_trainable = any(p.search(full_name) for p in patterns)
                param.requires_grad_(is_trainable)
                total_params += param.numel()
                if is_trainable:
                    trainable_params += param.numel()

        if self.is_master:
            print(
                "[TRAINABLE] Filtered trainable params with patterns: "
                + ", ".join(self.trainable_param_patterns)
            )
            print(f"[TRAINABLE] Trainable params: {trainable_params}/{total_params}")

        if trainable_params == 0:
            raise RuntimeError(
                "No trainable parameters matched trainable_param_patterns. "
                "Check trainer.args.trainable_param_patterns."
            )

    def _log_scalar(self, name, value, step):
        self.writer.add_scalar(name, value, step)

    def _log_image_tensor(self, name, image_tensor, step, nrow, normalize=True, value_range=None):
        try:
            grid = utils.make_grid(
                image_tensor.detach().float().cpu(),
                nrow=nrow,
                normalize=normalize,
                value_range=value_range,
            )
            self.writer.add_image(name, grid, step)
        except Exception as exc:
            print(f"[TB] Failed to log image {name}: {exc}")
            
    def _log_metric_descriptions(self, metric_names):
        all_descriptions = get_snapshot_constraint_metric_descriptions()
        matched = [k for k in metric_names if k in all_descriptions]
        pending = [k for k in matched if k not in self._logged_metric_description_keys]
        if len(pending) == 0:
            return

        self._logged_metric_description_keys.update(pending)
        merged = {
            key: all_descriptions[key]
            for key in sorted(self._logged_metric_description_keys)
        }

        descriptions_path = os.path.join(self.output_dir, 'metric_descriptions.json')
        try:
            with open(descriptions_path, 'w') as fp:
                json.dump(merged, fp, indent=2)
        except Exception as exc:
            print(f"[METRICS] Failed to write metric descriptions: {exc}")

    @abstractmethod
    def init_models_and_more(self, **kwargs):
        """
        Initialize models and more.
        """
        pass
    
    def prepare_dataloader(self, **kwargs):
        """
        Prepare dataloader.
        """
        num_workers, persistent_workers, mp_context = self._resolve_dataloader_workers()
        dataloader_kwargs = {}
        if mp_context is not None:
            dataloader_kwargs["multiprocessing_context"] = mp_context

        sampler_cls = ResumableSampler
        sampler_kwargs = {}
        if self.world_size > 1 and hasattr(self.dataset, "loads"):
            loads = getattr(self.dataset, "loads")
            if isinstance(loads, (list, tuple, np.ndarray)) and len(loads) == len(self.dataset):
                sampler_cls = BalancedResumableSampler
                sampler_kwargs["batch_size"] = self.batch_size_per_gpu
                if self.is_master:
                    print("[DATALOADER] Using BalancedResumableSampler (dataset load proxy).")

        self.data_sampler = sampler_cls(
            self.dataset,
            shuffle=True,
            **sampler_kwargs,
        )

        trellis2_device = getattr(self.dataset, "trellis2_device", None)
        worker_init_fn = None
        if (
            trellis2_device is not None
            and str(trellis2_device).startswith("cuda")
            and num_workers > 0
        ):
            worker_init_fn = _geometry_worker_init
            if self.is_master:
                ovx_workers = getattr(self.dataset, "trellis2_batch_voxelize_workers", None)
                print(
                    "[DATALOADER] worker_init_fn=_geometry_worker_init (CPU-only workers, thread caps enabled). "
                    f"trellis2_batch_voxelize_workers={ovx_workers}"
                )

        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size_per_gpu,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=persistent_workers,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
            worker_init_fn=worker_init_fn,
            sampler=self.data_sampler,
            **dataloader_kwargs,
        )
        self.data_iterator = cycle(self.dataloader)

    def _resolve_dataloader_workers(self):
        """
        Resolve dataloader worker settings.

        Geometry-conditioned datasets voxelize constraint meshes on the CPU inside the
        dataloader and run the TRELLIS.2 encoder in the trainer process. Their workers
        must use the spawn start method; the count comes from
        trainer.args.geo_dataloader_workers (default 0, i.e. load in the main process).
        """
        num_gpus = max(torch.cuda.device_count(), 1)
        num_workers = int(np.ceil(os.cpu_count() / num_gpus))
        mp_context = None

        trellis2_device = getattr(self.dataset, "trellis2_device", None)
        if trellis2_device is not None and str(trellis2_device).startswith("cuda"):
            num_workers = 0 if self.geo_dataloader_workers is None else int(self.geo_dataloader_workers)
            if num_workers > 0:
                mp_context = "spawn"
            if self.is_master:
                print(
                    f"[DATALOADER] Geometry-conditioned dataset: num_workers={num_workers}"
                    + (", multiprocessing_context=spawn" if mp_context else "")
                )

        persistent_workers = num_workers > 0
        return num_workers, persistent_workers, mp_context

    @abstractmethod
    def load(self, load_dir, step=0):
        """
        Load a checkpoint.
        Should be called by all processes.
        """
        pass

    @abstractmethod
    def save(self):
        """
        Save a checkpoint.
        Should be called only by the rank 0 process.
        """
        pass
    
    @abstractmethod
    def finetune_from(self, finetune_ckpt):
        """
        Finetune from a checkpoint.
        Should be called by all processes.
        """
        pass
    
    @abstractmethod
    def run_snapshot(self, num_samples, batch_size=4, verbose=False, **kwargs):
        """
        Run a snapshot of the model.
        """
        pass

    @torch.no_grad()
    def visualize_sample(self, sample):
        """
        Convert a sample to an image.
        """
        if hasattr(self.dataset, 'visualize_sample'):
            return self.dataset.visualize_sample(sample)
        else:
            return sample

    @torch.no_grad()
    def snapshot_dataset(self, num_samples=100):
        """
        Sample images from the dataset.
        """
        dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=num_samples,
            num_workers=0,
            shuffle=True,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
        )
        data = next(iter(dataloader))
        data = recursive_to_device(data, self.device)
        vis = self.visualize_sample(data)
        if isinstance(vis, dict):
            save_cfg = [(f'dataset_{k}', v) for k, v in vis.items()]
        else:
            save_cfg = [('dataset', vis)]
        for name, image in save_cfg:
            image_path = os.path.join(self.output_dir, 'samples', f'{name}.jpg')
            nrow = int(np.sqrt(num_samples))
            utils.save_image(
                image,
                image_path,
                nrow=nrow,
                normalize=True,
                value_range=self.dataset.value_range,
            )
            self._log_image_tensor(
                name=f'dataset/{name}',
                image_tensor=image,
                step=self.step,
                nrow=nrow,
                normalize=True,
                value_range=self.dataset.value_range,
            )

        if hasattr(self.dataset, 'sample_constraint_snapshots'):
            try:
                extra = self.dataset.sample_constraint_snapshots(
                    num_samples=max(1, min(8, max(1, num_samples // 16))),
                    resolution=256,
                )
                for name, image in extra.items():
                    image_path = os.path.join(self.output_dir, 'samples', f'dataset_{name}.jpg')
                    nrow = int(np.sqrt(max(1, image.shape[0])))
                    utils.save_image(
                        image,
                        image_path,
                        nrow=nrow,
                        normalize=True,
                        value_range=self.dataset.value_range,
                    )
                    self._log_image_tensor(
                        name=f'dataset/{name}',
                        image_tensor=image,
                        step=self.step,
                        nrow=nrow,
                        normalize=True,
                        value_range=self.dataset.value_range,
                    )
            except Exception as exc:
                print(f'[SNAPSHOT] Constraint visualization failed: {exc}')

        if hasattr(self, 'writer'):
            self.writer.flush()

    @torch.no_grad()
    def snapshot(self, suffix=None, num_samples=64, batch_size=4, verbose=False):
        """
        Sample images from the model.
        NOTE: This function should be called by all processes.
        """
        if self.is_master:
            print(f'\nSampling {num_samples} images...', end='')

        if suffix is None:
            suffix = f'step{self.step:07d}'

        # Run with global sample target; run_snapshot internally shards metric workload by rank.
        samples = self.run_snapshot(num_samples, batch_size=batch_size, verbose=verbose)

        # Gather tensor results needed across ranks.
        if self.world_size > 1:
            gather_keys = [k for k, v in samples.items() if v['type'] != 'image']
            for key in gather_keys:
                value = samples[key]['value']
                if isinstance(value, torch.Tensor) and value.ndim == 0:
                    value = value.unsqueeze(0)
                samples[key]['value'] = value.contiguous()
                if self.is_master:
                    all_values = [torch.empty_like(samples[key]['value']) for _ in range(self.world_size)]
                else:
                    all_values = []
                dist.gather(samples[key]['value'], all_values, dst=0)
                if self.is_master:
                    gathered = torch.cat(all_values, dim=0)
                    if samples[key]['type'] == 'metric':
                        samples[key]['value'] = gathered
                    else:
                        samples[key]['value'] = gathered[:num_samples]

        # Convert model samples to images only on rank 0.
        if self.is_master:
            for key in list(samples.keys()):
                if samples[key]['type'] == 'sample':
                    sample_value = samples[key]['value']
                    if isinstance(sample_value, torch.Tensor) and sample_value.shape[0] == 0:
                        print(f'[SNAPSHOT] Skipping empty sample batch for key={key}')
                        del samples[key]
                        continue
                    vis = self.visualize_sample(sample_value)
                    if isinstance(vis, dict):
                        for k, v in vis.items():
                            samples[f'{key}_{k}'] = { 'value': v, 'type': 'image' }
                        del samples[key]
                    else:
                        samples[key] = { 'value': vis, 'type': 'image' }

        # Build one structured master comparison panel for geometry adherence.
        if self.is_master:
            image_by_key = {
                key: value["value"]
                for key, value in samples.items()
                if value["type"] == "image"
            }
            master = build_master_geometry_comparison(
                image_by_key,
                key_order=MASTER_COMPARISON_KEYS,
                max_objects=min(8, num_samples),
            )
            if master is not None:
                samples["comparison_all_geometry"] = {"value": master, "type": "image"}

        # Save images
        if self.is_master:
            os.makedirs(os.path.join(self.output_dir, 'samples', suffix), exist_ok=True)
            metric_values = {}
            for key in samples.keys():
                if samples[key]['type'] == 'image':
                    image_path = os.path.join(self.output_dir, 'samples', suffix, f'{key}_{suffix}.jpg')
                    image_value = samples[key]['value']
                    if isinstance(image_value, torch.Tensor) and image_value.ndim == 4 and image_value.shape[0] == 0:
                        print(f'[SNAPSHOT] Skipping empty image batch for key={key}')
                        continue
                    if key != 'comparison_all_geometry':
                        image_value = add_object_labels(image_value)
                        nrow = int(np.sqrt(max(1, image_value.shape[0])))
                    else:
                        nrow = 1

                    utils.save_image(
                        image_value,
                        image_path,
                        nrow=nrow,
                        normalize=True,
                        value_range=self.dataset.value_range,
                    )
                    self._log_image_tensor(
                        name=f'eval/{key}',
                        image_tensor=image_value,
                        step=self.step,
                        nrow=nrow,
                        normalize=True,
                        value_range=self.dataset.value_range,
                    )
                elif samples[key]['type'] == 'number':
                    min_val = samples[key]['value'].min()
                    max_val = samples[key]['value'].max()
                    denom = max_val - min_val
                    if isinstance(denom, torch.Tensor):
                        denom = denom.clamp(min=1e-8)
                    else:
                        denom = max(denom, 1e-8)
                    images = (samples[key]['value'] - min_val) / denom
                    images = utils.make_grid(
                        images,
                        nrow=int(np.sqrt(num_samples)),
                        normalize=False,
                    )
                    image_path = os.path.join(self.output_dir, 'samples', suffix, f'{key}_{suffix}.jpg')
                    save_image_with_notes(
                        images,
                        image_path,
                        notes=f'{key} min: {min_val}, max: {max_val}',
                    )
                    self.writer.add_image(f'eval/{key}', images.detach().float().cpu(), self.step)
                elif samples[key]['type'] == 'metric':
                    value = samples[key]['value']
                    if isinstance(value, torch.Tensor):
                        scalar = float(value.float().mean().item())
                    else:
                        scalar = float(value)
                    metric_values[key] = scalar
                    self._log_scalar(f'eval/{key}', scalar, self.step)

            if len(metric_values) > 0:
                metrics_path = os.path.join(self.output_dir, 'samples', suffix, f'metrics_{suffix}.json')
                with open(metrics_path, 'w') as fp:
                    json.dump(metric_values, fp, indent=2)
                self._log_metric_descriptions(metric_values.keys())

            self.writer.flush()

        if self.is_master:
            print(' Done.')

    @abstractmethod
    def update_ema(self):
        """
        Update exponential moving average.
        Should only be called by the rank 0 process.
        """
        pass

    @abstractmethod
    def check_ddp(self):
        """
        Check if DDP is working properly.
        Should be called by all process.
        """
        pass

    @abstractmethod
    def training_losses(**mb_data):
        """
        Compute training losses.
        """
        pass
    
    def _prepare_batch_for_device(self, batch):
        t_prepare_total = time.perf_counter()
        data = batch
        perf_updates = {}
        if hasattr(self.dataset, "prepare_batch_for_trainer"):
            data, perf_updates = self.dataset.prepare_batch_for_trainer(data, self.device)
            if perf_updates is None:
                perf_updates = {}
        if not isinstance(perf_updates, dict):
            perf_updates = {}
        t_to_device = time.perf_counter()
        data = recursive_to_device(data, self.device, non_blocking=True)
        perf_updates["recursive_to_device_s"] = float(time.perf_counter() - t_to_device)
        perf_updates["prepare_batch_total_s"] = float(time.perf_counter() - t_prepare_total)
        return data, perf_updates


    def load_data(self):
        # Load one batch and optionally extract dataloader-side perf payload.
        prep_perf = {}
        iterator_next_s = 0.0
        if self.prefetch_data:
            if self._data_prefetched is None:
                t_iter = time.perf_counter()
                first_batch = next(self.data_iterator)
                iterator_next_s += float(time.perf_counter() - t_iter)
                self._data_prefetched = self._prepare_batch_for_device(first_batch)
            data, prep_perf = self._data_prefetched
            t_iter = time.perf_counter()
            next_batch = next(self.data_iterator)
            iterator_next_s += float(time.perf_counter() - t_iter)
            self._data_prefetched = self._prepare_batch_for_device(next_batch)
        else:
            t_iter = time.perf_counter()
            next_batch = next(self.data_iterator)
            iterator_next_s = float(time.perf_counter() - t_iter)
            data, prep_perf = self._prepare_batch_for_device(next_batch)

        self._last_data_perf = {"iterator_next_s": float(iterator_next_s)}
        if isinstance(data, dict) and "_perf" in data:
            perf_payload = data.pop("_perf")
            if isinstance(perf_payload, dict):
                for key, value in perf_payload.items():
                    if isinstance(value, (int, float, np.integer, np.floating)):
                        self._last_data_perf[str(key)] = float(value)
                    elif isinstance(value, torch.Tensor) and value.numel() == 1:
                        self._last_data_perf[str(key)] = float(value.item())

        if isinstance(prep_perf, dict):
            for key, value in prep_perf.items():
                if isinstance(value, (int, float, np.integer, np.floating)):
                    self._last_data_perf[str(key)] = float(value)
                elif isinstance(value, torch.Tensor) and value.numel() == 1:
                    self._last_data_perf[str(key)] = float(value.item())

        # if the data is a dict, we need to split it into multiple dicts with batch_size_per_gpu
        if isinstance(data, dict):
            if self.batch_split == 1:
                data_list = [data]
            else:
                def _find_batch_size(obj):
                    if isinstance(obj, torch.Tensor):
                        return obj.shape[0]
                    if isinstance(obj, dict):
                        for v in obj.values():
                            bs = _find_batch_size(v)
                            if bs is not None:
                                return bs
                    if isinstance(obj, (list, tuple)) and len(obj) > 0:
                        if isinstance(obj[0], torch.Tensor):
                            return len(obj)
                    return None

                def _slice_batch(obj, start, end):
                    if isinstance(obj, torch.Tensor):
                        return obj[start:end]
                    if isinstance(obj, dict):
                        return {k: _slice_batch(v, start, end) for k, v in obj.items()}
                    if isinstance(obj, list):
                        return obj[start:end]
                    if isinstance(obj, tuple):
                        return obj[start:end]
                    return obj

                batch_size = _find_batch_size(data)
                if batch_size is None:
                    raise ValueError("Could not infer batch dimension for split batching.")
                data_list = [
                    _slice_batch(data, i * batch_size // self.batch_split, (i + 1) * batch_size // self.batch_split)
                    for i in range(self.batch_split)
                ]
        elif isinstance(data, list):
            data_list = data
        else:
            raise ValueError("Data must be a dict or a list of dicts.")

        return data_list

    @abstractmethod
    def run_step(self, data_list):
        """
        Run a training step.
        """
        pass

    def run(self):
        """
        Run training.
        """
        if self.is_master:
            print("\nStarting training...")
            if self.snapshot_dataset_on_start and self.dataset_snapshot_num_samples > 0:
                self.snapshot_dataset(num_samples=self.dataset_snapshot_num_samples)
        if self.step == 0:
            if self.snapshot_init_on_start and self.snapshot_num_samples > 0:
                self.snapshot(
                    suffix="init",
                    num_samples=self.snapshot_num_samples,
                    batch_size=self.snapshot_batch_size,
                )
        else: # resume
            self.snapshot(
                suffix=f"resume_step{self.step:07d}",
                num_samples=self.snapshot_num_samples,
                batch_size=self.snapshot_batch_size,
            )

        log = []
        time_last_print = 0.0
        time_elapsed = 0.0
        while self.step < self.max_steps:
            time_start = time.time()
            time_load_start = time_start

            data_list = self.load_data()
            time_load_end = time.time()
            step_log = self.run_step(data_list)

            time_end = time.time()
            time_elapsed += time_end - time_start

            self.step += 1

            # Print progress
            if self.is_master and self.step % self.i_print == 0:
                speed = self.i_print / (time_elapsed - time_last_print) * 3600
                columns = [
                    f'Step: {self.step}/{self.max_steps} ({self.step / self.max_steps * 100:.2f}%)',
                    f'Elapsed: {time_elapsed / 3600:.2f} h',
                    f'Speed: {speed:.2f} steps/h',
                    f'ETA: {(self.max_steps - self.step) / speed:.2f} h',
                ]
                print(' | '.join([c.ljust(25) for c in columns]), flush=True)
                time_last_print = time_elapsed

            # Check ddp
            if self.world_size > 1 and self.i_ddpcheck is not None and self.step % self.i_ddpcheck == 0:
                self.check_ddp()

            # Sample images
            if self.step % self.i_sample == 0:
                self.snapshot(
                    num_samples=self.snapshot_num_samples,
                    batch_size=self.snapshot_batch_size,
                )

            if self.is_master:
                log.append((self.step, {}))

                # Log time
                log[-1][1]['time'] = {
                    'step': time_end - time_start,
                    'elapsed': time_elapsed,
                }

                # Log losses
                if step_log is not None:
                    log[-1][1].update(step_log)

                # Log performance breakdown
                perf_log = log[-1][1].setdefault('perf', {})
                perf_log['step_total_s'] = time_end - time_start
                perf_log['load_data_s'] = time_load_end - time_load_start
                perf_log['run_step_s'] = time_end - time_load_end
                if isinstance(self._last_data_perf, dict) and len(self._last_data_perf) > 0:
                    perf_log['data'] = dict(self._last_data_perf)
                denoiser = None
                if hasattr(self, 'training_models') and isinstance(self.training_models, dict):
                    denoiser = self.training_models.get('denoiser')
                    if denoiser is not None and hasattr(denoiser, 'module'):
                        denoiser = denoiser.module
                router_stats = getattr(denoiser, '_last_geo_router_stats', None) if denoiser is not None else None
                if isinstance(router_stats, dict) and len(router_stats) > 0:
                    perf_log['router'] = dict(router_stats)
                semantic_stats = getattr(denoiser, '_last_geo_semantic_stats', None) if denoiser is not None else None
                if isinstance(semantic_stats, dict) and len(semantic_stats) > 0:
                    perf_log['geo_semantic'] = dict(semantic_stats)

                # Log scale
                if self.fp16_mode == 'amp':
                    log[-1][1]['scale'] = self.scaler.get_scale()
                elif self.fp16_mode == 'inflat_all':
                    log[-1][1]['log_scale'] = self.log_scale

                # Save log
                if self.step % self.i_log == 0:
                    ## save to log file
                    log_str = '\n'.join([
                        f'{step}: {json.dumps(log_entry, default=self._json_default)}'
                        for step, log_entry in log
                    ])
                    with open(os.path.join(self.output_dir, 'log.txt'), 'a') as log_file:
                        log_file.write(log_str + '\n')

                    # write to TensorBoard
                    log_show = [l for _, l in log if not dict_any(l, lambda x: np.isnan(x))]
                    log_show = dict_reduce(log_show, lambda x: np.mean(x))
                    log_show = dict_flatten(log_show, sep='/')
                    for key, value in log_show.items():
                        self._log_scalar(key, value, self.step)
                    log = []

                # Save checkpoint
                if self.step % self.i_save == 0:
                    self.save()

        # Snapshot uses distributed gather, so all ranks must participate.
        if self.final_snapshot_on_end and self.snapshot_num_samples > 0:
            self.snapshot(
                suffix="final",
                num_samples=self.snapshot_num_samples,
                batch_size=self.snapshot_batch_size,
            )

        if self.is_master:
            self.writer.close()
            print('Training finished.')
