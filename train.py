import os
import sys
import json
import glob
import argparse
import traceback
from easydict import EasyDict as edict

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import numpy as np
import random

from trellis.utils.o_voxel_runtime import ensure_repo_o_voxel_on_path

# Prefer the vendored third_party/o_voxel build over an installed wheel.
ensure_repo_o_voxel_on_path()


def _configure_runtime_env():
    """Sparse-conv algorithm and per-rank CPU thread caps (see docs/training.md)."""
    algo = os.environ.get("SPCONV_ALGO", "implicit_gemm").strip().lower()
    if algo not in {"native", "auto", "mask_implicit_gemm", "implicit_gemm"}:
        raise ValueError("Unsupported SPCONV_ALGO=%r" % algo)
    os.environ["SPCONV_ALGO"] = algo

    # Keep per-rank CPU threading bounded unless the user set other values.
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ.setdefault(k, "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


_configure_runtime_env()


def _resolve_safetensor_path(path: str, local_files_only: bool = False):
    """Resolve a model path to (<config.json>, <weights.safetensors>)."""
    local_cfg = f"{path}.json"
    local_weights = f"{path}.safetensors"
    if os.path.exists(local_cfg) and os.path.exists(local_weights):
        return local_cfg, local_weights

    from huggingface_hub import hf_hub_download

    path_parts = path.split('/')
    if len(path_parts) < 3:
        raise ValueError(
            f"Invalid pretrained path '{path}'. Expected '<org>/<repo>/<subpath>'."
        )
    repo_id = f"{path_parts[0]}/{path_parts[1]}"
    model_name = '/'.join(path_parts[2:])
    cfg_file = hf_hub_download(repo_id, f"{model_name}.json", local_files_only=local_files_only)
    model_file = hf_hub_download(repo_id, f"{model_name}.safetensors", local_files_only=local_files_only)
    return cfg_file, model_file


def _load_pretrained_state_dict(
    model: torch.nn.Module,
    pretrained_path: str,
    rank: int,
    model_name: str,
    allow_partial: bool = False,
):
    """Load pretrained checkpoint into model.

    - strict mode for unchanged architectures (default)
    - partial mode for adapter-augmented models (e.g. geo adapters)
    """
    if pretrained_path.endswith(".pt") and os.path.exists(pretrained_path):
        state_dict = torch.load(pretrained_path, map_location="cpu", weights_only=True)
    else:
        from safetensors.torch import load_file

        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            if rank == 0:
                _, model_file = _resolve_safetensor_path(pretrained_path, local_files_only=False)
            dist.barrier()
            if rank != 0:
                try:
                    _, model_file = _resolve_safetensor_path(pretrained_path, local_files_only=True)
                except Exception:
                    # Fallback to normal resolution if local cache is unavailable.
                    _, model_file = _resolve_safetensor_path(pretrained_path, local_files_only=False)
            dist.barrier()
        else:
            _, model_file = _resolve_safetensor_path(pretrained_path, local_files_only=False)

        state_dict = load_file(model_file)

    if not allow_partial:
        model.load_state_dict(state_dict, strict=True)
        if rank == 0:
            print(f"[PRETRAIN] {model_name}: strict load from {pretrained_path} succeeded.")
        return

    model_state = model.state_dict()
    loaded = 0
    skipped = []
    for key, value in state_dict.items():
        if key in model_state and model_state[key].shape == value.shape:
            model_state[key] = value
            loaded += 1
        else:
            skipped.append(key)

    missing = [k for k in model.state_dict().keys() if k not in state_dict]
    model.load_state_dict(model_state, strict=False)

    if loaded == 0:
        raise RuntimeError(
            f"[PRETRAIN] {model_name}: partial load requested but zero tensors matched from {pretrained_path}."
        )

    if rank == 0:
        print(
            f"[PRETRAIN] {model_name}: partial load {loaded} tensors from {pretrained_path}. "
            f"Skipped {len(skipped)} (shape/key mismatch), missing {len(missing)} from source."
        )


def find_ckpt(cfg):
    # Load checkpoint
    cfg['load_ckpt'] = None
    if cfg.load_dir != '':
        if cfg.ckpt == 'latest':
            files = glob.glob(os.path.join(cfg.load_dir, 'ckpts', 'misc_*.pt'))
            if len(files) != 0:
                cfg.load_ckpt = max([
                    int(os.path.basename(f).split('step')[-1].split('.')[0])
                    for f in files
                ])
        elif cfg.ckpt == 'none':
            cfg.load_ckpt = None
        else:
            cfg.load_ckpt = int(cfg.ckpt)
    return cfg


def setup_rng(rank):
    torch.manual_seed(rank)
    torch.cuda.manual_seed_all(rank)
    np.random.seed(rank)
    random.seed(rank)


def get_model_summary(model):
    model_summary = 'Parameters:\n'
    model_summary += '=' * 128 + '\n'
    model_summary += f'{"Name":<{72}}{"Shape":<{32}}{"Type":<{16}}{"Grad"}\n'
    num_params = 0
    num_trainable_params = 0
    for name, param in model.named_parameters():
        model_summary += f'{name:<{72}}{str(param.shape):<{32}}{str(param.dtype):<{16}}{param.requires_grad}\n'
        num_params += param.numel()
        if param.requires_grad:
            num_trainable_params += param.numel()
    model_summary += '\n'
    model_summary += f'Number of parameters: {num_params}\n'
    model_summary += f'Number of trainable parameters: {num_trainable_params}\n'
    return model_summary


def main(local_rank, cfg):
    from trellis import models, datasets, trainers
    from trellis.utils.dist_utils import setup_dist

    rank = cfg.node_rank * cfg.num_gpus + local_rank
    world_size = cfg.num_nodes * cfg.num_gpus

    try:
        # Set up distributed training
        if world_size > 1:
            setup_dist(rank, local_rank, world_size, cfg.master_addr, cfg.master_port)

        # Seed rngs
        setup_rng(rank)

        # Load data
        dataset_args = dict(cfg.dataset.args)
        dataset_roots = dataset_args.pop("roots", cfg.data_dir)
        dataset = getattr(datasets, cfg.dataset.name)(dataset_roots, **dataset_args)
        if rank == 0:
            print("[STARTUP] dataset initialized", flush=True)

        # Build model
        model_dict = {}
        for name, model_cfg in cfg.models.items():
            if rank == 0:
                print(f"[STARTUP] building model={name}", flush=True)
            model = getattr(models, model_cfg.name)(**model_cfg.args).cuda()
            pretrained = model_cfg.get('pretrained', None)
            if pretrained:
                allow_partial = bool(model_cfg.get('allow_partial_pretrained', False))
                _load_pretrained_state_dict(
                    model,
                    pretrained_path=pretrained,
                    rank=rank,
                    model_name=name,
                    allow_partial=allow_partial,
                )
                if rank == 0:
                    print(f"[STARTUP] pretrained loaded for model={name}", flush=True)
            model_dict[name] = model

        # Keep ranks aligned before entering DDP constructor in trainer init.
        if world_size > 1:
            if rank == 0:
                print("[STARTUP] entering pre-trainer barrier", flush=True)
            dist.barrier()
            if rank == 0:
                print("[STARTUP] exited pre-trainer barrier", flush=True)

        # Build trainer
        if rank == 0:
            print("[STARTUP] creating trainer", flush=True)
        trainer = getattr(trainers, cfg.trainer.name)(
            model_dict,
            dataset,
            **cfg.trainer.args,
            output_dir=cfg.output_dir,
            load_dir=cfg.load_dir,
            step=cfg.load_ckpt,
        )

        if rank == 0:
            print("[STARTUP] trainer initialized", flush=True)

        # Model summary (after trainer init so requires_grad reflects trainable filtering)
        if rank == 0:
            for name, backbone in model_dict.items():
                model_summary = get_model_summary(backbone)
                print(f'\n\nBackbone: {name}\n' + model_summary)
                with open(os.path.join(cfg.output_dir, f'{name}_model_summary.txt'), 'w') as fp:
                    print(model_summary, file=fp)
            print("[STARTUP] model summary written", flush=True)

        # Train
        if not cfg.tryrun:
            if rank == 0:
                print("[STARTUP] entering trainer.run", flush=True)
            trainer.run()
        elif rank == 0:
            print("[STARTUP] tryrun active; skipping trainer.run", flush=True)

    except Exception:
        # Persist per-rank startup trace to make multi-GPU failures debuggable.
        try:
            os.makedirs(cfg.output_dir, exist_ok=True)
            with open(os.path.join(cfg.output_dir, f'rank{rank:02d}_startup_error.txt'), 'w') as fp:
                fp.write(traceback.format_exc())
        except Exception:
            pass
        raise


if __name__ == '__main__':
    # Arguments and config
    parser = argparse.ArgumentParser()
    ## config
    parser.add_argument('--config', type=str, required=True, help='Experiment config file')
    ## io and resume
    parser.add_argument('--output_dir', type=str, default='', help='Output directory (required unless --resume_dir is set)')
    parser.add_argument('--resume_dir', type=str, default='', help='Resume run directory; forces output_dir/load_dir to this path')
    parser.add_argument('--load_dir', type=str, default='', help='Load directory, default to output_dir')
    parser.add_argument('--ckpt', type=str, default='latest', help='Checkpoint step to resume training, default to latest')
    parser.add_argument('--data_dir', type=str, default='./data/', help='Data directory')
    parser.add_argument('--auto_retry', type=int, default=3, help='Number of retries on error')
    ## debug
    parser.add_argument('--tryrun', action='store_true', help='Try run without training')
    ## multi-node and multi-gpu
    parser.add_argument('--num_nodes', type=int, default=1, help='Number of nodes')
    parser.add_argument('--node_rank', type=int, default=0, help='Node rank')
    parser.add_argument('--num_gpus', type=int, default=-1, help='Number of GPUs per node, default to all')
    parser.add_argument('--master_addr', type=str, default='localhost', help='Master address for distributed training')
    parser.add_argument('--master_port', type=str, default='12345', help='Port for distributed training')
    parser.add_argument("--geo_dataloader_workers", type=int, default=None,
                        help="Override trainer.args.geo_dataloader_workers")
    parser.add_argument("--geo_ovoxel_threads", type=int, default=None,
                        help="Override dataset.args.trellis2_batch_voxelize_workers and ARBOR_GEO_OVOXEL_THREADS")
    parser.add_argument("--max_steps", type=int, default=None,
                        help="Override trainer.args.max_steps (the SS config keeps 1,000,000; the paper model is step 60,000)")
    parser.add_argument("--presampled_latent_dir", type=str, default=None,
                        help="Override dataset.args.presampled_latent_dir (hull decoder). Relative paths "
                             "are resolved inside each dataset root.")
    opt = parser.parse_args()

    # Resume mode: one run directory is both the checkpoint source and the output directory.
    if opt.resume_dir:
        if opt.output_dir and opt.output_dir != opt.resume_dir:
            raise ValueError('--output_dir must match --resume_dir when both are set')
        if opt.load_dir and opt.load_dir != opt.resume_dir:
            raise ValueError('--load_dir must match --resume_dir when both are set')
        opt.output_dir = opt.resume_dir
        opt.load_dir = opt.resume_dir
    else:
        if not opt.output_dir:
            raise ValueError('Either --output_dir or --resume_dir must be provided')
        opt.load_dir = opt.load_dir if opt.load_dir != '' else opt.output_dir

    opt.num_gpus = torch.cuda.device_count() if opt.num_gpus == -1 else opt.num_gpus
    ## Load config
    config = json.load(open(opt.config, 'r'))
    ## Combine arguments and config. CLI values win over the JSON config.
    cfg = edict()
    cfg.update(config)
    cfg.update(opt.__dict__)

    # Optional CLI overrides for geometry-conditioning throughput controls.
    if getattr(opt, "geo_dataloader_workers", None) is not None:
        cfg.setdefault("trainer", {}).setdefault("args", {})["geo_dataloader_workers"] = int(opt.geo_dataloader_workers)
    if getattr(opt, "geo_ovoxel_threads", None) is not None:
        threads = int(opt.geo_ovoxel_threads)
        cfg.setdefault("dataset", {}).setdefault("args", {})["trellis2_batch_voxelize_workers"] = threads
        os.environ["ARBOR_GEO_OVOXEL_THREADS"] = str(threads)
    if getattr(opt, "max_steps", None) is not None:
        cfg.setdefault("trainer", {}).setdefault("args", {})["max_steps"] = int(opt.max_steps)
    if getattr(opt, "presampled_latent_dir", None) is not None:
        cfg.setdefault("dataset", {}).setdefault("args", {})["presampled_latent_dir"] = opt.presampled_latent_dir

    print("\n\nConfig:")
    print('=' * 80)
    print(json.dumps(cfg.__dict__, indent=4))
    print("[RUNTIME] SPCONV_ALGO=%s" % os.environ.get("SPCONV_ALGO"))

    # Prepare output directory
    if cfg.node_rank == 0:
        os.makedirs(cfg.output_dir, exist_ok=True)
        ## Save command and config
        with open(os.path.join(cfg.output_dir, 'command.txt'), 'w') as fp:
            print(' '.join(['python'] + sys.argv), file=fp)
        with open(os.path.join(cfg.output_dir, 'config.json'), 'w') as fp:
            json.dump(config, fp, indent=4)

    # Run
    if cfg.auto_retry == 0:
        cfg = find_ckpt(cfg)
        if cfg.num_gpus > 1:
            mp.spawn(main, args=(cfg,), nprocs=cfg.num_gpus, join=True)
        else:
            main(0, cfg)
    else:
        for rty in range(cfg.auto_retry):
            try:
                cfg = find_ckpt(cfg)
                if cfg.num_gpus > 1:
                    mp.spawn(main, args=(cfg,), nprocs=cfg.num_gpus, join=True)
                else:
                    main(0, cfg)
                break
            except Exception as e:
                print(f'Error: {e}')
                print(f'Retrying ({rty + 1}/{cfg.auto_retry})...')
