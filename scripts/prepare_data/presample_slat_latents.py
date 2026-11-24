#!/usr/bin/env python3
"""Pre-sample SLAT latents for training the geometry-adapter mesh decoder.

For every training instance of a decoder config (same filters and hold-out split as training),
sample one structured latent on the object's GT 64^3 structure with the SLAT stage of the
generation pipeline (``TrellisTextTo3DPipeline.sample_slat`` of ``--pipeline``, its default sampler
parameters, one of the object's captions). Saves ``<sha256>.npz`` with ``coords`` (the GT latent
coords, same order) and ``feats`` (raw latent space, like the GT latent files), which
``Slat2RenderGeoConstraint(presampled_latent_dir=...)`` loads in place of the GT features.

Output location: by default ``<root>/<presampled_latent_dir>/`` inside every dataset root, with
``presampled_latent_dir`` taken from the config (``slat_presampled`` in
configs/train/slat_dec_mesh_hull.json). ``--out_dir`` writes all roots into one flat directory
instead; pass the same absolute path as ``--presampled_latent_dir`` to train.py.

Sharded (``--shard i --num_shards n``) and resumable (existing files are skipped).

    python scripts/prepare_data/presample_slat_latents.py \
        --config configs/train/slat_dec_mesh_hull.json \
        --data_dir datasets/ABO,datasets/HSSD,datasets/ObjaverseXL_sketchfab
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from easydict import EasyDict as edict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def load_captions(roots):
    captions = {}
    for root in roots:
        meta = pd.read_csv(os.path.join(root, "metadata.csv"), usecols=lambda c: c in ("sha256", "captions"))
        for sha, cap in zip(meta["sha256"], meta.get("captions", [None] * len(meta))):
            if isinstance(cap, str) and cap.strip():
                try:
                    parsed = json.loads(cap)
                except json.JSONDecodeError:
                    parsed = [cap]
                parsed = [c for c in (parsed if isinstance(parsed, list) else [parsed]) if isinstance(c, str) and c]
                if parsed:
                    captions[(root, sha)] = parsed
    return captions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="decoder training config (instance list, filters, hold-out split)")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--pipeline", default="microsoft/TRELLIS-text-xlarge")
    ap.add_argument("--out_dir", default="", help="one flat output directory (default: <root>/<presampled_latent_dir>)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--limit", type=int, default=0, help="only the first N instances of this shard")
    args = ap.parse_args()

    from trellis import datasets
    from trellis.pipelines import TrellisTextTo3DPipeline

    cfg = edict(json.load(open(args.config)))
    dargs = dict(cfg.dataset.args)
    dargs.pop("roots", None)
    rel_dir = dargs.pop("presampled_latent_dir", None) or "slat_presampled"
    dargs["holdout_split"] = "train"
    dataset = getattr(datasets, cfg.dataset.name)(args.data_dir, **dargs)
    instances = sorted(dataset.instances)

    def out_dir_for(root):
        return args.out_dir if args.out_dir else os.path.join(root, rel_dir)

    for root in sorted({r for r, _ in instances}):
        os.makedirs(out_dir_for(root), exist_ok=True)
    mine = [x for k, x in enumerate(instances) if k % args.num_shards == args.shard]
    todo = [x for x in mine if not os.path.exists(os.path.join(out_dir_for(x[0]), f"{x[1]}.npz"))]
    if args.limit:
        todo = todo[: args.limit]
    roots = sorted({r for r, _ in instances})
    captions = load_captions(roots)
    print(f"[presample] shard {args.shard}/{args.num_shards}: {len(mine)} instances, {len(todo)} to do, "
          f"captions for {sum((r, s) in captions for r, s in mine)}/{len(mine)}", flush=True)

    pipe_path = args.pipeline
    if not os.path.isdir(pipe_path):
        # Resolve the hub id to a local snapshot: the pipeline's per-model ckpt paths are
        # relative to the repository root.
        from huggingface_hub import snapshot_download

        pipe_path = snapshot_download(args.pipeline)
    print(f"[presample] pipeline files {pipe_path}", flush=True)
    # Only the SLAT flow model, the pipeline's SLAT sampler/params/normalization and text encoder.
    # (TrellisTextTo3DPipeline.from_pretrained would also load the SS flow into Arbor's modified class.)
    from trellis import models as trellis_models
    from trellis.pipelines import samplers

    pargs = json.load(open(os.path.join(pipe_path, "pipeline.json")))["args"]
    spec = pargs["slat_sampler"]
    flow_ref = os.path.join(pipe_path, pargs["models"]["slat_flow_model"])
    pipe = TrellisTextTo3DPipeline(
        models={"slat_flow_model": trellis_models.from_pretrained(flow_ref).cuda().eval()},
        sparse_structure_sampler=None,
        slat_sampler=getattr(samplers, spec["name"])(**dict(spec.get("args", {}))),
        slat_normalization=dict(pargs["slat_normalization"]),
        text_cond_model=pargs["text_cond_model"],
    )
    pipe.slat_sampler_params = dict(spec.get("params", {}))
    print(f"[presample] pipeline {args.pipeline}, slat sampler {type(pipe.slat_sampler).__name__} "
          f"{json.dumps(pipe.slat_sampler_params)}", flush=True)
    json.dump({"pipeline": args.pipeline, "slat_sampler": type(pipe.slat_sampler).__name__,
               "slat_sampler_params": pipe.slat_sampler_params, "seed": args.seed, "config": args.config},
              open(os.path.join(out_dir_for(todo[0][0]) if todo else (args.out_dir or "."),
                                f"_meta_shard{args.shard:02d}.json"), "w"), indent=2)

    t0, done, no_caption = time.time(), 0, 0
    for b in range(0, len(todo), args.batch_size):
        batch = todo[b: b + args.batch_size]
        coords, prompts, gts = [], [], []
        for i, (root, sha) in enumerate(batch):
            gt = dataset._get_latent(root, sha)
            caps = captions.get((root, sha))
            if not caps:
                no_caption += 1
                caps = [""]
            prompts.append(caps[stable_int(sha) % len(caps)])
            c = gt["coords"].int()
            coords.append(torch.cat([torch.full((c.shape[0], 1), i, dtype=torch.int32), c], dim=1))
            gts.append(gt)
        torch.manual_seed(args.seed + stable_int(batch[0][1]))
        with torch.no_grad():
            cond = pipe.get_cond(prompts)
            cond["neg_cond"] = cond["neg_cond"].expand(len(prompts), -1, -1)
            slat = pipe.sample_slat(cond, torch.cat(coords).cuda())
        for i, (root, sha) in enumerate(batch):
            feats = slat.feats[slat.layout[i]].float().cpu().numpy()
            out_coords = slat.coords[slat.layout[i], 1:].int().cpu().numpy()
            if not np.array_equal(out_coords, gts[i]["coords"].numpy()):
                raise RuntimeError(f"{sha}: sampled latent coords differ from the GT latent coords")
            out_dir = out_dir_for(root)
            tmp = os.path.join(out_dir, f".{sha}.tmp.npz")
            np.savez(tmp, coords=out_coords.astype(np.int32),
                     feats=feats.astype(np.float32), prompt=np.array(prompts[i]))
            os.replace(tmp, os.path.join(out_dir, f"{sha}.npz"))
        done += len(batch)
        if (b // args.batch_size) % 10 == 0:
            el = time.time() - t0
            print(f"[presample] {done}/{len(todo)} in {el:.0f}s ({el / done:.1f}s/object), "
                  f"no caption {no_caption}", flush=True)
    print(f"[presample] shard {args.shard} finished: {done} written, no caption {no_caption}, "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
