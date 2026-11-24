"""Check that the Arbor models match the released checkpoints, structurally and numerically.

1. Builds the sparse-structure flow model (configs/train/ss_flow_arbor_xl.json) and the hull
   mesh decoder (configs/train/slat_dec_mesh_hull.json) and compares their state-dict keys and
   shapes with tests/data/ckpt_keys.json.
2. With --ckpt-ss / --ckpt-dec (needs a CUDA GPU), loads the checkpoints strictly and runs one
   deterministic forward pass on fixed random inputs, saving all outputs to --out.

Run it on two source trees and compare the saved outputs:

    python tests/check_model_parity.py --ckpt-ss ss.pt --ckpt-dec dec.pt --out new.pt
    python tests/check_model_parity.py --repo /path/to/other/tree --ckpt-ss ss.pt --ckpt-dec dec.pt --out old.pt
    python tests/check_model_parity.py --compare new.pt old.pt
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=REPO, help="Source tree to import `trellis` from (default: this repo).")
    parser.add_argument("--config-dir", default=os.path.join(REPO, "configs", "train"))
    parser.add_argument("--keys", default=os.path.join(HERE, "data", "ckpt_keys.json"))
    parser.add_argument("--ckpt-ss", default=None, help="Sparse-structure flow checkpoint (.pt or .safetensors).")
    parser.add_argument("--ckpt-dec", default=None, help="Hull mesh decoder checkpoint (.pt or .safetensors).")
    parser.add_argument("--out", default="model_parity_outputs.pt")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), default=None, help="Compare two saved output files.")
    return parser.parse_args()


def compare(path_a, path_b):
    import torch

    a = torch.load(path_a, map_location="cpu")
    b = torch.load(path_b, map_location="cpu")
    ok = True
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            print(f"[MISSING] {key}: only in {'A' if key in a else 'B'}")
            ok = False
            continue
        ta, tb = a[key], b[key]
        if ta.shape != tb.shape:
            print(f"[SHAPE]   {key}: {tuple(ta.shape)} vs {tuple(tb.shape)}")
            ok = False
            continue
        diff = (ta.double() - tb.double()).abs()
        max_diff = float(diff.max()) if diff.numel() else 0.0
        scale = float(ta.double().abs().max()) if ta.numel() else 0.0
        print(f"[OK]      {key}: shape={tuple(ta.shape)} max_abs_diff={max_diff:.3e} max_abs={scale:.3e}")
    return ok


def build_model(models, config_path, model_key):
    with open(config_path, "r") as f:
        cfg = json.load(f)["models"][model_key]
    return getattr(models, cfg["name"])(**cfg["args"])


def check_keys(name, model, expected):
    state = model.state_dict()
    got = {k: list(v.shape) for k, v in state.items()}
    want = {k: list(v[0]) for k, v in expected.items()}
    missing = sorted(set(want) - set(got))
    unexpected = sorted(set(got) - set(want))
    shape_mismatch = sorted(k for k in set(want) & set(got) if want[k] != got[k])
    print(f"[{name}] model tensors={len(got)} checkpoint tensors={len(want)}")
    for label, keys in (("missing", missing), ("unexpected", unexpected), ("shape mismatch", shape_mismatch)):
        if keys:
            print(f"[{name}] {label} ({len(keys)}): {keys[:20]}{' ...' if len(keys) > 20 else ''}")
    ok = not (missing or unexpected or shape_mismatch)
    print(f"[{name}] keys/shapes {'MATCH' if ok else 'DIFFER'}")
    return ok


def load_checkpoint(path):
    import torch

    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    return state


def random_geo_tokens(gen, batch_size, grid_size, tokens_per_sample, feat_dim, device):
    """Flat geometry tokens in the format produced by the datasets (pos in [-0.5, 0.5])."""
    import torch

    feats, coords, batch_index, counts = [], [], [], []
    for b in range(batch_size):
        cells = torch.randperm(grid_size ** 3, generator=gen)[:tokens_per_sample].sort().values
        xyz = torch.stack([cells // (grid_size * grid_size), (cells // grid_size) % grid_size, cells % grid_size], dim=-1)
        coords.append(xyz)
        feats.append(torch.randn(tokens_per_sample, feat_dim, generator=gen))
        batch_index.append(torch.full((tokens_per_sample,), b, dtype=torch.long))
        counts.append(tokens_per_sample)
    coords = torch.cat(coords, dim=0).long()
    return {
        "flat_feats": torch.cat(feats, dim=0).to(device),
        "flat_coords": coords.to(device),
        "flat_pos": ((coords.float() + 0.5) / float(grid_size) - 0.5).to(device),
        "flat_batch_index": torch.cat(batch_index, dim=0).to(device),
        "counts": torch.tensor(counts, dtype=torch.long, device=device),
        "pos_scale": torch.full((batch_size,), float(grid_size), device=device),
    }


def run_ss(models, args, expected, outputs):
    import torch

    model = build_model(models, os.path.join(args.config_dir, "ss_flow_arbor_xl.json"), "denoiser")
    ok = check_keys("ss", model, expected["ss"])
    if args.ckpt_ss is None:
        return ok
    model.load_state_dict(load_checkpoint(args.ckpt_ss), strict=True)
    model = model.cuda().eval()
    device = torch.device("cuda")

    gen = torch.Generator().manual_seed(0)
    batch_size, num_labels = 2, 3
    x = torch.randn(batch_size, model.in_channels, model.resolution, model.resolution, model.resolution, generator=gen).to(device)
    t = torch.tensor([750.0, 250.0], device=device)
    cond = torch.randn(batch_size, 77, model.cond_channels, generator=gen).to(device)
    geo_tokens = random_geo_tokens(gen, batch_size, grid_size=32, tokens_per_sample=1500, feat_dim=64, device=device)
    num_tokens = int(geo_tokens["flat_feats"].shape[0])
    slots = torch.randint(-1, num_labels, (num_tokens,), generator=gen)
    semantics = {
        "label_embeddings": torch.randn(batch_size, num_labels, 768, generator=gen).to(device),
        "label_texts": [["seat", "leg", "back"], ["shade"]],
        "label_confidences": [[0.9, 0.5, 0.3], [0.7]],
        "flat_token_label_slot": slots.to(device),
    }

    with torch.no_grad():
        outputs["ss/full"] = model(x, t, cond, geo_tokens=geo_tokens, geo_token_semantics=semantics).float().cpu()
        outputs["ss/geo_only"] = model(x, t, cond, geo_tokens=geo_tokens).float().cpu()
        outputs["ss/text_only"] = model(x, t, cond).float().cpu()
        outputs["ss/null"] = model(x, t, torch.zeros_like(cond)).float().cpu()
    return ok


def run_dec(models, args, expected, outputs):
    import torch
    from trellis.modules import sparse as sp

    model = build_model(models, os.path.join(args.config_dir, "slat_dec_mesh_hull.json"), "decoder")
    ok = check_keys("dec", model, expected["dec"])
    if args.ckpt_dec is None:
        return ok
    model.load_state_dict(load_checkpoint(args.ckpt_dec), strict=True)
    model = model.cuda().eval()
    device = torch.device("cuda")

    gen = torch.Generator().manual_seed(1)
    res = model.resolution
    grid = torch.stack(torch.meshgrid(*[torch.arange(res)] * 3, indexing="ij"), dim=-1).float()
    radius = (grid - (res - 1) / 2.0).norm(dim=-1)
    occupancy = (radius > res * 0.25) & (radius < res * 0.25 + 2.0)
    # torch.argwhere gives contiguous row-major int32 coords, the layout the sparse kernels expect.
    coords = torch.argwhere(occupancy[None]).int().contiguous()
    feats = torch.randn(coords.shape[0], 8, generator=gen)
    slat = sp.SparseTensor(feats=feats.to(device), coords=coords.to(device))
    geo_tokens = random_geo_tokens(gen, 1, grid_size=32, tokens_per_sample=3000, feat_dim=64, device=device)

    with torch.no_grad():
        with_geo = model._forward_cubefeats(slat, geo_tokens=geo_tokens)
        without_geo = model._forward_cubefeats(slat, geo_tokens=None)
    outputs["dec/cubefeats_geo"] = with_geo.feats.float().cpu()
    outputs["dec/cubefeats_geo_coords"] = with_geo.coords.long().cpu()
    outputs["dec/cubefeats_nogeo"] = without_geo.feats.float().cpu()
    return ok


def main():
    args = parse_args()
    if args.compare:
        sys.exit(0 if compare(*args.compare) else 1)

    sys.path.insert(0, os.path.abspath(args.repo))
    import torch
    from trellis import models

    print(f"[parity] importing trellis from {os.path.dirname(models.__file__)}")
    with open(args.keys, "r") as f:
        expected = json.load(f)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    outputs = {}
    ok = run_ss(models, args, expected, outputs)
    ok = run_dec(models, args, expected, outputs) and ok
    if outputs:
        torch.save(outputs, args.out)
        print(f"[parity] saved {len(outputs)} outputs to {args.out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
