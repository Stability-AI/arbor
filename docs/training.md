# Training

The release trains two models. Both start from public TRELLIS weights and train only the new
geometry layers; the TRELLIS backbone stays frozen. Prepare the data first (see `docs/data.md`).

| Model | Config | What it trains |
|---|---|---|
| Arbor SS model | `configs/train/ss_flow_arbor_xl.json` | Geometry adapters, router and semantic part layers on top of TRELLIS-text-xlarge sparse-structure flow |
| Hull decoder | `configs/train/slat_dec_mesh_hull.json` | Geometry adapters in the TRELLIS SLAT mesh decoder, so the decoded mesh follows the hull |

Pretrained weights are Hugging Face ids and download on first use:
`microsoft/TRELLIS-text-xlarge`, `microsoft/TRELLIS-image-large`, `microsoft/TRELLIS.2-4B`
(frozen constraint encoder) and `openai/clip-vit-large-patch14`.

## Hardware and schedule used for the paper

| | Arbor SS model | Hull decoder |
|---|---|---|
| GPUs | 8x H200, one node | 8x H200, one node |
| Steps | 60,000 | 12,000 |
| Batch | 4 per GPU (32 total) | 2 per GPU (16 total) |
| Optimizer | AdamW, lr 1e-4, EMA 0.9999, fp16 | AdamW, lr 1e-4, EMA 0.9999, fp16 |
| Wall time | about 80 hours (roughly 5 s per step, snapshots included) | not recorded |

The paper run was configured for 1,000,000 steps and stopped at 60,000; the learning rate is constant
(no schedule), so the released config sets `max_steps: 60000`, which gives the same run.

Each training step encodes the constraint meshes with the frozen TRELLIS.2 encoder inside the
trainer, and the dataloader voxelizes constraint meshes on the CPU. Give each run plenty of CPU
cores (the paper runs had 64 cores per 8-GPU node); with too few, the GPUs wait for data.

## Commands

Arbor SS model:

```
python train.py --config configs/train/ss_flow_arbor_xl.json \
    --data_dir datasets/abo,datasets/hssd,datasets/objaversexl_sketchfab \
    --output_dir outputs/ss_flow_arbor_xl
```

Hull decoder (needs `slat_presampled/` in every root, see `docs/data.md` step 5):

```
python train.py --config configs/train/slat_dec_mesh_hull.json \
    --data_dir datasets/abo,datasets/hssd,datasets/objaversexl_sketchfab \
    --output_dir outputs/slat_dec_mesh_hull
```

`train.py` uses every visible GPU (`--num_gpus` to change). For several nodes use
`--num_nodes`, `--node_rank`, `--master_addr` and `--master_port`.

Useful overrides:

| Flag | Effect |
|---|---|
| `--max_steps N` | Stop after N steps |
| `--geo_dataloader_workers N` | Dataloader worker processes (spawn); the configs use 4 (SS) and 8 (decoder) |
| `--geo_ovoxel_threads N` | Threads for constraint mesh voxelization per batch; the configs use 4 |
| `--presampled_latent_dir DIR` | Hull decoder only. A relative path is looked up inside each dataset root; an absolute path is one flat folder for all roots |
| `--tryrun` | Build dataset, models and trainer, then exit |

## Resume

```
python train.py --config configs/train/ss_flow_arbor_xl.json \
    --data_dir datasets/abo,datasets/hssd,datasets/objaversexl_sketchfab \
    --resume_dir outputs/ss_flow_arbor_xl --max_steps 60000
```

`--resume_dir` makes the run directory both the checkpoint source and the output directory. Training
continues from the latest `ckpts/misc_step*.pt` (or `--ckpt <step>`), including optimizer, EMA, loss
scale and data sampler state. TensorBoard keeps writing to the same `tb_logs/`.

## Outputs

```
<output_dir>/
  config.json, command.txt
  ckpts/<model>_step<N>.pt, <model>_ema0.9999_step<N>.pt, misc_step<N>.pt
  samples/<step>/                snapshot images and metrics_<step>.json
  tb_logs/                       TensorBoard
  log.txt                        all logged scalars, one JSON line per step
  metric_descriptions.json       what each snapshot metric means
```

Checkpoints are written every 1,000 steps (SS) and every 500 steps (decoder). Use the EMA
weights for inference.

## What TensorBoard shows

Arbor SS model:

- `loss/mse`: flow-matching loss; `loss/bin_<i>/mse`: the same, split into ten timestep bins.
- `status/grad_norm`, `grad_clip/*`, `log_scale`: gradient norm, adaptive clipping and fp16 loss scale.
- `perf/*`: seconds per step for data loading, forward/backward, optimizer, and inside the data
  path (mesh loading, constraint sampling, voxelization, TRELLIS.2 encoding).
- `perf/data/semantic_*`, `perf/data/constraint_has_*`: how often samples carry semantic labels,
  avoidance and touchable constraints.
- Every 500 steps, a snapshot on a fixed set of 72 objects (24 per dataset, fixed prompts,
  constraints and noise). `eval/constraint_geo_*` and `eval/constraint_nogeo_*` are constraint
  metrics with and without geometry conditioning on the same noise; `eval/constraint_gain_*`,
  `eval/avoidance_*` and `eval/touchable_*` compare the two. `eval/comparison_all_geometry`
  shows input mesh, constraint, prediction with and without geometry side by side.

Hull decoder:

- `loss/*`: mask, depth, normal (L1, SSIM, LPIPS), TSDF and regularization terms.
- Every 1,000 steps: renders of ground truth, decoded mesh with and without geometry tokens,
  multi-view normals, and `eval/mesh_geo_*` / `eval/mesh_nogeo_*` hull-following metrics.

## Snapshot guidance

Snapshot sampling uses the TRELLIS two-branch classifier-free guidance,
`(1 + s) * cond - s * uncond`, where the unconditional branch drops both text and geometry.
Defaults: `snapshot_cfg_strength=3.0`, `snapshot_cfg_interval=[0.0, 1.0]`,
`snapshot_rescale_t=1.0`, 50 steps. The paper runs drew their snapshots with an older guidance
that split text and geometry into four branches, so snapshot images and `eval/*` numbers from a
new run are not directly comparable to the paper logs. This affects only snapshots; the training
loss and the text/geometry dropout (0.1 each) are unchanged.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `SPCONV_ALGO` | `implicit_gemm` | Sparse-conv algorithm: `implicit_gemm` (used for the paper runs), `auto`, `native`, `mask_implicit_gemm`. `auto` can autotune differently per rank and stall multi-GPU runs |
| `ARBOR_GEO_OVOXEL_THREADS` | unset | Voxelization threads when `trellis2_batch_voxelize_workers` is not set in the config (both configs set it to 4) |
| `ARBOR_USE_VENDORED_OVOXEL` | unset | Set to `0` to use an installed `o_voxel` instead of the build in `third_party/o_voxel` |
| `ARBOR_DIST_TIMEOUT_MIN` | `120` | NCCL process-group timeout in minutes |
| `OMP_NUM_THREADS` and other BLAS thread counts | `1` | Set per rank by `train.py` unless you set them yourself |
