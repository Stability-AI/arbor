# Training data

Arbor trains on three datasets in the TRELLIS dataset layout:

| Dataset | Folder name used in the configs | Source |
|---|---|---|
| ABO | `abo` | Amazon Berkeley Objects |
| HSSD | `hssd` | Habitat Synthetic Scenes |
| Objaverse-XL, Sketchfab subset | `objaversexl_sketchfab` | Objaverse-XL |

The folder names matter: the SS config balances its snapshot set by folder name
(`snapshot_metric_root_counts`, `snapshot_fixed_rank_instances`). Name the three roots
`abo`, `hssd` and `objaversexl_sketchfab`, or edit those two config keys.

On top of the TRELLIS layout, Arbor adds PartSAM part segmentations, a reduced copy of each
segmented mesh (`segments_v2`), per-part semantic labels from a vision-language model, and,
for the hull decoder only, pre-sampled SLAT latents.

All scripts live in `scripts/prepare_data/`. Run them from that folder (they import the dataset
modules in `datasets/` and the shared `utils.py` by relative name).

## Directory layout per dataset root

```
<root>/
  metadata.csv                      one row per object (sha256, captions, aesthetic_score, ...)
  raw/                              downloaded source files
  renders/<sha256>/                 150 Blender views, transforms.json, mesh.ply (normalized mesh)
  voxels/<sha256>.ply               64^3 occupied voxels
  features/dinov2_vitl14_reg/<sha256>.npz
  ss_latents/ss_enc_conv3d_16l8_fp16/<sha256>.npz                     SS model target
  latents/dinov2_vitl14_reg_slat_enc_swin8_B_64l8_fp16/<sha256>.npz   SLAT latents (hull decoder)
  segments/<sha256>.ply             PartSAM output: mesh with one color per part
  segments_v2/<sha256>.ply          segments reduced to at most 50k faces, part colors kept
  semantic_regions/<sha256>.json    per-part labels (sidecar read by the SS dataset)
  slat_presampled/<sha256>.npz      SLAT latents sampled on the GT structure (hull decoder)
```

`metadata.csv` columns the training code reads:

| Column | Written by | Used by |
|---|---|---|
| `sha256`, `captions`, `aesthetic_score`, `local_path` | `build_metadata.py` (from the TRELLIS metadata) | both |
| `ss_latent_ss_enc_conv3d_16l8_fp16` | `build_metadata.py` after `encode_ss_latent.py` | SS model |
| `latent_dinov2_vitl14_reg_slat_enc_swin8_B_64l8_fp16`, `num_voxels` | `build_metadata.py` after `encode_latent.py` | hull decoder |
| `segmented_v2_available`, `segmented_v2_path` | `build_metadata.py --from_file` after `segment_reduction.py` | SS model (`mesh_source_mode=segmented_v2`) |
| `semantic_regions_available`, `semantic_regions_path` | `build_metadata.py --from_file` after `build_semantic_regions.py` | SS model (semantic part labels) |

Both configs keep objects with `aesthetic_score >= 4.5`.

## Steps, in order

The commands use ABO. For HSSD use `HSSD`; for Objaverse-XL use
`ObjaverseXL --source sketchfab`. Run `build_metadata.py` again after every step; it merges the
per-rank records each step writes.

### 1. TRELLIS layout (from the TRELLIS toolkit)

```
cd scripts/prepare_data
python build_metadata.py ABO --output_dir ../../datasets/abo
python download.py ABO --output_dir ../../datasets/abo
python build_metadata.py ABO --output_dir ../../datasets/abo
python render.py ABO --output_dir ../../datasets/abo          # Blender 3.0.1, set BLENDER_INSTALLATION_PATH
python build_metadata.py ABO --output_dir ../../datasets/abo
python voxelize.py ABO --output_dir ../../datasets/abo
python build_metadata.py ABO --output_dir ../../datasets/abo
python encode_ss_latent.py --output_dir ../../datasets/abo     # SS model target latents
python build_metadata.py ABO --output_dir ../../datasets/abo
```

The hull decoder also needs DINOv2 features and SLAT latents:

```
python extract_feature.py --output_dir ../../datasets/abo
python build_metadata.py ABO --output_dir ../../datasets/abo
python encode_latent.py --output_dir ../../datasets/abo
python build_metadata.py ABO --output_dir ../../datasets/abo
```

`render.py` downloads Blender to `BLENDER_INSTALLATION_PATH` (default `/tmp`) on first use.
Every GPU script takes `--rank` and `--world_size` to split the work.

### 2. PartSAM segmentation

Clone PartSAM, set up its own Python environment and download its checkpoint. Then:

```
python segment.py ABO --output_dir ../../datasets/abo \
    --partsam_repo /path/to/PartSAM --partsam_python /path/to/partsam-env/bin/python
python build_metadata.py ABO --output_dir ../../datasets/abo --from_file
```

This writes `segments/<sha256>.ply`: the normalized mesh from `renders/<sha256>/mesh.ply`, with
every face colored by its part.

### 3. Reduced segmented meshes (`segmented_v2`)

```
python segment_reduction.py ABO --output_dir ../../datasets/abo --max_faces 50000
python build_metadata.py ABO --output_dir ../../datasets/abo --from_file
```

This writes `segments_v2/<sha256>.ply`, at most 50k faces, with every part color kept. The SS
dataset loads these meshes (`mesh_source_mode=segmented_v2`) and builds part-based hull
constraints from the colors.

### 4. Semantic part labels

Serve Qwen3-VL-8B behind an OpenAI-compatible endpoint, for example with vLLM:

```
vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8125 --limit-mm-per-prompt '{"image": 16}'
```

Then:

```
python build_semantic_regions.py ABO --output_dir ../../datasets/abo \
    --vlm_api_base http://127.0.0.1:8125/v1 --refine_low_confidence --disable_query_images
python build_metadata.py ABO --output_dir ../../datasets/abo --from_file
```

For each object the model first proposes a label vocabulary from the captions and four renders,
then picks one label (or none) for each PartSAM region. The result is
`semantic_regions/<sha256>.json`. The SS dataset reads, per region, `segment_rgb`,
`canonical_phrase` and `canonical_confidence`, and keeps labels with confidence of at least 0.24
(`semantic_region_min_confidence`).

### 5. Pre-sampled SLAT latents (hull decoder only)

Run after steps 1 to 4 on all three roots. One SLAT sample per training object, on its GT
structure, with the TRELLIS-text-xlarge SLAT stage:

```
cd ../..
python scripts/prepare_data/presample_slat_latents.py \
    --config configs/train/slat_dec_mesh_hull.json \
    --data_dir datasets/abo,datasets/hssd,datasets/objaversexl_sketchfab
```

It writes `<root>/slat_presampled/<sha256>.npz` (the folder name comes from
`presampled_latent_dir` in the config). Use `--shard i --num_shards n` to split the work;
finished files are skipped.
