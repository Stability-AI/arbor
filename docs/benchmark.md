# Benchmark

The paper's main table scores Arbor on two benchmark splits built on [Toys4k](https://github.com/rehg-lab/lowshot-shapebias/tree/main/toys4k) objects.
This folder of the release lets you generate outputs for both splits with the released model and score them with the
same metrics, so you get the paper's Arbor numbers back.

## The two splits

| split | objects | what it is | avoid | touch |
|---|---|---|---|---|
| `manual` | 32 | Constraint sets drawn by an artist in Blender, one per object: a hull (the surfaces the object should cover, with part names), optional avoid volumes and touch patches. | 12 objects | 7 objects |
| `auto` | 128 | Constraint sets generated procedurally from the objects: hull patches cut from the surface, carved avoid volumes and planar touch patches (each touch patch with a forbidden region just beyond it). | 64 objects | 63 objects |

Each split lives in `benchmark/<split>/`: `samples.jsonl` (one line per object) and one folder per object with the
constraint meshes as PLY, in Arbor's object frame (z-up, inside the cube [-0.5, 0.5]³). Per object:

| field | meaning |
|---|---|
| `id` | Toys4k sha256 of the source object |
| `prompt`, `seed` | the prompt and the generation seed used for the paper numbers |
| `hull` | hull meshes (geometry the object should cover) |
| `labels` | part labels: `{mesh, text}`; the mesh only marks a region of the hull, it is not added to the hull |
| `avoidance` | avoid volumes |
| `touch`, `touch_forbidden` | touch patches and, per patch, the forbidden region behind it (`null` on the manual split) |
| `gt.solid_voxels_r64` | ground-truth solid voxel count for the volume term (ground-truth meshes are not shipped) |

The two splits take 140 MB (manual 36 MB, auto 104 MB).

## Metrics

Every term is computed per object and lies in [0, 1].

| term | in one sentence |
|---|---|
| **Hull** | Share of the hull's surface voxels (64³ grid) that the generated surface also occupies. |
| **Avoid** | How deep the object reaches into the avoid volume: 1 if at most 0.1% of 200,000 surface points lie deeper than 1/128 (half a 64³ voxel), falling linearly to 0 when that depth reaches the deepest point of the volume. |
| **PR** (prompt retrieval) | Four grey normal-shaded renders of the object are embedded with CLIP ViT-L/14 and the object's own prompt is ranked among all prompts of the split; PR = 2·(share of other prompts ranked below) − 1, floored at 0, so chance is 0 and a top rank is 1. |
| **Vol** | Smaller over larger of the object's and the ground truth's solid voxel counts (64³, surface voxels closed and hole-filled). |
| **Ctrl** (Control Score) | Harmonic mean of the object's terms (Hull, Avoid if the object has an avoid volume, PR, Vol); any zero term makes it 0. The split score is the mean over objects, with a 95% bootstrap interval (10,000 resamples over objects). |
| avoid respected | Share of avoid objects with at most 0.1% of the surface deeper than 1/128 in the avoid volume. |
| touch respected | Share of touch objects where every patch is reached within 1/64 and no more than 0.1% of the surface goes more than 1/64 past the patch into its forbidden region (manual split: reach only). |

Touch is reported next to Ctrl but is not part of it.

## Commands

Generate (one GPU; use `--shard i/N` to split a run over N GPUs):

```bash
python scripts/benchmark/generate.py --split manual --out outputs/benchmark/manual
python scripts/benchmark/generate.py --split auto   --out outputs/benchmark/auto
```

This writes `outputs/benchmark/<split>/<id>/mesh.ply` with each object's prompt, constraints and seed.
`mesh.ply` is scored as written (no re-centring or re-scaling).

Score:

```bash
python scripts/benchmark/score.py \
    --pred manual=outputs/benchmark/manual --pred auto=outputs/benchmark/auto \
    --out outputs/benchmark/scores.json
```

The geometry terms run on CPU (`--workers`, default half the cores). PR renders four views per object, with
nvdiffrast on a GPU when available (the paper's renderer) and otherwise with a CPU ray caster, then runs CLIP.
A missing `mesh.ply` is scored as an empty object, never skipped.

Scoring code: `arbor/benchmark/` (`data.py`, `metrics.py`, `retrieval.py`, `report.py`).

## Expected numbers

Arbor (released model: Arbor-XL, 60k steps, with the hull decoder), benchmark seeds.

| split | n | Ctrl [95% CI] | Hull | Avoid (n) | PR | Vol | avoid respected | touch respected (n) |
|---|---|---|---|---|---|---|---|---|
| manual | 32 | 0.763 [0.668, 0.847] | 0.899 | 1.000 (12) | 0.933 | 0.700 | 1.000 | 0.857 (7) |
| auto | 128 | 0.925 [0.902, 0.942] | 0.950 | 0.999 (64) | 0.946 | 0.904 | 0.969 | 0.921 (63) |

How these were checked: `score.py` run on the paper's own output meshes reproduces every term above for every
object (hull, avoid, volume, avoid/touch respected identical; PR identical when scored on the paper's renders).
With the CPU renderer, the renders differ from the paper's GPU renders by 0.04 grey levels on average, which moves
PR by one rank position on 6 of the 128 auto objects and on none of the manual objects; split means are unchanged
at three decimals (auto Ctrl 0.9248 vs 0.9247). Scoring both splits took about 3 minutes on a 64-core CPU node.

A freshly generated set differs slightly from the table, because GPU kernels are not bit-exact across hardware and
library versions. This is what a fresh install of this repository gave with the released weights and the commands
above (one H200, CPU renderer for PR):

| split | n | Ctrl [95% CI] | Hull | Avoid (n) | PR | Vol | avoid respected | touch respected (n) |
|---|---|---|---|---|---|---|---|---|
| manual | 32 | 0.766 [0.671, 0.849] | 0.903 | 1.000 (12) | 0.942 | 0.693 | 1.000 | 0.857 (7) |
| auto | 128 | 0.925 [0.903, 0.943] | 0.951 | 0.998 (64) | 0.947 | 0.904 | 0.969 | 0.921 (63) |

Every split mean lies within 0.01 of the paper value, well inside the confidence interval. Generation took about
25 s per object.

## Ground-truth meshes

Not shipped yet (Toys4k licence to be checked) and not needed for scoring. `scripts/benchmark/fetch_toys4k_gt.py`
documents how they are made from Toys4k (TRELLIS render-toolkit normalisation: longest side scaled to 1, centred
at the origin, z-up) and checks rebuilt meshes against the stored voxel counts.
