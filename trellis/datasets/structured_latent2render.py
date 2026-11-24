import os
from typing import Optional, Sequence
from PIL import Image
import json
import time
import numpy as np
import open3d as o3d
import torch
import utils3d.torch
from ..modules.sparse.basic import SparseTensor
from .components import StandardDatasetBase
from .geometry import GeometryMeshMixin, GeometryMeshVisMixin
from .geometry_constraints import GeometryConstraintMixin, GeometryConstraintVisMixin
from .geometry_constraint_latent_base import GeometryConstraintLatentMixin
from .geometry_constraint_surface_eval import GeometryConstraintSurfaceEvalMixin
from .geometry_token_conditioning import GeometryTokenConditioningMixin
from .structured_latent import SLatMeshEvalMixin


class SLat2Render(StandardDatasetBase):
    """
    Dataset for Structured Latent and rendered images.
    
    Args:
        roots (str): paths to the dataset
        image_size (int): size of the image
        latent_model (str): latent model name
        min_aesthetic_score (float): minimum aesthetic score
        max_num_voxels (int): maximum number of voxels
    """
    def __init__(
        self,
        roots: str,
        image_size: int,
        latent_model: str,
        min_aesthetic_score: float = 5.0,
        max_num_voxels: int = 32768,
    ):
        self.image_size = image_size
        self.latent_model = latent_model
        self.min_aesthetic_score = min_aesthetic_score
        self.max_num_voxels = max_num_voxels
        self.value_range = (0, 1)
        
        super().__init__(roots, load_proxy_mode="num_voxels")
        
    def filter_metadata(self, metadata):
        stats = {}
        metadata = metadata[metadata[f'latent_{self.latent_model}']]
        stats['With latent'] = len(metadata)
        metadata = metadata[metadata['aesthetic_score'] >= self.min_aesthetic_score]
        stats[f'Aesthetic score >= {self.min_aesthetic_score}'] = len(metadata)
        metadata = metadata[metadata['num_voxels'] <= self.max_num_voxels]
        stats[f'Num voxels <= {self.max_num_voxels}'] = len(metadata)
        return metadata, stats

    def _get_image(self, root, instance):
        with open(os.path.join(root, 'renders', instance, 'transforms.json')) as f:
            metadata = json.load(f)
        n_views = len(metadata['frames'])
        view = np.random.randint(n_views)
        metadata = metadata['frames'][view]
        fov = metadata['camera_angle_x']
        intrinsics = utils3d.torch.intrinsics_from_fov_xy(torch.tensor(fov), torch.tensor(fov))
        c2w = torch.tensor(metadata['transform_matrix'])
        c2w[:3, 1:3] *= -1
        extrinsics = torch.inverse(c2w)

        image_path = os.path.join(root, 'renders', instance, metadata['file_path'])
        image = Image.open(image_path)
        alpha = image.getchannel(3)
        image = image.convert('RGB')
        image = image.resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)
        alpha = alpha.resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)
        image = torch.tensor(np.array(image)).permute(2, 0, 1).float() / 255.0
        alpha = torch.tensor(np.array(alpha)).float() / 255.0
        
        return {
            'image': image,
            'alpha': alpha,
            'extrinsics': extrinsics,
            'intrinsics': intrinsics,
        }
    
    def _get_latent(self, root, instance):
        data = np.load(os.path.join(root, 'latents', self.latent_model, f'{instance}.npz'))
        coords = torch.tensor(data['coords']).int()
        feats = torch.tensor(data['feats']).float()
        return {
            'coords': coords,
            'feats': feats,
        }

    @torch.no_grad()
    def visualize_sample(self, sample: dict):
        return sample['image']

    @staticmethod
    def _collate_sparse_latents(batch):
        coords = []
        for i, b in enumerate(batch):
            coords.append(torch.cat([torch.full((b['coords'].shape[0], 1), i, dtype=torch.int32), b['coords']], dim=-1))
        coords = torch.cat(coords)
        feats = torch.cat([b['feats'] for b in batch])
        return SparseTensor(
            coords=coords,
            feats=feats,
        )

    @staticmethod
    def collate_fn(batch):
        pack = {}
        pack['latents'] = SLat2Render._collate_sparse_latents(batch)
        
        # collate other data
        keys = [k for k in batch[0].keys() if k not in ['coords', 'feats']]
        for k in keys:
            if isinstance(batch[0][k], torch.Tensor):
                pack[k] = torch.stack([b[k] for b in batch])
            elif isinstance(batch[0][k], list):
                pack[k] = sum([b[k] for b in batch], [])
            else:
                pack[k] = [b[k] for b in batch]

        return pack

    def get_instance(self, root, instance):
        image = self._get_image(root, instance)
        latent = self._get_latent(root, instance)
        return {
            **image,
            **latent,
        }
        

class Slat2RenderGeoConstraint(
    SLatMeshEvalMixin,
    GeometryConstraintSurfaceEvalMixin,
    GeometryTokenConditioningMixin,
    GeometryConstraintLatentMixin,
    GeometryConstraintVisMixin,
    GeometryConstraintMixin,
    GeometryMeshVisMixin,
    GeometryMeshMixin,
    SLat2Render,
):
    """Structured-latent render dataset with Trellis2 geometry tokens and mesh constraints."""

    def __init__(
        self,
        roots: str,
        image_size: int,
        latent_model: str,
        min_aesthetic_score: float = 4.5,
        max_num_voxels: int = 32768,
        constraint_latent_resolution: int = 512,
        constraints=None,
        trellis2_model_name: str = "microsoft/TRELLIS.2-4B",
        trellis2_device: str = "cuda",
        encode_constraint_in_collate: bool = True,
        trellis2_batch_voxelize_workers=None,
        mesh_simplify_max_faces: int = 50000,
        mesh_simplify_method: str = "quadric",
        mesh_simplify_weld_exact: bool = False,
        mesh_max_source_faces: Optional[int] = None,
        mesh_store_original: bool = True,
        max_geo_tokens: int = 2048,
        max_empty_voxel_retries: int = 24,
        snapshot_mesh_resolution: int = 256,
        snapshot_eval_resolutions: Optional[Sequence[int]] = None,
        snapshot_mesh_eval_thresholds: Optional[Sequence[float]] = None,
        use_geo_router: bool = True,
        trellis2_encode_in_trainer: bool = False,
        mesh_eval_num_points: int = 4096,
        mesh_eval_threshold: float = 0.02,
        mesh_eval_seed: int = 1234,
        mesh_eval_decode_batch_size: int = 2,
        pretrained_slat_mesh_dec: str = "microsoft/TRELLIS-image-large/ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16",
        slat_mesh_dec_path=None,
        slat_mesh_dec_ckpt=None,
        holdout_mod: int = 0,
        holdout_split: str = "train",
        presampled_latent_dir: str = "",
    ):
        # Outputs of scripts/prepare_data/presample_slat_latents.py. When set, every instance's
        # latent features are the SLAT latent sampled on its GT structure instead of the encoded
        # GT features, so the decoder trains on what the generation pipeline feeds it.
        # A relative path is resolved inside each dataset root (<root>/<dir>/<sha256>.npz);
        # an absolute path is one flat directory for all roots.
        self.presampled_latent_dir = str(presampled_latent_dir or "")
        if constraints is None:
            constraints = [
                {
                    "name": "HullConstraint",
                    "args": {
                        "surface_area_ratio": [0.2, 0.9],
                        "max_patch_surface_area_ratio": 0.15,
                        "max_input_faces": 120000,
                    },
                }
            ]

        super().__init__(
            roots=roots,
            image_size=image_size,
            latent_model=latent_model,
            min_aesthetic_score=min_aesthetic_score,
            max_num_voxels=max_num_voxels,
            constraints=constraints,
            constraint_latent_resolution=constraint_latent_resolution,
            constraint_eval_resolution=64,
            trellis2_model_name=trellis2_model_name,
            trellis2_device=trellis2_device,
            encode_constraint_in_collate=encode_constraint_in_collate,
            trellis2_batch_voxelize_workers=trellis2_batch_voxelize_workers,
            mesh_simplify_max_faces=mesh_simplify_max_faces,
            mesh_simplify_method=mesh_simplify_method,
            mesh_simplify_weld_exact=mesh_simplify_weld_exact,
            mesh_max_source_faces=mesh_max_source_faces,
            mesh_store_original=mesh_store_original,
            max_geo_tokens=max_geo_tokens,
            max_empty_voxel_retries=max_empty_voxel_retries,
            snapshot_mesh_resolution=snapshot_mesh_resolution,
            use_geo_router=use_geo_router,
            trellis2_encode_in_trainer=trellis2_encode_in_trainer,
            pretrained_slat_mesh_dec=pretrained_slat_mesh_dec,
            slat_mesh_dec_path=slat_mesh_dec_path,
            slat_mesh_dec_ckpt=slat_mesh_dec_ckpt,
            mesh_eval_num_points=mesh_eval_num_points,
            mesh_eval_threshold=mesh_eval_threshold,
            mesh_eval_seed=mesh_eval_seed,
            mesh_eval_decode_batch_size=mesh_eval_decode_batch_size,
        )
        self.snapshot_eval_resolutions = tuple(sorted(set(int(r) for r in (snapshot_eval_resolutions or (128, 256)))))
        self.snapshot_mesh_eval_thresholds = tuple(float(t) for t in (snapshot_mesh_eval_thresholds or (0.02, 0.01, 0.005)))
        self._apply_holdout_split(int(holdout_mod), str(holdout_split))

    def _apply_holdout_split(self, holdout_mod: int, holdout_split: str) -> None:
        """Deterministic object split by sha256: bucket 0 of ``holdout_mod`` is held out."""
        if holdout_mod <= 0:
            return
        if holdout_split not in ("train", "holdout"):
            raise ValueError(f"holdout_split must be 'train' or 'holdout', got {holdout_split!r}")
        want_holdout = holdout_split == "holdout"
        keep = [
            i for i, (_, sha256) in enumerate(self.instances)
            if (int(str(sha256)[:8], 16) % holdout_mod == 0) == want_holdout
        ]
        before = len(self.instances)
        self.instances = [self.instances[i] for i in keep]
        self.loads = [self.loads[i] for i in keep]
        print(
            f"[DATASET][HOLDOUT] mod={holdout_mod} split={holdout_split}: kept {len(self.instances)} of {before} instances",
            flush=True,
        )

    def presampled_latent_path(self, root: str, instance: str) -> str:
        base = self.presampled_latent_dir
        if not os.path.isabs(base):
            base = os.path.join(root, base)
        return os.path.join(base, f"{instance}.npz")

    def _get_latent(self, root, instance):
        latent = super()._get_latent(root, instance)
        if not self.presampled_latent_dir:
            return latent
        path = self.presampled_latent_path(root, instance)
        if not os.path.exists(path):
            raise FileNotFoundError(f"[DATASET][PRESAMPLED] missing presampled latent {path}")
        data = np.load(path)
        coords = torch.tensor(data["coords"]).int()
        if not torch.equal(coords, latent["coords"]):
            raise RuntimeError(f"[DATASET][PRESAMPLED] {instance}: presampled coords differ from the GT latent coords")
        return {"coords": coords, "feats": torch.tensor(data["feats"]).float()}

    @staticmethod
    def _mesh_to_tensor_dict(mesh):
        if isinstance(mesh, o3d.geometry.TriangleMesh):
            return {
                "vertices": torch.from_numpy(np.asarray(mesh.vertices, dtype=np.float32).reshape(-1, 3)),
                "faces": torch.from_numpy(np.asarray(mesh.triangles, dtype=np.int64).reshape(-1, 3)),
            }
        return mesh

    def collate_fn(self, batch):
        collate_t0 = time.perf_counter()
        getitem_s = [
            float(item.get("_perf", {}).get("getitem_total_s", 0.0)) if isinstance(item.get("_perf"), dict) else 0.0
            for item in batch
        ]

        # Voxelize the constraint meshes here (CPU, dataloader worker); the trainer's
        # prepare_batch_for_trainer runs the CUDA TRELLIS.2 encode and builds geo_tokens.
        ovx_list, signal_attrs_list, signal_stats_list, timing, empty_voxel_retries = (
            self._voxelize_batch_constraint_meshes(batch)
        )
        batch_timing = {
            "trellis2_total_s": float(timing.get("total_s", 0.0)),
            "trellis2_mesh_to_ovoxel_total_s": float(timing.get("mesh_to_ovoxel_total_s", 0.0)),
            "trellis2_mesh_to_ovoxel_wall_s": float(timing.get("mesh_to_ovoxel_wall_s", 0.0)),
            "trellis2_empty_voxel_retries": float(empty_voxel_retries),
            "signal_build_s": float(timing.get("signal_build_s", 0.0)),
        }
        for item, ovx, signal_attrs in zip(batch, ovx_list, signal_attrs_list):
            item["constraint_ovoxel"] = self._pack_constraint_ovoxel(ovx, signal_attrs=signal_attrs)

        mesh_load_s = 0.0
        mesh_simplify_s = 0.0
        constraint_apply_s = 0.0
        mesh_faces_in = []
        mesh_faces_out = []
        mesh_simplified = 0
        mesh_weld_faces_removed = 0.0
        input_faces = []
        working_faces = []
        simplified = 0
        for item in batch:
            perf_item = item.get("_perf", {})
            if isinstance(perf_item, dict):
                mesh_load_s += float(perf_item.get("mesh_load_s", 0.0))
                mesh_simplify_s += float(perf_item.get("mesh_simplify_s", 0.0))
                constraint_apply_s += float(perf_item.get("constraint_apply_s", 0.0))
                if "mesh_faces_in" in perf_item:
                    mesh_faces_in.append(float(perf_item.get("mesh_faces_in", 0.0)))
                if "mesh_faces_out" in perf_item:
                    mesh_faces_out.append(float(perf_item.get("mesh_faces_out", 0.0)))
                mesh_simplified += int(bool(perf_item.get("mesh_simplified", 0.0)))
                mesh_weld_faces_removed += float(perf_item.get("mesh_weld_faces_removed", 0.0))

            gc = item.get("geometry_constraint", {})
            aux = gc.get("aux", {}) if isinstance(gc, dict) else {}
            aux_candidates = []
            if isinstance(aux, dict):
                if "input_face_count" in aux:
                    aux_candidates.append(aux)
                else:
                    aux_candidates.extend(v for v in aux.values() if isinstance(v, dict) and "input_face_count" in v)
            for candidate in aux_candidates:
                try:
                    input_faces.append(float(candidate.get("input_face_count", 0.0)))
                    working_faces.append(float(candidate.get("working_face_count", 0.0)))
                    simplified += int(bool(candidate.get("mesh_simplified_for_constraint", False)))
                except Exception:
                    pass

        in_worker = torch.utils.data.get_worker_info() is not None
        meshes = [item["mesh_original"] if item.get("mesh_original") is not None else item.get("mesh") for item in batch]
        if in_worker:
            # open3d meshes cannot cross the worker boundary; ship the same vertices/faces as tensors
            # (the trainer's _mesh_target_to_result treats both forms identically).
            meshes = [self._mesh_to_tensor_dict(m) for m in meshes]
        packed = {
            "latents": self._collate_sparse_latents(batch),
            "image": torch.stack([item["image"] for item in batch], dim=0),
            "alpha": torch.stack([item["alpha"] for item in batch], dim=0),
            "extrinsics": torch.stack([item["extrinsics"] for item in batch], dim=0),
            "intrinsics": torch.stack([item["intrinsics"] for item in batch], dim=0),
            "mesh": meshes,
            # Constraint dicts hold open3d meshes; training losses do not read them (snapshots use
            # their own in-process loader), so workers drop them like the stage-1 collate does.
            "geometry_constraint": None if in_worker else [item.get("geometry_constraint") for item in batch],
            "geo_tokens": None,
            "_perf": {
                **batch_timing,
                # Worker-side wall times: per-item __getitem__ and this collate.
                "getitem_total_s": float(sum(getitem_s)),
                "getitem_max_s": float(max(getitem_s) if getitem_s else 0.0),
                "collate_total_s": float(time.perf_counter() - collate_t0),
                "mesh_load_s": mesh_load_s / max(1, len(batch)),
                "mesh_simplify_s": mesh_simplify_s / max(1, len(batch)),
                "mesh_faces_in_avg": (sum(mesh_faces_in) / len(mesh_faces_in)) if len(mesh_faces_in) > 0 else 0.0,
                "mesh_faces_out_avg": (sum(mesh_faces_out) / len(mesh_faces_out)) if len(mesh_faces_out) > 0 else 0.0,
                "mesh_simplified_frac": float(mesh_simplified) / max(1, len(batch)),
                "mesh_weld_faces_removed_avg": mesh_weld_faces_removed / max(1, len(batch)),
                "constraint_apply_s": constraint_apply_s / max(1, len(batch)),
                "constraint_input_faces_avg": (sum(input_faces) / len(input_faces)) if len(input_faces) > 0 else 0.0,
                "constraint_working_faces_avg": (sum(working_faces) / len(working_faces)) if len(working_faces) > 0 else 0.0,
                "constraint_mesh_simplified_frac": float(simplified) / max(1, len(input_faces)),
            },
            "constraint_ovoxel": [item["constraint_ovoxel"] for item in batch],
        }
        if "normal_map" in batch[0]:
            packed["normal_map"] = torch.stack([item["normal_map"] for item in batch], dim=0)
        return packed
