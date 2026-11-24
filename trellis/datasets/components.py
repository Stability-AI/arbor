from typing import *
from abc import abstractmethod
import os
import json
import math
import time
import numpy as np
import pandas as pd
from torch.utils.data import Dataset


class StandardDatasetBase(Dataset):
    """
    Base class for standard datasets.

    Args:
        roots (str): paths to the dataset
    """

    # Load proxy constants for distributed balancing.
    _LOAD_FILESIZE_LOG2_WEIGHT = 3000.0
    _LOAD_FACE_COUNT_WEIGHT = 0.5
    _LOAD_FACE_COUNT_CAP = 120000.0

    def __init__(self,
        roots: str,
        load_proxy_mode: str = "full",
    ):
        super().__init__()
        self.roots = roots.split(',')
        self.instances = []
        self.metadata = pd.DataFrame()
        self.instance_loads = {}
        self.load_proxy_mode = str(load_proxy_mode)

        self._stats = {}
        for root in self.roots:
            key = os.path.basename(root)
            self._stats[key] = {}
            metadata = pd.read_csv(os.path.join(root, 'metadata.csv'))
            self._stats[key]['Total'] = len(metadata)
            if hasattr(self, 'filter_metadata_for_root'):
                metadata, stats = self.filter_metadata_for_root(root, metadata)
            else:
                metadata, stats = self.filter_metadata(metadata)
            self._stats[key].update(stats)
            self.instances.extend([(root, sha256) for sha256 in metadata['sha256'].values])

            # Build a static load proxy for distributed balancing.
            # Combines sparse-structure complexity (num_voxels) with geometry
            # complexity hints (mesh file size, optional face-count metadata).
            load_values = []
            for row in metadata.to_dict('records'):
                sha256 = row['sha256']
                load_val = self._compute_instance_load(root, row)
                self.instance_loads[(root, sha256)] = load_val
                load_values.append(load_val)

            if len(load_values) > 0:
                self._stats[key]['Load proxy p50'] = int(np.percentile(load_values, 50))
                self._stats[key]['Load proxy p95'] = int(np.percentile(load_values, 95))

            metadata.set_index('sha256', inplace=True)
            self.metadata = pd.concat([self.metadata, metadata])

        # Per-instance static load used by BalancedResumableSampler in DDP.
        self.loads = [self.instance_loads.get((root, sha256), 1) for root, sha256 in self.instances]

    @staticmethod
    def _safe_float(value, default=0.0) -> float:
        try:
            val = float(value)
            if not np.isfinite(val):
                return float(default)
            return val
        except Exception:
            return float(default)

    @staticmethod
    def _maybe_face_count(row: Dict[str, Any]) -> Optional[float]:
        for key in ('num_faces', 'num_triangles', 'face_count', 'triangle_count'):
            if key in row:
                val = StandardDatasetBase._safe_float(row.get(key, 0.0), default=0.0)
                if val > 0:
                    return val
        return None

    def _compute_instance_load(self, root: str, row: Dict[str, Any]) -> int:
        num_voxels = self._safe_float(row.get('num_voxels', 1.0), default=1.0)
        if num_voxels <= 0:
            num_voxels = 1.0

        if self.load_proxy_mode == "num_voxels":
            return int(max(1.0, num_voxels))
        if self.load_proxy_mode != "full":
            raise ValueError(f"Unsupported load_proxy_mode '{self.load_proxy_mode}'")

        local_path = row.get('local_path', None)
        size_mb = 0.0
        if isinstance(local_path, str) and len(local_path) > 0:
            mesh_path = os.path.join(root, local_path)
            try:
                size_mb = os.path.getsize(mesh_path) / (1024.0 * 1024.0)
            except OSError:
                size_mb = 0.0

        file_size_term = self._LOAD_FILESIZE_LOG2_WEIGHT * math.log2(1.0 + max(0.0, size_mb))

        face_count = self._maybe_face_count(row)
        face_term = 0.0
        if face_count is not None:
            face_term = self._LOAD_FACE_COUNT_WEIGHT * min(face_count, self._LOAD_FACE_COUNT_CAP)

        geometry_term = max(file_size_term, face_term)
        load = max(1.0, num_voxels + geometry_term)
        return int(load)

    @abstractmethod
    def filter_metadata(self, metadata: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        pass

    @abstractmethod
    def get_instance(self, root: str, instance: str) -> Dict[str, Any]:
        pass

    def __len__(self):
        return len(self.instances)

    def __getitem__(self, index) -> Dict[str, Any]:
        try:
            root, instance = self.instances[index]
            t0 = time.perf_counter()
            pack = self.get_instance(root, instance)
            if isinstance(pack, dict):
                perf = pack.setdefault('_perf', {})
                if isinstance(perf, dict):
                    perf['getitem_total_s'] = perf.get('getitem_total_s', 0.0) + (time.perf_counter() - t0)
            return pack
        except Exception as e:
            print(e)
            return self.__getitem__(np.random.randint(0, len(self)))

    def __str__(self):
        lines = []
        lines.append(self.__class__.__name__)
        lines.append(f'  - Total instances: {len(self)}')
        lines.append(f'  - Sources:')
        for key, stats in self._stats.items():
            lines.append(f'    - {key}:')
            for k, v in stats.items():
                lines.append(f'      - {k}: {v}')
        return '\n'.join(lines)


class TextConditionedMixin:
    """Adds a caption, drawn uniformly from the instance's ``captions`` metadata, as ``cond``."""

    def __init__(self, roots, **kwargs):
        super().__init__(roots, **kwargs)
        self.captions = {}
        for instance in self.instances:
            sha256 = instance[1]
            self.captions[sha256] = self._parse_caption_list(self.metadata.loc[sha256].get('captions', None))

    @staticmethod
    def _parse_caption_list(value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, float) and np.isnan(value):
            return []
        if isinstance(value, list):
            return [caption for caption in value if isinstance(caption, str) and len(caption.strip()) > 0]
        if isinstance(value, str):
            value = value.strip()
            if len(value) == 0:
                return []
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                return [value]
            if isinstance(parsed, list):
                return [caption for caption in parsed if isinstance(caption, str) and len(caption.strip()) > 0]
        return []

    def filter_metadata(self, metadata):
        metadata, stats = super().filter_metadata(metadata)
        has_captions = metadata['captions'].notna() if 'captions' in metadata.columns else pd.Series(False, index=metadata.index)
        metadata = metadata[has_captions]
        stats['With captions'] = len(metadata)
        return metadata, stats

    def get_instance(self, root, instance):
        pack = super().get_instance(root, instance)
        candidates = self.captions[instance]
        if len(candidates) == 0:
            raise ValueError(f'No captions available for {instance}')
        pack['cond'] = np.random.choice(candidates)
        return pack
