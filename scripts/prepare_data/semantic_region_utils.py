"""Shared helpers for build_semantic_regions.py.

Loads PartSAM face-colored meshes, rasterizes region masks into the TRELLIS renders and talks to an
OpenAI-compatible chat endpoint serving a vision-language model (for example vLLM serving
Qwen/Qwen3-VL-8B-Instruct).
"""
import base64
import json
import math
import os
import urllib.request
from io import BytesIO
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh
from PIL import Image

DEFAULT_VLM_MAX_TOKENS = 384


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def read_instance_filter(path: Optional[str]) -> Optional[set]:
    if path is None:
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return {line.strip() for line in f if line.strip()}


def parse_caption_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, list):
        return [normalize_caption(item) for item in value if isinstance(item, str) and item.strip()]
    if not isinstance(value, str):
        return []
    value = value.strip()
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return [normalize_caption(value)]
    if isinstance(parsed, list):
        return [normalize_caption(item) for item in parsed if isinstance(item, str) and item.strip()]
    return []


def normalize_caption(text: str) -> str:
    return ' '.join(text.strip().split())


def compose_on_white(rgba_image: Image.Image) -> Image.Image:
    rgba = rgba_image.convert('RGBA')
    white = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(white, rgba).convert('RGB')


def load_rgba(path: str) -> Image.Image:
    return Image.open(path).convert('RGBA')


def evenly_spaced_indices(count: int, max_items: int) -> List[int]:
    if count <= 0:
        return []
    if count <= max_items:
        return list(range(count))
    raw = np.linspace(0, count - 1, num=max_items, dtype=int)
    return sorted(set(int(value) for value in raw.tolist()))


def mask_bbox(mask: np.ndarray) -> Optional[List[int]]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def bbox_iou(box_a: Optional[Sequence[int]], box_b: Optional[Sequence[int]]) -> float:
    if box_a is None or box_b is None:
        return 0.0
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    if ix1 < ix0 or iy1 < iy0:
        return 0.0
    inter = float((ix1 - ix0 + 1) * (iy1 - iy0 + 1))
    area_a = float((ax1 - ax0 + 1) * (ay1 - ay0 + 1))
    area_b = float((bx1 - bx0 + 1) * (by1 - by0 + 1))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def silhouette_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return 0.0
    inter = np.logical_and(mask_a, mask_b).sum()
    return float(inter / union)


def visible_pixel_ratio(reference_mask: np.ndarray, segmented_mask: np.ndarray) -> float:
    ref = reference_mask.sum()
    if ref == 0:
        return 0.0
    return float(segmented_mask.sum() / ref)


def extract_face_rgb(mesh: trimesh.Trimesh) -> Optional[np.ndarray]:
    if hasattr(mesh.visual, 'face_colors') and mesh.visual.face_colors is not None:
        face_colors = np.asarray(mesh.visual.face_colors)
        if face_colors.ndim == 2 and face_colors.shape[0] == len(mesh.faces):
            return face_colors[:, :3].astype(np.uint8, copy=False)
    if hasattr(mesh.visual, 'vertex_colors') and mesh.visual.vertex_colors is not None:
        vertex_colors = np.asarray(mesh.visual.vertex_colors)
        if vertex_colors.ndim == 2 and vertex_colors.shape[0] == len(mesh.vertices):
            return vertex_colors[np.asarray(mesh.faces)[:, 0], :3].astype(np.uint8, copy=False)
    return None


def triangle_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)


def triangle_centroids(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    return (vertices[faces[:, 0]] + vertices[faces[:, 1]] + vertices[faces[:, 2]]) / 3.0


def build_triangle_adjacency(faces: np.ndarray) -> List[List[int]]:
    edge_to_faces: Dict[Tuple[int, int], List[int]] = {}
    for fi, face in enumerate(faces):
        edges = ((int(face[0]), int(face[1])), (int(face[1]), int(face[2])), (int(face[2]), int(face[0])))
        for a, b in edges:
            key = (a, b) if a < b else (b, a)
            edge_to_faces.setdefault(key, []).append(fi)
    adjacency = [set() for _ in range(len(faces))]
    for attached in edge_to_faces.values():
        if len(attached) < 2:
            continue
        for i in range(len(attached)):
            for j in range(i + 1, len(attached)):
                a = attached[i]
                b = attached[j]
                adjacency[a].add(b)
                adjacency[b].add(a)
    return [list(values) for values in adjacency]


def connected_components_for_region(face_indices: np.ndarray, adjacency: Sequence[Sequence[int]]) -> List[np.ndarray]:
    region_set = set(int(idx) for idx in face_indices.tolist())
    seen: set[int] = set()
    components: List[np.ndarray] = []
    for root in face_indices.tolist():
        if root in seen:
            continue
        stack = [int(root)]
        seen.add(int(root))
        component: List[int] = []
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in adjacency[current]:
                if neighbor in region_set and neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        components.append(np.asarray(component, dtype=np.int64))
    return components


def load_segmented_regions(segmented_mesh_path: str) -> Dict[str, Any]:
    mesh = trimesh.load(segmented_mesh_path, force='mesh', process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)

    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    face_rgb = extract_face_rgb(mesh)
    if face_rgb is None:
        raise ValueError(f'No face colors found in segmented mesh: {segmented_mesh_path}')
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError(f'Empty segmented mesh: {segmented_mesh_path}')

    areas = triangle_areas(vertices, faces)
    centroids = triangle_centroids(vertices, faces)
    adjacency = build_triangle_adjacency(faces)

    unique_colors, part_ids = np.unique(face_rgb, axis=0, return_inverse=True)
    counts = np.bincount(part_ids, minlength=len(unique_colors))
    order = np.argsort(-counts)

    regions: List[Dict[str, Any]] = []
    for pid in order.tolist():
        face_indices = np.flatnonzero(part_ids == pid)
        if len(face_indices) == 0:
            continue
        color = unique_colors[pid].astype(np.uint8)
        used_vertices = np.unique(faces[face_indices].reshape(-1))
        region_vertices = vertices[used_vertices]
        region_areas = areas[face_indices]
        region_centroids = centroids[face_indices]
        total_area = float(region_areas.sum())
        if total_area > 1e-8:
            centroid = (region_centroids * region_areas[:, None]).sum(axis=0) / total_area
        else:
            centroid = region_vertices.mean(axis=0)
        bbox_min = region_vertices.min(axis=0)
        bbox_max = region_vertices.max(axis=0)
        components = connected_components_for_region(face_indices, adjacency)
        component_areas = [float(areas[component].sum()) for component in components]
        component_faces = [int(len(component)) for component in components]
        largest_area_ratio = max(component_areas) / total_area if total_area > 1e-8 and component_areas else 0.0
        largest_face_ratio = max(component_faces) / len(face_indices) if len(face_indices) > 0 and component_faces else 0.0
        regions.append({
            'region_id': f'rgb_{int(color[0])}_{int(color[1])}_{int(color[2])}',
            'segment_rgb': [int(color[0]), int(color[1]), int(color[2])],
            'face_count': int(len(face_indices)),
            'approx_area': total_area,
            'centroid': centroid.astype(float).tolist(),
            'bbox_min': bbox_min.astype(float).tolist(),
            'bbox_max': bbox_max.astype(float).tolist(),
            'extent': (bbox_max - bbox_min).astype(float).tolist(),
            'component_count': int(len(components)),
            'largest_component_area_ratio': float(largest_area_ratio),
            'largest_component_face_ratio': float(largest_face_ratio),
        })

    return {
        'vertices': vertices,
        'faces': faces,
        'face_rgb': face_rgb,
        'regions': regions,
    }


def project_vertices(vertices: np.ndarray, frame: Dict[str, Any], width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    c2w = np.asarray(frame['transform_matrix'], dtype=np.float32)
    w2c = np.linalg.inv(c2w)
    ones = np.ones((vertices.shape[0], 1), dtype=np.float32)
    vertices_h = np.concatenate([vertices, ones], axis=1)
    camera = vertices_h @ w2c.T
    x = camera[:, 0]
    y = camera[:, 1]
    z = camera[:, 2]
    depth = -z
    fov_x = float(frame['camera_angle_x'])
    fx = 1.0 / math.tan(fov_x * 0.5)
    fy = fx * (width / float(height))
    safe_depth = np.where(depth > 1e-8, depth, 1e-8)
    x_ndc = (x / safe_depth) * fx
    y_ndc = (y / safe_depth) * fy
    px = (x_ndc * 0.5 + 0.5) * (width - 1)
    py = (1.0 - (y_ndc * 0.5 + 0.5)) * (height - 1)
    return np.stack([px, py], axis=1), depth


def _edge_values(ax: float, ay: float, bx: float, by: float, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    return (xs - ax) * (by - ay) - (ys - ay) * (bx - ax)


def rasterize_face_color_mesh(vertices: np.ndarray, faces: np.ndarray, face_rgb: np.ndarray, frame: Dict[str, Any], width: int, height: int) -> np.ndarray:
    projected, depth = project_vertices(vertices, frame, width, height)
    image = np.zeros((height, width, 4), dtype=np.uint8)
    zbuffer = np.full((height, width), np.inf, dtype=np.float32)

    for face_index, tri in enumerate(faces):
        tri_points = projected[tri]
        tri_depth = depth[tri]
        if np.any(tri_depth <= 1e-6) or not np.isfinite(tri_points).all():
            continue

        min_x = max(int(math.floor(float(tri_points[:, 0].min()))), 0)
        max_x = min(int(math.ceil(float(tri_points[:, 0].max()))), width - 1)
        min_y = max(int(math.floor(float(tri_points[:, 1].min()))), 0)
        max_y = min(int(math.ceil(float(tri_points[:, 1].max()))), height - 1)
        if min_x > max_x or min_y > max_y:
            continue

        ax, ay = tri_points[0]
        bx, by = tri_points[1]
        cx, cy = tri_points[2]
        area = _edge_values(ax, ay, bx, by, np.array([[cx]], dtype=np.float32), np.array([[cy]], dtype=np.float32))[0, 0]
        if abs(float(area)) < 1e-8:
            continue

        xs = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.5
        grid_x, grid_y = np.meshgrid(xs, ys)

        w0 = _edge_values(bx, by, cx, cy, grid_x, grid_y) / area
        w1 = _edge_values(cx, cy, ax, ay, grid_x, grid_y) / area
        w2 = _edge_values(ax, ay, bx, by, grid_x, grid_y) / area
        inside = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)
        if not inside.any():
            continue

        tri_z = (w0 * tri_depth[0]) + (w1 * tri_depth[1]) + (w2 * tri_depth[2])
        sub_z = zbuffer[min_y:max_y + 1, min_x:max_x + 1]
        update = inside & (tri_z < sub_z)
        if not update.any():
            continue
        sub_z[update] = tri_z[update]
        sub_img = image[min_y:max_y + 1, min_x:max_x + 1]
        sub_img[update, :3] = face_rgb[face_index]
        sub_img[update, 3] = 255
    return image


def render_region_masks(segmentation_rgba: np.ndarray, regions: Sequence[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    rgb = segmentation_rgba[:, :, :3]
    alpha = segmentation_rgba[:, :, 3] > 0
    result: Dict[str, np.ndarray] = {}
    for region in regions:
        color = np.asarray(region['segment_rgb'], dtype=np.uint8)
        mask = np.all(rgb == color[None, None, :], axis=2) & alpha
        result[region['region_id']] = mask
    return result


def build_alignment_record(frame: Dict[str, Any], original_rgba: Image.Image, segmented_rgba: np.ndarray) -> Dict[str, Any]:
    original_alpha = np.asarray(original_rgba, dtype=np.uint8)[:, :, 3] > 0
    segmented_alpha = segmented_rgba[:, :, 3] > 0
    return {
        'file_path': frame['file_path'],
        'silhouette_iou': silhouette_iou(original_alpha, segmented_alpha),
        'bbox_iou': bbox_iou(mask_bbox(original_alpha), mask_bbox(segmented_alpha)),
        'visible_pixel_ratio': visible_pixel_ratio(original_alpha, segmented_alpha),
        'original_visible_pixels': int(original_alpha.sum()),
        'segmented_visible_pixels': int(segmented_alpha.sum()),
    }


def image_to_data_url(image: Image.Image, format: str = 'PNG') -> str:
    buffer = BytesIO()
    image.save(buffer, format=format)
    payload = base64.b64encode(buffer.getvalue()).decode('ascii')
    mime = 'image/png' if format.upper() == 'PNG' else 'image/jpeg'
    return f'data:{mime};base64,{payload}'


class VLMClient:
    def __init__(self, api_base: str, model: str):
        self.api_base = api_base.rstrip('/')
        self.model = model

    def _post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            f'{self.api_base}{path}',
            data=json.dumps(body).encode('utf-8'),
            headers={
                'Content-Type': 'application/json',
                'Authorization': 'Bearer EMPTY',
            },
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read().decode('utf-8'))

    def label_region_page(self, prompt: str, page_image: Image.Image, *, max_tokens: int) -> str:
        body = {
            'model': self.model,
            'messages': [
                {
                    'role': 'user',
                    'content': [
                        {'type': 'text', 'text': prompt},
                        {'type': 'image_url', 'image_url': {'url': image_to_data_url(page_image)}},
                    ],
                }
            ],
            'temperature': 0.0,
            'top_p': 0.1,
            'max_tokens': max_tokens,
        }
        response = self._post('/chat/completions', body)
        return response['choices'][0]['message']['content']

