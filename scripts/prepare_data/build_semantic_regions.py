"""Per-part semantic labels for PartSAM segments (the version used for the paper data).

For every object with a PartSAM segmentation (``segments/<sha256>.ply``), a vision-language model
first proposes an object-specific label vocabulary from the captions and four renders, then picks
one label (or none) from that vocabulary for each lettered region card. Low-confidence regions can
be re-queried one by one (``--refine_low_confidence``).

Writes ``semantic_regions/<sha256>.json`` (one sidecar per object: ``regions`` with
``segment_rgb``, ``canonical_phrase``, ``canonical_confidence``, ...), per-rank
``semantic_regions_<rank>.csv`` records and diagnostics. Run ``build_metadata.py <subset>
--output_dir <root> --from_file`` afterwards so metadata.csv gets ``semantic_regions_path``.

Needs a running OpenAI-compatible server, for example:
    vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8125 --limit-mm-per-prompt '{"image": 16}'
"""
import argparse
import csv
import ctypes
import gc
import json
import math
import os
import re
import sys
import time
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from semantic_region_utils import (
    DEFAULT_VLM_MAX_TOKENS,
    VLMClient,
    build_alignment_record,
    compose_on_white,
    ensure_dir,
    evenly_spaced_indices,
    load_rgba,
    load_segmented_regions,
    parse_caption_list,
    rasterize_face_color_mesh,
    read_instance_filter,
    image_to_data_url,
    render_region_masks,
)

# Stored in every sidecar as schema_version.
DEFAULT_VERSION = 'semantic_region_v5_qwen3_vl8b_constrained_vocab'
DEFAULT_QUERY_REGION_LIMIT = 32
DEFAULT_MIN_QUERY_REGIONS = 8
DEFAULT_COVERAGE_TARGET = 0.97
DEFAULT_REGIONS_PER_PAGE = 2
DEFAULT_VIEWS_PER_REGION = 2
DEFAULT_CONTEXT_VIEW_COUNT = 4
DEFAULT_REGION_MIN_MASK_PIXELS = 384
DEFAULT_REGION_MIN_FACE_COUNT = 8
DEFAULT_REFINE_CONFIDENCE = 0.68
DEFAULT_MAX_REFINE = 8
DEFAULT_QWEN3_VL_MODEL = 'Qwen/Qwen3-VL-8B-Instruct'
DEFAULT_VOCAB_MIN_LABELS = 10
DEFAULT_VOCAB_MAX_LABELS = 24
DEFAULT_VOCAB_MAX_TOKENS = 1536


FONT_CANDIDATES = [
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
    '/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf',
]

try:
    _LIBC = ctypes.CDLL('libc.so.6')
except Exception:
    _LIBC = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('subset', type=str)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--instances', type=str, default=None)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    parser.add_argument('--max_objects', type=int, default=None)
    parser.add_argument('--overwrite_existing', action='store_true')

    parser.add_argument('--vlm_model', type=str, default=DEFAULT_QWEN3_VL_MODEL)
    parser.add_argument('--vlm_api_base', type=str, required=True,
                        help='OpenAI-compatible endpoint serving --vlm_model, e.g. http://127.0.0.1:8125/v1. '
                             'The server must accept up to 16 images per prompt.')
    parser.add_argument('--vlm_max_tokens', type=int, default=DEFAULT_VLM_MAX_TOKENS)

    parser.add_argument('--max_views', type=int, default=6)
    parser.add_argument('--context_view_count', type=int, default=DEFAULT_CONTEXT_VIEW_COUNT)
    parser.add_argument('--views_per_region', type=int, default=DEFAULT_VIEWS_PER_REGION)
    parser.add_argument('--regions_per_page', type=int, default=DEFAULT_REGIONS_PER_PAGE)
    parser.add_argument('--query_region_limit', type=int, default=DEFAULT_QUERY_REGION_LIMIT)
    parser.add_argument('--min_query_regions', type=int, default=DEFAULT_MIN_QUERY_REGIONS)
    parser.add_argument('--coverage_target', type=float, default=DEFAULT_COVERAGE_TARGET)
    parser.add_argument('--min_mask_pixels', type=int, default=DEFAULT_REGION_MIN_MASK_PIXELS)
    parser.add_argument('--min_face_count', type=int, default=DEFAULT_REGION_MIN_FACE_COUNT)
    parser.add_argument('--vocab_min_labels', type=int, default=DEFAULT_VOCAB_MIN_LABELS)
    parser.add_argument('--vocab_max_labels', type=int, default=DEFAULT_VOCAB_MAX_LABELS)
    parser.add_argument('--vocab_max_tokens', type=int, default=DEFAULT_VOCAB_MAX_TOKENS)
    parser.add_argument('--disable_query_images', action='store_true', help='Skip debug query-board and input-image PNG writes for full production runs.')
    parser.add_argument('--refine_low_confidence', action='store_true')
    parser.add_argument('--refine_confidence_threshold', type=float, default=DEFAULT_REFINE_CONFIDENCE)
    parser.add_argument('--max_refine_regions', type=int, default=DEFAULT_MAX_REFINE)
    return parser.parse_args()


def label_with_images(vlm_client: VLMClient, prompt: str, images: Sequence[Image.Image], *, max_tokens: int) -> str:
    content = [{'type': 'text', 'text': prompt}]
    for image in images:
        content.append({'type': 'image_url', 'image_url': {'url': image_to_data_url(image)}})
    body = {
        'model': vlm_client.model,
        'messages': [{'role': 'user', 'content': content}],
        'temperature': 0.0,
        'top_p': 0.1,
        'max_tokens': max_tokens,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    response = vlm_client._post('/chat/completions', body)
    return response['choices'][0]['message']['content']


def read_rows(args: argparse.Namespace, metadata: pd.DataFrame) -> pd.DataFrame:
    rows = metadata.copy()
    instance_filter = read_instance_filter(args.instances)
    if instance_filter is not None:
        rows = rows[rows['sha256'].isin(instance_filter)].copy()
    if 'segmented' in rows.columns:
        rows = rows[rows['segmented'].fillna(False) == True].copy()
    rows = rows.iloc[args.rank::args.world_size].copy()
    if not args.overwrite_existing:
        if 'semantic_regions_available' in rows.columns:
            rows = rows[rows['semantic_regions_available'].fillna(False) != True].copy()
        semantic_dir = os.path.join(args.output_dir, 'semantic_regions')
        rows = rows[
            ~rows['sha256'].map(lambda sha: os.path.exists(os.path.join(semantic_dir, f'{sha}.json')))
        ].copy()
    if args.max_objects is not None:
        rows = rows.head(args.max_objects).copy()
    return rows.reset_index(drop=True)


def resolve_segmented_path(output_dir: str, row: pd.Series) -> str:
    segmented_path = row.get('segmented_path') if hasattr(row, 'get') else None
    if isinstance(segmented_path, str) and segmented_path:
        if segmented_path.startswith('/'):
            return segmented_path
        return os.path.join(output_dir, segmented_path)
    return os.path.join(output_dir, 'segments', f"{row['sha256']}.ply")


def resolve_render_root(output_dir: str, sha256: str) -> str:
    return os.path.join(output_dir, 'renders', sha256)


def mean_or_none(values: Sequence[float]) -> Optional[float]:
    return None if not values else float(np.mean(values))


def min_or_none(values: Sequence[float]) -> Optional[float]:
    return None if not values else float(np.min(values))


def max_or_none(values: Sequence[float]) -> Optional[float]:
    return None if not values else float(np.max(values))


def write_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)


def save_query_image_bundle(
    out_dir: str,
    sha256: str,
    stem: str,
    context_images: Sequence[Image.Image],
    card_images: Sequence[Image.Image],
) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    saved_paths: List[str] = []
    ordered_images = list(context_images) + list(card_images)
    for image_index, image in enumerate(ordered_images, start=1):
        image_path = os.path.join(out_dir, f'{sha256}_{stem}_img{image_index:02d}.png')
        image.save(image_path)
        saved_paths.append(image_path)
    return saved_paths


def sidecar_summary(sidecar: Dict[str, Any]) -> Dict[str, Any]:
    summary = sidecar.get('summary', {})
    return {
        'sha256': sidecar.get('sha256'),
        'semantic_regions_available': True,
        'semantic_regions_path': sidecar.get('semantic_regions_path'),
        'semantic_regions_version': sidecar.get('schema_version'),
        'semantic_regions_num_regions': summary.get('num_regions'),
        'semantic_regions_num_labeled_regions': summary.get('num_labeled_regions'),
        'semantic_regions_mean_confidence': summary.get('mean_confidence'),
        'semantic_regions_min_confidence': summary.get('min_confidence'),
        'semantic_regions_max_confidence': summary.get('max_confidence'),
        'semantic_regions_alignment_mean_iou': summary.get('alignment_mean_iou'),
        'semantic_regions_alignment_min_iou': summary.get('alignment_min_iou'),
        'semantic_regions_error': None,
    }


def card_id_for(index: int) -> str:
    alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    if index < len(alphabet):
        return alphabet[index]
    first = alphabet[(index // len(alphabet)) - 1]
    second = alphabet[index % len(alphabet)]
    return f'{first}{second}'


def get_font(size: int) -> ImageFont.FreeTypeFont:
    for candidate in FONT_CANDIDATES:
        if os.path.exists(candidate):
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def fit_image(image: Image.Image, size: Tuple[int, int], *, background: Tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    target_w, target_h = size
    canvas = Image.new('RGB', size, background)
    src = image.convert('RGB')
    scale = min(target_w / src.width, target_h / src.height)
    new_size = (max(1, int(src.width * scale)), max(1, int(src.height * scale)))
    resized = src.resize(new_size, Image.Resampling.BILINEAR)
    x = (target_w - new_size[0]) // 2
    y = (target_h - new_size[1]) // 2
    canvas.paste(resized, (x, y))
    return canvas


def choose_top_views(view_records: Sequence[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
    ordered = sorted(view_records, key=lambda item: int(item.get('pixel_count', 0)), reverse=True)
    return ordered[:count]


def tinted_region_view(image_rgba: Image.Image, mask: np.ndarray, *, segment_rgb: Sequence[int], card_id: str, subtitle: str) -> Image.Image:
    rgb = np.asarray(compose_on_white(image_rgba)).astype(np.float32)
    keep = mask.astype(bool)
    if keep.shape != rgb.shape[:2]:
        raise ValueError('Mask/image mismatch while building v4 region view')

    gray = rgb.mean(axis=2, keepdims=True)
    faded = np.repeat(gray, 3, axis=2) * 0.45 + 255.0 * 0.55
    out = faded.copy()
    tint = np.asarray(segment_rgb, dtype=np.float32).reshape(1, 1, 3)
    out[keep] = rgb[keep] * 0.30 + tint.reshape(3,) * 0.70
    out = np.clip(out, 0, 255).astype(np.uint8)

    ys, xs = np.nonzero(keep)
    if len(xs) > 0:
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        out[max(0, y0 - 2):min(out.shape[0], y1 + 3), max(0, x0 - 2):min(out.shape[1], x0 + 3)] = np.array([0, 0, 0], dtype=np.uint8)
        out[max(0, y0 - 2):min(out.shape[0], y1 + 3), max(0, x1 - 2):min(out.shape[1], x1 + 3)] = np.array([0, 0, 0], dtype=np.uint8)
        out[max(0, y0 - 2):min(out.shape[0], y0 + 3), max(0, x0 - 2):min(out.shape[1], x1 + 3)] = np.array([0, 0, 0], dtype=np.uint8)
        out[max(0, y1 - 2):min(out.shape[0], y1 + 3), max(0, x0 - 2):min(out.shape[1], x1 + 3)] = np.array([0, 0, 0], dtype=np.uint8)

    image = Image.fromarray(out)
    draw = ImageDraw.Draw(image)
    badge_font = get_font(88)
    small_font = get_font(26)
    badge_fill = tuple(int(v) for v in segment_rgb)
    draw.rounded_rectangle([16, 16, 124, 124], radius=18, fill=badge_fill, outline=(0, 0, 0), width=3)
    draw.text((44, 23), card_id, font=badge_font, fill=(255, 255, 255))
    draw.rounded_rectangle([16, image.height - 54, 182, image.height - 16], radius=12, fill=(255, 255, 255), outline=(0, 0, 0), width=2)
    draw.text((28, image.height - 48), subtitle, font=small_font, fill=(0, 0, 0))
    return image


def context_view_image(image_rgba: Image.Image, *, slot_index: int) -> Image.Image:
    image = compose_on_white(image_rgba)
    draw = ImageDraw.Draw(image)
    font = get_font(60)
    draw.rounded_rectangle([18, 18, 132, 96], radius=16, fill=(255, 255, 255), outline=(0, 0, 0), width=3)
    draw.text((44, 24), str(slot_index), font=font, fill=(0, 0, 0))
    return image


def compose_region_card(card_id: str, segment_rgb: Sequence[int], view_images: Sequence[Image.Image]) -> Image.Image:
    panel_size = (520, 350)
    canvas = Image.new('RGB', (1120, 390), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    title_font = get_font(40)
    small_font = get_font(24)
    draw.text((18, 14), f'Region {card_id}', font=title_font, fill=(0, 0, 0))
    draw.text((210, 22), 'same raw PartSAM region in different views', font=small_font, fill=(70, 70, 70))

    positions = [(24, 74), (576, 74)]
    for idx, (x, y) in enumerate(positions):
        if idx < len(view_images):
            fitted = fit_image(view_images[idx], panel_size)
        else:
            fitted = Image.new('RGB', panel_size, (245, 245, 245))
            blank_draw = ImageDraw.Draw(fitted)
            blank_draw.text((150, 150), 'no second view', font=get_font(30), fill=(120, 120, 120))
        canvas.paste(fitted, (x, y))
        draw.rectangle([x, y, x + panel_size[0], y + panel_size[1]], outline=(0, 0, 0), width=3)
    return canvas


def compose_query_board(sha256: str, context_images: Sequence[Image.Image], card_images: Sequence[Image.Image], prompt_mode: str) -> Image.Image:
    width = 1800
    header_h = 76
    context_h = 280
    card_h = 410
    row_gap = 30
    rows = int(math.ceil(len(card_images) / 2)) if card_images else 1
    height = header_h + context_h + 40 + rows * card_h + max(0, rows - 1) * row_gap + 40
    canvas = Image.new('RGB', (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    header_font = get_font(34)
    sub_font = get_font(22)
    draw.text((28, 20), f'{sha256[:16]} semantic-region query board', font=header_font, fill=(0, 0, 0))
    draw.text((28, 52), prompt_mode, font=sub_font, fill=(80, 80, 80))

    context_w = 410
    for idx in range(4):
        x = 24 + idx * (context_w + 18)
        y = 90
        if idx < len(context_images):
            fitted = fit_image(context_images[idx], (context_w, context_h))
        else:
            fitted = Image.new('RGB', (context_w, context_h), (245, 245, 245))
        canvas.paste(fitted, (x, y))
        draw.rectangle([x, y, x + context_w, y + context_h], outline=(0, 0, 0), width=3)

    start_y = 90 + context_h + 30
    for idx, card in enumerate(card_images):
        row = idx // 2
        col = idx % 2
        x = 24 + col * (860 + 24)
        y = start_y + row * (card_h + row_gap)
        fitted = fit_image(card, (860, card_h))
        canvas.paste(fitted, (x, y))
        draw.rectangle([x, y, x + 860, y + card_h], outline=(0, 0, 0), width=3)
    return canvas


def normalize_text_label(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    normalized = ' '.join(value.replace('_', ' ').strip().lower().split())
    if not normalized or normalized in {'null', 'none', 'unknown', 'uncertain', 'ambiguous', 'n/a', 'na'}:
        return None
    return normalized


LABEL_PREFIX_WORDS = {
    'black', 'white', 'gray', 'grey', 'red', 'blue', 'green', 'yellow', 'orange', 'pink', 'purple',
    'brown', 'tan', 'beige', 'silver', 'gold', 'golden', 'dark', 'light', 'wood', 'wooden', 'metal',
    'metallic', 'plastic', 'glass', 'fabric', 'leather', 'stone', 'rubber', 'matte', 'glossy',
}

LABEL_REWRITES = {
    'border': 'edge',
    'trim': 'edge',
    'structure': 'body',
    'main structure': 'body',
    'surface': 'top',
    'flat surface': 'top',
    'wood grain top': 'top',
}


def clean_candidate_label(label: Optional[str]) -> Optional[str]:
    if label is None:
        return None
    label = LABEL_REWRITES.get(label, label)
    words = label.split()
    while len(words) > 1 and words[0] in LABEL_PREFIX_WORDS:
        words = words[1:]
    cleaned = ' '.join(words)
    cleaned = LABEL_REWRITES.get(cleaned, cleaned)
    return normalize_text_label(cleaned)


def phrase_inventory_lines(phrase_inventory: Sequence[Dict[str, Any]]) -> str:
    lines = []
    for item in phrase_inventory:
        label = item.get('label') or item.get('canonical_phrase')
        if not label:
            continue
        aliases = item.get('aliases') or item.get('variants') or []
        alias_text = ''
        if isinstance(aliases, list) and aliases:
            alias_text = f" (aliases: {', '.join(str(alias) for alias in aliases[:4])})"
        lines.append(f'- {label}{alias_text}')
    return '\n'.join(lines)


def build_vocabulary_prompt(captions: Sequence[str], context_count: int, min_labels: int, max_labels: int) -> str:
    caption_block = '\n'.join(f'- {caption}' for caption in captions[:8])
    return (
        'You are building a controlled vocabulary for semantic object-region labels.\n'
        f'Images 1-{context_count} show the same object from different sides.\n'
        'Use the images and captions only to identify plausible visible parts and functional regions.\n\n'
        'Return compact JSON only with this schema:\n'
        '{"object_class":"chair","candidate_labels":[{"label":"seat","aliases":["chair seat","seating area"]}]}\n\n'
        'Rules:\n'
        f'- Produce between {min_labels} and {max_labels} candidate labels.\n'
        '- Labels must be short noun phrases, usually 1 to 3 words.\n'
        '- Canonical labels must be semantic part names, not color/material descriptions: use handle instead of metal handle, body instead of gray structure, edge instead of black border.\n'
        '- Aliases are optional; include at most 2 true synonyms per label.\n'
        '- Do not write explanations, markdown, comments, kind fields, or why fields.\n'
        '- Include fine structural parts when visible: front leg, rear leg, support rail, crossbar, bracket, fastener, panel edge, handle, drawer front, shelf, wheel, base, frame.\n'
        '- Prefer specific object part names over generic words like support, surface, component, region. Generic labels are allowed only when no better object-specific word exists.\n'
        '- Do not include material, color, pose, camera, background, or the full object class as a region label.\n'
        '- Do not include an unknown label; the caller handles unknown separately.\n\n'
        f'Object captions:\n{caption_block}\n'
    )


def build_page_prompt(captions: Sequence[str], page_specs: Sequence[Dict[str, Any]], context_count: int, phrase_inventory: Sequence[Dict[str, Any]]) -> str:
    caption_block = '\n'.join(f'- {caption}' for caption in captions[:5])
    card_lines = '\n'.join(f'- {spec["card_id"]}: one raw PartSAM region shown in up to two views' for spec in page_specs)
    candidate_block = phrase_inventory_lines(phrase_inventory)
    return (
        'You are assigning semantic labels to highlighted raw PartSAM object regions.\n'
        f'Images 1-{context_count} are whole-object context views from different sides.\n'
        f'Images {context_count + 1} onward are region query cards. Each card has a large letter inside the highlighted target region.\n'
        'The highlight color is only an attention marker; ignore the color itself.\n\n'
        'Critical labeling rule:\n'
        '- Choose the best label from the Candidate labels list below, or use null if none of the candidates are visibly supported.\n'
        '- Do not invent labels outside the candidate list.\n'
        '- Do not label from captions alone; the highlighted region must support the chosen label.\n'
        '- Avoid generic labels if a more specific candidate fits: e.g. use front leg / rear leg / support rail instead of support.\n'
        '- Repeated symmetric parts may share the same label.\n\n'
        'Return JSON only with this schema:\n'
        '{"regions": [{"card_id": "A", "label": "seat", "label_source": "candidate", '
        '"specificity": "part", "visual_evidence": "highlight covers the horizontal seating surface", '
        '"variants": ["chair seat", "seating area"], "confidence": 0.84}]}\n\n'
        'Rules:\n'
        '- label must be exactly one candidate label string, or null.\n'
        '- variants must contain 0 to 2 short synonyms of the chosen label only.\n'
        '- confidence must be between 0 and 1.\n'
        '- visual_evidence must be a short phrase about visible shape/location, not a caption quote.\n\n'
        f'Candidate labels:\n{candidate_block}\n\n'
        f'Object captions:\n{caption_block}\n\n'
        f'Region cards on this page:\n{card_lines}\n'
    )



def build_refine_prompt(captions: Sequence[str], card_id: str, context_count: int, phrase_inventory: Sequence[Dict[str, Any]]) -> str:
    caption_block = '\n'.join(f'- {caption}' for caption in captions[:5])
    candidate_block = phrase_inventory_lines(phrase_inventory)
    return (
        'You are refining one semantic object-region label from multiple images.\n'
        f'Images 1-{context_count} are whole-object context views. The final image is region card {card_id}.\n'
        'Focus only on the highlighted target region with the large letter.\n'
        'Choose exactly one label from the Candidate labels list, or use null if none fit.\n'
        'Do not invent labels and do not guess from captions alone.\n\n'
        'Return JSON only:\n'
        '{"regions": [{"card_id": "A", "label": "seat", "label_source": "candidate", '
        '"specificity": "part", "visual_evidence": "highlight covers the horizontal seating surface", '
        '"variants": ["chair seat", "seating area"], "confidence": 0.84}]}\n\n'
        'Rules:\n'
        '- label must be exactly one candidate label string, or null.\n'
        '- variants must contain at most 2 short close variants.\n'
        '- confidence must be between 0 and 1.\n\n'
        f'Candidate labels:\n{candidate_block}\n\n'
        f'Object captions:\n{caption_block}\n'
    )


def parse_vocabulary_response(raw_text: str, *, min_labels: int, max_labels: int) -> Dict[str, Any]:
    salvaged = False
    try:
        payload = extract_json_payload(raw_text)
        object_class = normalize_text_label(payload.get('object_class')) or 'object'
        raw_items = payload.get('candidate_labels')
        if raw_items is None:
            raw_items = payload.get('labels', [])
        if not isinstance(raw_items, list):
            raw_items = []
    except Exception:
        salvaged = True
        object_match = re.search(r'"object_class"\s*:\s*"([^"\n]+)"', raw_text)
        object_class = normalize_text_label(object_match.group(1)) if object_match else 'object'
        object_class = object_class or 'object'
        raw_items = re.findall(r'"label"\s*:\s*"([^"\n]+)"', raw_text)
        payload = {'salvaged_from_text': True}
    invalid = {object_class, 'object', 'part', 'region', 'component', 'surface', 'thing'}
    labels: List[Dict[str, Any]] = []
    seen = set()
    for raw_item in raw_items:
        if isinstance(raw_item, str):
            label = clean_candidate_label(normalize_text_label(raw_item))
            aliases_raw = []
            kind = 'part'
            why = None
        elif isinstance(raw_item, dict):
            label = clean_candidate_label(normalize_text_label(raw_item.get('label') or raw_item.get('canonical_phrase')))
            aliases_raw = raw_item.get('aliases') or raw_item.get('variants') or []
            kind = normalize_text_label(raw_item.get('kind')) or 'part'
            why = raw_item.get('why') if isinstance(raw_item.get('why'), str) else None
        else:
            continue
        if label is None or label in invalid or label in seen:
            continue
        aliases: List[str] = []
        if isinstance(aliases_raw, list):
            for alias in aliases_raw:
                normalized = normalize_text_label(alias)
                if normalized and normalized != label and normalized not in aliases:
                    aliases.append(normalized)
        labels.append({'label': label, 'aliases': aliases[:4], 'kind': kind, 'why': why})
        seen.add(label)
        if len(labels) >= max_labels:
            break
    return {'object_class': object_class, 'candidate_labels': labels, 'raw_payload': payload, 'parse_ok': len(labels) >= min_labels, 'salvaged': salvaged}


def fallback_phrase_inventory_from_captions(captions: Sequence[str], *, max_labels: int) -> Dict[str, Any]:
    text = ' '.join(captions).lower()
    object_class = 'object'
    presets: List[str]
    if 'chair' in text:
        object_class = 'chair'
        presets = ['seat', 'backrest', 'front leg', 'rear leg', 'chair leg', 'support rail', 'crossbar', 'frame', 'fastener', 'connector', 'seat edge', 'back post']
    elif 'table' in text or 'desk' in text:
        object_class = 'table'
        presets = ['tabletop', 'leg', 'support rail', 'frame', 'drawer front', 'handle', 'shelf', 'base', 'connector', 'edge']
    elif 'cabinet' in text or 'shelf' in text or 'bookcase' in text:
        object_class = 'storage furniture'
        presets = ['shelf', 'side panel', 'back panel', 'door', 'drawer front', 'handle', 'base', 'top panel', 'leg', 'frame']
    elif 'car' in text or 'vehicle' in text:
        object_class = 'vehicle'
        presets = ['wheel', 'body', 'window', 'door', 'bumper', 'hood', 'roof', 'light', 'mirror', 'base']
    else:
        presets = ['base', 'body', 'top', 'side panel', 'front panel', 'back panel', 'leg', 'handle', 'edge', 'support', 'connector', 'decorative detail']
    labels = [{'label': label, 'aliases': [], 'kind': 'part', 'why': 'caption fallback'} for label in presets[:max_labels]]
    return {'object_class': object_class, 'candidate_labels': labels, 'raw_payload': None, 'parse_ok': False, 'fallback': True}


def build_label_lookup(phrase_inventory: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for item in phrase_inventory:
        label = normalize_text_label(item.get('label') or item.get('canonical_phrase'))
        if not label:
            continue
        lookup[label] = label
        kind = normalize_text_label(item.get('kind')) or 'part'
        lookup[f'{label} [{kind}]'] = label
        aliases = item.get('aliases') or item.get('variants') or []
        if isinstance(aliases, list):
            for alias in aliases:
                normalized = normalize_text_label(alias)
                if normalized:
                    lookup[normalized] = label
    return lookup


def canonicalize_result(result: Dict[str, Any], label_lookup: Dict[str, str]) -> Dict[str, Any]:
    raw_label = result.get('label')
    normalized = normalize_text_label(raw_label)
    mapped = label_lookup.get(normalized) if normalized else None
    out = dict(result)
    if normalized and mapped is None:
        out['unmatched_label'] = normalized
        out['label'] = None
        out['variants'] = []
        out['confidence'] = min(float(out.get('confidence') or 0.0), 0.25)
        return out
    out['label'] = mapped
    variants: List[str] = []
    if mapped:
        variants.append(mapped)
    for variant in result.get('variants') or []:
        variant_norm = normalize_text_label(variant)
        if not variant_norm:
            continue
        variant_mapped = label_lookup.get(variant_norm, variant_norm)
        if variant_mapped not in variants:
            variants.append(variant_mapped)
    out['variants'] = variants[:3]
    return out



def extract_json_payload(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith('```'):
        cleaned = cleaned.strip('`')
        if cleaned.startswith('json'):
            cleaned = cleaned[4:].strip()
    start = cleaned.find('{')
    end = cleaned.rfind('}')
    if start == -1 or end == -1 or end < start:
        raise ValueError(f'No JSON object found in VLM output: {text[:400]}')
    return json.loads(cleaned[start:end + 1])


def parse_response(raw_text: str, page_specs: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    payload = extract_json_payload(raw_text)
    items = payload.get('regions', [])
    valid_cards = {spec['card_id'] for spec in page_specs}
    parsed: Dict[str, Dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        card_id = str(item.get('card_id', '')).strip()
        if card_id not in valid_cards:
            continue
        label_raw = item.get('label')
        label = None
        if isinstance(label_raw, str):
            normalized = ' '.join(label_raw.strip().split()).lower()
            if normalized and normalized != 'null':
                label = normalized
        variants = []
        for value in item.get('variants', []) if isinstance(item.get('variants', []), list) else []:
            if isinstance(value, str):
                normalized = ' '.join(value.strip().split()).lower()
                if normalized and normalized not in variants:
                    variants.append(normalized)
        if label and label not in variants:
            variants.insert(0, label)
        variants = variants[:3]
        try:
            confidence = float(item.get('confidence'))
        except Exception:
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))
        parsed[card_id] = {
            'label': label,
            'variants': variants,
            'confidence': confidence,
            'label_source': item.get('label_source'),
            'specificity': item.get('specificity'),
            'visual_evidence': item.get('visual_evidence'),
            'raw': item,
        }
    return parsed


def select_region_candidates_v4(
    regions: Sequence[Dict[str, Any]],
    region_view_records: Dict[str, List[Dict[str, Any]]],
    *,
    min_visible_pixels: int,
    min_face_count: int,
    min_query_regions: int,
    limit: int,
    coverage_target: float,
) -> List[Dict[str, Any]]:
    eligible: List[Dict[str, Any]] = []
    total_area = sum(float(max(region.get('approx_area', 0.0), 0.0)) for region in regions)
    total_area = max(total_area, 1e-8)
    for region in regions:
        views = region_view_records.get(region['region_id'], [])
        if not views:
            continue
        ordered_views = sorted(views, key=lambda item: int(item.get('pixel_count', 0)), reverse=True)
        best_view = ordered_views[0]
        if int(best_view.get('pixel_count', 0)) < min_visible_pixels:
            continue
        if int(region.get('face_count', 0)) < min_face_count:
            continue
        approx_area = float(max(region.get('approx_area', 0.0), 0.0))
        coverage_weight = approx_area / total_area
        diversity = min(len(ordered_views), 3)
        selection_score = float(best_view.get('pixel_count', 0)) * (0.6 + 0.4 * diversity) * max(coverage_weight, 0.01)
        candidate = dict(region)
        candidate['best_view'] = best_view
        candidate['ordered_views'] = ordered_views
        candidate['selection_score'] = selection_score
        candidate['coverage_weight'] = coverage_weight
        eligible.append(candidate)
    eligible.sort(key=lambda item: (item['selection_score'], item.get('face_count', 0)), reverse=True)
    selected: List[Dict[str, Any]] = []
    covered = 0.0
    for candidate in eligible:
        if len(selected) >= limit:
            break
        if len(selected) < min_query_regions or covered < coverage_target:
            selected.append(candidate)
            covered += float(candidate.get('coverage_weight', 0.0))
        else:
            break
    return selected


def close_pil_images(images: Sequence[Any]) -> None:
    for image in images:
        if isinstance(image, Image.Image):
            try:
                image.close()
            except Exception:
                pass


def trim_process_memory() -> None:
    gc.collect()
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass


def render_query_images_for_candidate(
    candidate: Dict[str, Any],
    *,
    card_id: str,
    views_per_region: int,
    original_rgba_by_view: Dict[int, Image.Image],
    region_masks_by_view: Dict[int, Dict[str, np.ndarray]],
) -> Tuple[Image.Image, Dict[str, Any]]:
    chosen_views = choose_top_views(candidate.get('ordered_views', []), views_per_region)
    region_images: List[Image.Image] = []
    for view_rank, view_record in enumerate(chosen_views, start=1):
        view_index = int(view_record['view_index'])
        image_rgba = original_rgba_by_view[view_index]
        mask = region_masks_by_view[view_index][candidate['region_id']]
        region_images.append(
            tinted_region_view(
                image_rgba,
                mask,
                segment_rgb=candidate['segment_rgb'],
                card_id=card_id,
                subtitle=f'view {view_rank}',
            )
        )
    card_image = compose_region_card(card_id, candidate['segment_rgb'], region_images)
    return card_image, {
        'card_id': card_id,
        'region_id': candidate['region_id'],
        'view_indices': [int(item['view_index']) for item in chosen_views],
        'pixel_counts': [int(item['pixel_count']) for item in chosen_views],
    }


def main() -> None:
    args = parse_args()

    metadata_path = os.path.join(args.output_dir, 'metadata.csv')
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f'metadata.csv not found at {metadata_path}')

    semantic_dir = os.path.join(args.output_dir, 'semantic_regions')
    diagnostics_dir = os.path.join(args.output_dir, 'semantic_region_diagnostics')
    query_dir = os.path.join(diagnostics_dir, 'query_pages')
    query_asset_dir = os.path.join(diagnostics_dir, 'query_assets')
    prompt_dir = os.path.join(diagnostics_dir, 'query_prompts')
    raw_dir = os.path.join(diagnostics_dir, 'raw_responses')
    ensure_dir(semantic_dir)
    ensure_dir(diagnostics_dir)
    ensure_dir(query_dir)
    ensure_dir(prompt_dir)
    ensure_dir(raw_dir)

    metadata = pd.read_csv(metadata_path)
    rows = read_rows(args, metadata)
    print(f'Processing {len(rows)} objects for semantic regions with the constrained-vocabulary VLM.', flush=True)

    output_csv = os.path.join(args.output_dir, f'semantic_regions_{args.rank}.csv')
    diagnostics_jsonl = os.path.join(diagnostics_dir, f'semantic_regions_diagnostics_{args.rank}.jsonl')
    record_fields = [
        'sha256',
        'semantic_regions_available',
        'semantic_regions_path',
        'semantic_regions_version',
        'semantic_regions_num_regions',
        'semantic_regions_num_labeled_regions',
        'semantic_regions_mean_confidence',
        'semantic_regions_min_confidence',
        'semantic_regions_max_confidence',
        'semantic_regions_alignment_mean_iou',
        'semantic_regions_alignment_min_iou',
        'semantic_regions_error',
    ]

    with open(output_csv, 'w', encoding='utf-8', newline='') as csv_f, open(diagnostics_jsonl, 'w', encoding='utf-8') as diag_f:
        writer = csv.DictWriter(csv_f, fieldnames=record_fields)
        writer.writeheader()

        with nullcontext(VLMClient(args.vlm_api_base, args.vlm_model)) as vlm_client:

            for _, row in rows.iterrows():
                sha256 = row['sha256']
                t0 = time.perf_counter()
                summary_row = {key: None for key in record_fields}
                summary_row['sha256'] = sha256
                diag_payload: Dict[str, Any] = {'sha256': sha256, 'status': 'error'}
                context_images: List[Image.Image] = []
                original_rgba_by_view: Dict[int, Image.Image] = {}
                region_masks_by_view: Dict[int, Dict[str, np.ndarray]] = {}
                alignment_records: List[Dict[str, Any]] = []
                region_view_records: Dict[str, List[Dict[str, Any]]] = {}
                segmented: Optional[Dict[str, Any]] = None
                frames: List[Dict[str, Any]] = []
                try:
                    captions = parse_caption_list(row.get('captions'))
                    if not captions:
                        raise ValueError('missing_captions')

                    segmented_path = resolve_segmented_path(args.output_dir, row)
                    render_root = resolve_render_root(args.output_dir, sha256)
                    transforms_path = os.path.join(render_root, 'transforms.json')
                    if not os.path.exists(segmented_path):
                        raise FileNotFoundError(f'missing_segmented_mesh: {segmented_path}')
                    if not os.path.exists(transforms_path):
                        raise FileNotFoundError(f'missing_transforms: {transforms_path}')

                    with open(transforms_path, 'r', encoding='utf-8') as f:
                        transforms_data = json.load(f)
                    frames = transforms_data.get('frames', [])
                    if not frames:
                        raise ValueError(f'no_frames_in_transforms: {transforms_path}')

                    segmented = load_segmented_regions(segmented_path)
                    selected_view_indices = evenly_spaced_indices(len(frames), args.max_views)
                    region_view_records: Dict[str, List[Dict[str, Any]]] = {region['region_id']: [] for region in segmented['regions']}
                    alignment_records: List[Dict[str, Any]] = []
                    region_masks_by_view: Dict[int, Dict[str, np.ndarray]] = {}
                    original_rgba_by_view: Dict[int, Image.Image] = {}

                    prep_t0 = time.perf_counter()
                    for view_index in selected_view_indices:
                        frame = frames[view_index]
                        original_path = os.path.join(render_root, frame['file_path'])
                        if not os.path.exists(original_path):
                            continue
                        original_rgba = load_rgba(original_path)
                        original_rgba_by_view[view_index] = original_rgba
                        width, height = original_rgba.size
                        segmented_rgba = rasterize_face_color_mesh(
                            segmented['vertices'],
                            segmented['faces'],
                            segmented['face_rgb'],
                            frame,
                            width,
                            height,
                        )
                        alignment_record = build_alignment_record(frame, original_rgba, segmented_rgba)
                        alignment_record['view_index'] = int(view_index)
                        alignment_records.append(alignment_record)
                        region_masks = render_region_masks(segmented_rgba, segmented['regions'])
                        region_masks_by_view[view_index] = region_masks
                        for region in segmented['regions']:
                            mask = region_masks[region['region_id']]
                            pixel_count = int(mask.sum())
                            if pixel_count <= 0:
                                continue
                            ys, xs = np.nonzero(mask)
                            if len(xs) == 0:
                                continue
                            bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
                            region_view_records[region['region_id']].append({
                                'view_index': int(view_index),
                                'file_path': frame['file_path'],
                                'pixel_count': pixel_count,
                                'bbox': bbox,
                            })
                    prep_s = time.perf_counter() - prep_t0

                    if not alignment_records:
                        raise ValueError('no_valid_views')

                    context_view_records = sorted(alignment_records, key=lambda item: item['view_index'])
                    if len(context_view_records) > args.context_view_count:
                        idx = np.linspace(0, len(context_view_records) - 1, num=args.context_view_count, dtype=int)
                        context_view_records = [context_view_records[int(i)] for i in idx.tolist()]
                    context_images = [context_view_image(original_rgba_by_view[int(item['view_index'])], slot_index=index + 1) for index, item in enumerate(context_view_records)]

                    candidates = select_region_candidates_v4(
                        segmented['regions'],
                        region_view_records,
                        min_visible_pixels=args.min_mask_pixels,
                        min_face_count=args.min_face_count,
                        min_query_regions=args.min_query_regions,
                        limit=args.query_region_limit,
                        coverage_target=args.coverage_target,
                    )

                    region_results: Dict[str, Dict[str, Any]] = {
                        region['region_id']: {
                            'canonical_phrase': None,
                            'canonical_confidence': None,
                            'canonical_margin': 0.0,
                            'top_phrases': [],
                            'top_phrase_confidences': [],
                            'supporting_views': [],
                            'view_scores': region_view_records.get(region['region_id'], []),
                            'score_summary': {},
                            'variants': [],
                        }
                        for region in segmented['regions']
                    }

                    vlm_t0 = time.perf_counter()
                    vocab_t0 = time.perf_counter()
                    vocab_prompt = build_vocabulary_prompt(captions, len(context_images), args.vocab_min_labels, args.vocab_max_labels)
                    vocab_board = compose_query_board(sha256, context_images, [], 'object-specific candidate vocabulary query')
                    vocab_board_path = os.path.join(query_dir, f'{sha256}_vocab.png')
                    vocab_prompt_path = os.path.join(prompt_dir, f'{sha256}_vocab.txt')
                    vocab_raw_path = os.path.join(raw_dir, f'{sha256}_vocab.txt')
                    vocab_bundle = []
                    if not args.disable_query_images:
                        vocab_bundle = save_query_image_bundle(query_asset_dir, sha256, 'vocab', context_images, [])
                        vocab_board.save(vocab_board_path)
                    with open(vocab_prompt_path, 'w', encoding='utf-8') as f:
                        f.write(vocab_prompt)
                    vocab_raw_response = label_with_images(vlm_client, vocab_prompt, context_images, max_tokens=args.vocab_max_tokens)
                    vocab_board.close()
                    with open(vocab_raw_path, 'w', encoding='utf-8') as f:
                        f.write(vocab_raw_response)
                    vocab_error = None
                    try:
                        vocabulary_payload = parse_vocabulary_response(
                            vocab_raw_response,
                            min_labels=args.vocab_min_labels,
                            max_labels=args.vocab_max_labels,
                        )
                    except Exception as vocab_exc:
                        vocab_error = str(vocab_exc)
                        vocabulary_payload = fallback_phrase_inventory_from_captions(captions, max_labels=args.vocab_max_labels)
                    if len(vocabulary_payload.get('candidate_labels', [])) < args.vocab_min_labels:
                        vocab_error = vocab_error or 'insufficient_candidate_labels'
                        fallback_payload = fallback_phrase_inventory_from_captions(captions, max_labels=args.vocab_max_labels)
                        existing_labels = {item['label'] for item in vocabulary_payload.get('candidate_labels', [])}
                        for item in fallback_payload.get('candidate_labels', []):
                            if item['label'] not in existing_labels and len(vocabulary_payload['candidate_labels']) < args.vocab_max_labels:
                                vocabulary_payload['candidate_labels'].append(item)
                                existing_labels.add(item['label'])
                        vocabulary_payload['parse_ok'] = False
                        vocabulary_payload['fallback_augmented'] = True
                    phrase_inventory = vocabulary_payload.get('candidate_labels', [])
                    label_lookup = build_label_lookup(phrase_inventory)
                    vocab_s = time.perf_counter() - vocab_t0
                    vocab_record = {
                        'query_board_path': os.path.relpath(vocab_board_path, args.output_dir),
                        'prompt_path': os.path.relpath(vocab_prompt_path, args.output_dir),
                        'raw_response_path': os.path.relpath(vocab_raw_path, args.output_dir),
                        'input_image_paths': [os.path.relpath(path, args.output_dir) for path in vocab_bundle],
                        'raw_response': vocab_raw_response,
                        'parse_error': vocab_error,
                        'object_class': vocabulary_payload.get('object_class'),
                        'parse_ok': vocabulary_payload.get('parse_ok'),
                        'salvaged': vocabulary_payload.get('salvaged', False),
                    }

                    page_records: List[Dict[str, Any]] = []
                    for page_idx, start in enumerate(range(0, len(candidates), args.regions_per_page)):
                        page_candidates = candidates[start:start + args.regions_per_page]
                        page_specs: List[Dict[str, Any]] = []
                        region_query_images: List[Image.Image] = []
                        for card_index, candidate in enumerate(page_candidates):
                            card_id = card_id_for(card_index)
                            card_image, spec = render_query_images_for_candidate(
                                candidate,
                                card_id=card_id,
                                views_per_region=args.views_per_region,
                                original_rgba_by_view=original_rgba_by_view,
                                region_masks_by_view=region_masks_by_view,
                            )
                            page_specs.append(spec)
                            region_query_images.append(card_image)
                        if not page_specs:
                            continue
                        prompt = build_page_prompt(captions, page_specs, len(context_images), phrase_inventory)
                        query_board = compose_query_board(sha256, context_images, region_query_images, 'constrained-vocabulary query')
                        board_path = os.path.join(query_dir, f'{sha256}_page{page_idx:02d}.png')
                        prompt_path = os.path.join(prompt_dir, f'{sha256}_page{page_idx:02d}.txt')
                        raw_path = os.path.join(raw_dir, f'{sha256}_page{page_idx:02d}.txt')
                        image_bundle = []
                        if not args.disable_query_images:
                            image_bundle = save_query_image_bundle(
                                query_asset_dir,
                                sha256,
                                f'page{page_idx:02d}',
                                context_images,
                                region_query_images,
                            )
                            query_board.save(board_path)
                        with open(prompt_path, 'w', encoding='utf-8') as f:
                            f.write(prompt)
                        raw_response = label_with_images(vlm_client, prompt, [*context_images, *region_query_images], max_tokens=args.vlm_max_tokens)
                        query_board.close()
                        with open(raw_path, 'w', encoding='utf-8') as f:
                            f.write(raw_response)
                        fallback_by_card_id: Dict[str, Dict[str, Any]] = {}
                        fallback_records: List[Dict[str, Any]] = []
                        parse_error: Optional[str] = None
                        try:
                            parsed = parse_response(raw_response, page_specs)
                        except Exception as page_exc:
                            parsed = {}
                            parse_error = str(page_exc)
                            for fallback_index, (spec, card_image) in enumerate(zip(page_specs, region_query_images)):
                                fallback_prompt = build_refine_prompt(captions, spec['card_id'], len(context_images), phrase_inventory)
                                fallback_board = compose_query_board(sha256, context_images, [card_image], 'fallback constrained single-region query')
                                fallback_board_path = os.path.join(query_dir, f'{sha256}_page{page_idx:02d}_fallback{fallback_index:02d}.png')
                                fallback_prompt_path = os.path.join(prompt_dir, f'{sha256}_page{page_idx:02d}_fallback{fallback_index:02d}.txt')
                                fallback_raw_path = os.path.join(raw_dir, f'{sha256}_page{page_idx:02d}_fallback{fallback_index:02d}.txt')
                                fallback_bundle = []
                                if not args.disable_query_images:
                                    fallback_bundle = save_query_image_bundle(
                                        query_asset_dir,
                                        sha256,
                                        f'page{page_idx:02d}_fallback{fallback_index:02d}',
                                        context_images,
                                        [card_image],
                                    )
                                    fallback_board.save(fallback_board_path)
                                with open(fallback_prompt_path, 'w', encoding='utf-8') as f:
                                    f.write(fallback_prompt)
                                fallback_raw = label_with_images(vlm_client, fallback_prompt, [*context_images, card_image], max_tokens=args.vlm_max_tokens)
                                fallback_board.close()
                                with open(fallback_raw_path, 'w', encoding='utf-8') as f:
                                    f.write(fallback_raw)
                                fallback_record = {
                                    'card_id': spec['card_id'],
                                    'region_id': spec['region_id'],
                                    'query_board_path': os.path.relpath(fallback_board_path, args.output_dir),
                                    'prompt_path': os.path.relpath(fallback_prompt_path, args.output_dir),
                                    'raw_response_path': os.path.relpath(fallback_raw_path, args.output_dir),
                                    'input_image_paths': [os.path.relpath(path, args.output_dir) for path in fallback_bundle],
                                    'raw_response': fallback_raw,
                                }
                                try:
                                    fallback_parsed = parse_response(fallback_raw, [spec])
                                except Exception as fallback_exc:
                                    fallback_record['parse_error'] = str(fallback_exc)
                                    fallback_records.append(fallback_record)
                                    continue
                                parsed.update(fallback_parsed)
                                fallback_by_card_id[spec['card_id']] = fallback_record
                                fallback_records.append(fallback_record)
                        for spec in page_specs:
                            result = parsed.get(spec['card_id'])
                            if result is None:
                                continue
                            result = canonicalize_result(result, label_lookup)
                            region_id = spec['region_id']
                            result_source = fallback_by_card_id.get(spec['card_id'])
                            score_summary = {
                                'label_backend': DEFAULT_VERSION,
                                'page_index': int(page_idx),
                                'query_board_path': os.path.relpath(board_path, args.output_dir),
                                'prompt_path': os.path.relpath(prompt_path, args.output_dir),
                                'raw_response_path': os.path.relpath(raw_path, args.output_dir),
                                'input_image_paths': [os.path.relpath(path, args.output_dir) for path in image_bundle],
                            }
                            if result_source is not None:
                                score_summary.update({
                                    'fallback_query_board_path': result_source['query_board_path'],
                                    'fallback_prompt_path': result_source['prompt_path'],
                                    'fallback_raw_response_path': result_source['raw_response_path'],
                                    'fallback_input_image_paths': result_source['input_image_paths'],
                                })
                            region_results[region_id] = {
                                'canonical_phrase': result['label'],
                                'canonical_confidence': result['confidence'] if result['label'] is not None else None,
                                'canonical_margin': 0.0,
                                'top_phrases': result['variants'],
                                'top_phrase_confidences': [result['confidence']] + [None] * max(0, len(result['variants']) - 1),
                                'supporting_views': spec['view_indices'],
                                'view_scores': region_view_records.get(region_id, []),
                                'score_summary': score_summary,
                                'variants': result['variants'],
                                'label_source': result.get('label_source'),
                                'specificity': result.get('specificity'),
                                'visual_evidence': result.get('visual_evidence'),
                                'unmatched_label': result.get('unmatched_label'),
                            }
                        page_record = {
                            'page_index': int(page_idx),
                            'query_board_path': os.path.relpath(board_path, args.output_dir),
                            'prompt_path': os.path.relpath(prompt_path, args.output_dir),
                            'raw_response_path': os.path.relpath(raw_path, args.output_dir),
                            'input_image_paths': [os.path.relpath(path, args.output_dir) for path in image_bundle],
                            'regions': page_specs,
                            'raw_response': raw_response,
                        }
                        if parse_error is not None:
                            page_record['parse_error'] = parse_error
                            page_record['fallback_queries'] = fallback_records
                        page_records.append(page_record)
                        close_pil_images(region_query_images)

                    refine_records: List[Dict[str, Any]] = []
                    if args.refine_low_confidence:
                        refine_targets = []
                        for candidate in candidates:
                            result = region_results[candidate['region_id']]
                            conf = result.get('canonical_confidence')
                            if result.get('canonical_phrase') is None or conf is None or float(conf) < args.refine_confidence_threshold:
                                refine_targets.append(candidate)
                        refine_targets = refine_targets[:args.max_refine_regions]
                        for refine_index, candidate in enumerate(refine_targets):
                            card_id = 'A'
                            card_image, spec = render_query_images_for_candidate(
                                candidate,
                                card_id=card_id,
                                views_per_region=max(args.views_per_region, 2),
                                original_rgba_by_view=original_rgba_by_view,
                                region_masks_by_view=region_masks_by_view,
                            )
                            prompt = build_refine_prompt(captions, card_id, len(context_images), phrase_inventory)
                            board_path = os.path.join(query_dir, f'{sha256}_refine{refine_index:02d}.png')
                            prompt_path = os.path.join(prompt_dir, f'{sha256}_refine{refine_index:02d}.txt')
                            raw_path = os.path.join(raw_dir, f'{sha256}_refine{refine_index:02d}.txt')
                            query_board = compose_query_board(sha256, context_images, [card_image], 'constrained refine query')
                            image_bundle = []
                            if not args.disable_query_images:
                                image_bundle = save_query_image_bundle(
                                    query_asset_dir,
                                    sha256,
                                    f'refine{refine_index:02d}',
                                    context_images,
                                    [card_image],
                                )
                                query_board.save(board_path)
                            with open(prompt_path, 'w', encoding='utf-8') as f:
                                f.write(prompt)
                            raw_response = label_with_images(vlm_client, prompt, [*context_images, card_image], max_tokens=args.vlm_max_tokens)
                            query_board.close()
                            with open(raw_path, 'w', encoding='utf-8') as f:
                                f.write(raw_response)
                            parsed = parse_response(raw_response, [spec])
                            result = parsed.get(card_id)
                            if result is None:
                                continue
                            result = canonicalize_result(result, label_lookup)
                            region_results[candidate['region_id']] = {
                                'canonical_phrase': result['label'],
                                'canonical_confidence': result['confidence'] if result['label'] is not None else None,
                                'canonical_margin': 0.0,
                                'top_phrases': result['variants'],
                                'top_phrase_confidences': [result['confidence']] + [None] * max(0, len(result['variants']) - 1),
                                'supporting_views': spec['view_indices'],
                                'view_scores': region_view_records.get(candidate['region_id'], []),
                                'score_summary': {
                                    'label_backend': DEFAULT_VERSION,
                                    'refine_index': int(refine_index),
                                    'query_board_path': os.path.relpath(board_path, args.output_dir),
                                    'prompt_path': os.path.relpath(prompt_path, args.output_dir),
                                    'raw_response_path': os.path.relpath(raw_path, args.output_dir),
                                    'input_image_paths': [os.path.relpath(path, args.output_dir) for path in image_bundle],
                                },
                                'variants': result['variants'],
                                'label_source': result.get('label_source'),
                                'specificity': result.get('specificity'),
                                'visual_evidence': result.get('visual_evidence'),
                                'unmatched_label': result.get('unmatched_label'),
                            }
                            refine_records.append({
                                'refine_index': int(refine_index),
                                'region_id': candidate['region_id'],
                                'query_board_path': os.path.relpath(board_path, args.output_dir),
                                'raw_response_path': os.path.relpath(raw_path, args.output_dir),
                                'raw_response': raw_response,
                            })
                            close_pil_images([card_image])
                    vlm_s = time.perf_counter() - vlm_t0

                    regions: List[Dict[str, Any]] = []
                    for region in segmented['regions']:
                        record = dict(region)
                        record.update(region_results[region['region_id']])
                        regions.append(record)

                    labeled_confidences = [float(region['canonical_confidence']) for region in regions if region.get('canonical_phrase') and region.get('canonical_confidence') is not None]
                    alignment_ious = [float(record['silhouette_iou']) for record in alignment_records]
                    best_alignment = max(alignment_records, key=lambda item: item['silhouette_iou']) if alignment_records else None
                    worst_alignment = min(alignment_records, key=lambda item: item['silhouette_iou']) if alignment_records else None
                    total_s = time.perf_counter() - t0
                    queried_region_ids = [candidate['region_id'] for candidate in candidates]
                    queried_coverage = float(sum(float(candidate.get('coverage_weight', 0.0)) for candidate in candidates))

                    sidecar_rel = os.path.join('semantic_regions', f'{sha256}.json')
                    sidecar = {
                        'schema_version': DEFAULT_VERSION,
                        'sha256': sha256,
                        'captions': captions,
                        'object_class': vocabulary_payload.get('object_class'),
                        'phrase_inventory': phrase_inventory,
                        'vocabulary_query': vocab_record,
                        'segmented_mesh_path': os.path.relpath(segmented_path, args.output_dir),
                        'render_root': os.path.relpath(render_root, args.output_dir),
                        'phrase_generator_model': {'name': args.vlm_model, 'backend': DEFAULT_VERSION, 'task': 'object_specific_candidate_vocabulary'},
                        'region_scorer_model': {'name': args.vlm_model, 'backend': DEFAULT_VERSION},
                        'selected_views': alignment_records,
                        'query_pages': page_records,
                        'refine_pages': refine_records,
                        'query_strategy': {
                            'query_region_limit': int(args.query_region_limit),
                            'min_query_regions': int(args.min_query_regions),
                            'coverage_target': float(args.coverage_target),
                            'views_per_region': int(args.views_per_region),
                            'context_view_count': int(args.context_view_count),
                            'regions_per_page': int(args.regions_per_page),
                            'queried_region_ids': queried_region_ids,
                            'queried_coverage_estimate': queried_coverage,
                            'vocab_label_count': len(phrase_inventory),
                            'vocab_labels': [item.get('label') for item in phrase_inventory],
                        },
                        'timing': {
                            'prep_s': prep_s,
                            'vocab_s': vocab_s,
                            'vlm_s': vlm_s,
                            'total_s': total_s,
                            'page_count': len(page_records),
                            'candidate_region_count': len(candidates),
                            'refine_count': len(refine_records),
                        },
                        'summary': {
                            'num_regions': int(len(regions)),
                            'num_labeled_regions': int(sum(1 for region in regions if region.get('canonical_phrase'))),
                            'mean_confidence': mean_or_none(labeled_confidences),
                            'min_confidence': min_or_none(labeled_confidences),
                            'max_confidence': max_or_none(labeled_confidences),
                            'alignment_mean_iou': mean_or_none(alignment_ious),
                            'alignment_min_iou': min_or_none(alignment_ious),
                            'alignment_best_view': None if best_alignment is None else best_alignment['file_path'],
                            'alignment_worst_view': None if worst_alignment is None else worst_alignment['file_path'],
                        },
                        'regions': regions,
                        'semantic_regions_path': sidecar_rel,
                    }
                    sidecar_path = os.path.join(args.output_dir, sidecar_rel)
                    write_json(sidecar_path, sidecar)
                    summary_row.update(sidecar_summary(sidecar))
                    diag_payload.update({
                        'status': 'ok',
                        'num_regions': sidecar['summary']['num_regions'],
                        'num_labeled_regions': sidecar['summary']['num_labeled_regions'],
                        'alignment_mean_iou': sidecar['summary']['alignment_mean_iou'],
                        'timing': sidecar['timing'],
                        'query_strategy': sidecar['query_strategy'],
                    })
                except Exception as exc:
                    summary_row['semantic_regions_available'] = False
                    summary_row['semantic_regions_error'] = str(exc)
                    diag_payload['error'] = str(exc)
                finally:
                    close_pil_images(context_images)
                    close_pil_images(list(original_rgba_by_view.values()))
                    context_images.clear()
                    original_rgba_by_view.clear()
                    region_masks_by_view.clear()
                    alignment_records.clear()
                    region_view_records.clear()
                    frames = []
                    segmented = None
                    trim_process_memory()
                writer.writerow(summary_row)
                csv_f.flush()
                diag_f.write(json.dumps(diag_payload) + '\n')
                diag_f.flush()
                print(f'[{sha256}] {diag_payload.get("status", "error")}', flush=True)


if __name__ == '__main__':
    main()
