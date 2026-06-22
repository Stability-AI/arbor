from __future__ import annotations

import argparse
import base64
import json
import random
import shutil
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

import open3d as o3d

from .evaluation import evaluate_prediction
from .inference import ArborPipeline, ConstraintSet, DEFAULT_MODEL_DIR, DEFAULT_MODEL_REPO


BRIDGE_VERSION = "0.2.0"
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
DEFAULT_PORT = 8765
DEFAULT_HOST = "127.0.0.1"
DEFAULT_METHOD = "arbor_mb"


class BridgeRequestError(RuntimeError):
    pass


@dataclass(frozen=True)
class BridgeRuntimeConfig:
    model_dir: str | Path = DEFAULT_MODEL_DIR
    model_repo: str = DEFAULT_MODEL_REPO
    checkpoint: str | Path | None = None
    config: str | Path | None = None
    device: str = "cuda"
    download: bool = True
    steps: int = 50
    cfg_text_strength: float = 3.0
    cfg_geo_strength: float = 1.5
    cfg_cross_strength: float = 0.0
    occ_threshold: float = 0.0
    slat_steps: int | None = None
    slat_cfg_strength: float | None = None
    eval_resolution: int = 64
    eval_render: bool = True
    eval_save_gif: bool = False
    tile_resolution: int = 512
    render_sample_count: int = 60000


@dataclass
class JobRecord:
    job_id: str
    title: str
    prompt: str
    variant_count: int
    method_name: str
    job_dir: Path
    manifest_path: Path
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    status: str = "queued"
    current_stage: str = "queued"
    current_variant_index: int | None = None
    completed_variants: int = 0
    error_message: str = ""
    bundle_path: Path | None = None
    runtime_samples: list[float] = field(default_factory=list)
    variant_results: list[dict[str, Any]] = field(default_factory=list)

    def eta_seconds(self) -> float | None:
        if self.status not in {"queued", "running"}:
            return 0.0
        if not self.runtime_samples:
            return None
        remaining = max(0, int(self.variant_count) - int(self.completed_variants))
        if remaining <= 0:
            return 0.0
        return float(sum(self.runtime_samples) / len(self.runtime_samples)) * float(remaining)

    def elapsed_seconds(self) -> float:
        end = self.finished_at or time.time()
        start = self.started_at or self.created_at
        return max(0.0, float(end - start))

    def to_payload(self, *, queue_position: int | None = None) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "title": self.title,
            "prompt": self.prompt,
            "method_name": self.method_name,
            "status": self.status,
            "current_stage": self.current_stage,
            "current_variant_index": self.current_variant_index,
            "completed_variants": self.completed_variants,
            "variant_count": self.variant_count,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_seconds": self.elapsed_seconds(),
            "eta_seconds": self.eta_seconds(),
            "error_message": self.error_message,
            "queue_position": queue_position,
            "bundle_ready": self.bundle_path is not None and self.bundle_path.is_file(),
            "bundle_url": f"/jobs/{self.job_id}/bundle.zip" if self.bundle_path is not None else "",
            "variant_results": list(self.variant_results),
        }


def _ensure_dir(path: str | Path) -> Path:
    output = Path(path).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    return output


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return output


def _read_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _slugify(raw: str, *, fallback: str = "job") -> str:
    text = "".join(ch.lower() if ch.isalnum() else "-" for ch in str(raw or "").strip())
    parts = [part for part in text.split("-") if part]
    return "-".join(parts[:8]) if parts else fallback


def _relative_safe_path(root: Path, relative_path: str) -> Path:
    path = (root / relative_path).resolve()
    resolved_root = root.resolve()
    if resolved_root not in path.parents and path != resolved_root:
        raise BridgeRequestError(f"Path escapes request archive: {relative_path}")
    return path


def _safe_extract_zip(archive_path: Path, output_dir: Path) -> None:
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            name = member.filename.replace("\\", "/")
            if name.endswith("/"):
                continue
            target = _relative_safe_path(output_dir, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as source, target.open("wb") as handle:
                shutil.copyfileobj(source, handle)


def _write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _merge_mesh_files(mesh_paths: list[Path], output_path: Path) -> Path:
    merged = o3d.geometry.TriangleMesh()
    vertex_offset = 0
    vertices = []
    triangles = []
    for mesh_path in mesh_paths:
        mesh = o3d.io.read_triangle_mesh(str(mesh_path))
        if not mesh.has_vertices() or not mesh.has_triangles():
            continue
        verts = list(mesh.vertices)
        tris = list(mesh.triangles)
        vertices.extend(verts)
        triangles.extend([[int(i) + vertex_offset for i in tri] for tri in tris])
        vertex_offset += len(verts)
    if not vertices or not triangles:
        raise BridgeRequestError(f"No valid triangles found in constraint set: {[str(path) for path in mesh_paths]}")
    merged.vertices = o3d.utility.Vector3dVector(vertices)
    merged.triangles = o3d.utility.Vector3iVector(triangles)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(output_path), merged):
        raise BridgeRequestError(f"Failed to write merged mesh: {output_path}")
    return output_path


def derive_variant_seeds(base_seed: int, variant_count: int) -> list[int]:
    rng = random.Random(int(base_seed))
    seen: set[int] = set()
    seeds: list[int] = []
    while len(seeds) < int(variant_count):
        candidate = int(rng.randrange(0, 2**31 - 1))
        if candidate in seen:
            continue
        seen.add(candidate)
        seeds.append(candidate)
    return seeds


def _constraint_descriptor(items: list[dict[str, Any]], paths: tuple[Path, ...], merged_path: Path | None) -> dict[str, Any]:
    return {
        "count": len(paths),
        "objects": [
            {
                "index": int(index),
                "name": str(item.get("name", "") or path.stem),
                "relative_path": str(item.get("file", "") or ""),
                "resolved_path": str(path.resolve()),
            }
            for index, (item, path) in enumerate(zip(items, paths, strict=False))
        ],
        "merged_path": str(merged_path.resolve()) if merged_path is not None else "",
    }


class WarmArborRunner:
    def __init__(self, repo_root: Path, runtime: BridgeRuntimeConfig):
        self.repo_root = Path(repo_root).resolve()
        self.runtime = runtime
        self._pipeline: ArborPipeline | None = None
        self._lock = threading.Lock()

    def warm(self) -> None:
        with self._lock:
            if self._pipeline is not None:
                return
            pipeline = ArborPipeline(
                model_dir=self.runtime.model_dir,
                model_repo=self.runtime.model_repo,
                checkpoint=self.runtime.checkpoint,
                config=self.runtime.config,
                device=self.runtime.device,
                download=self.runtime.download,
            )
            pipeline.load()
            self._pipeline = pipeline

    def run(
        self,
        *,
        prompt: str,
        constraints: ConstraintSet,
        output_dir: Path,
        seed: int,
        generation_overrides: Mapping[str, Any] | None = None,
    ):
        self.warm()
        assert self._pipeline is not None
        options = {
            "steps": self.runtime.steps,
            "cfg_text_strength": self.runtime.cfg_text_strength,
            "cfg_geo_strength": self.runtime.cfg_geo_strength,
            "cfg_cross_strength": self.runtime.cfg_cross_strength,
            "occ_threshold": self.runtime.occ_threshold,
            "slat_steps": self.runtime.slat_steps,
            "slat_cfg_strength": self.runtime.slat_cfg_strength,
        }
        if generation_overrides:
            for key, value in generation_overrides.items():
                if value is not None:
                    options[key] = value
        return self._pipeline.run(
            prompt=prompt,
            constraints=constraints,
            output_dir=output_dir,
            seed=int(seed),
            steps=int(options["steps"]),
            cfg_text_strength=float(options["cfg_text_strength"]),
            cfg_geo_strength=float(options["cfg_geo_strength"]),
            cfg_cross_strength=float(options["cfg_cross_strength"]),
            occ_threshold=float(options["occ_threshold"]),
            slat_steps=int(options["slat_steps"]) if options.get("slat_steps") not in (None, "", 0) else None,
            slat_cfg_strength=float(options["slat_cfg_strength"]) if options.get("slat_cfg_strength") not in (None, "") and float(options["slat_cfg_strength"]) >= 0 else None,
        )


class BlenderBridgeState:
    def __init__(
        self,
        *,
        repo_root: Path,
        work_root: Path,
        method_name: str,
        runtime: BridgeRuntimeConfig,
        max_archive_bytes: int = MAX_ARCHIVE_BYTES,
        warm_start: bool = True,
    ):
        self.repo_root = Path(repo_root).resolve()
        self.work_root = _ensure_dir(work_root)
        self.jobs_root = _ensure_dir(self.work_root / "jobs")
        self.method_name = str(method_name)
        self.runtime = runtime
        self.max_archive_bytes = int(max_archive_bytes)
        self.runner = WarmArborRunner(self.repo_root, runtime)
        self._jobs: dict[str, JobRecord] = {}
        self._queue: list[str] = []
        self._cv = threading.Condition()
        self._shutdown = False
        self._worker = threading.Thread(target=self._worker_loop, name="arbor-bridge-worker", daemon=True)
        self._worker.start()
        if warm_start:
            self.runner.warm()

    def close(self) -> None:
        with self._cv:
            self._shutdown = True
            self._cv.notify_all()
        self._worker.join(timeout=2.0)

    def ready_payload(self) -> dict[str, Any]:
        return {
            "ready": True,
            "version": BRIDGE_VERSION,
            "method_name": self.method_name,
            "work_root": str(self.work_root),
            "requires_hull": True,
            "supports_auto_import": True,
        }

    def submit_job(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        archive_b64 = str(payload.get("archive_b64", "") or "").strip()
        if not archive_b64:
            raise BridgeRequestError("Missing archive_b64")
        try:
            archive_bytes = base64.b64decode(archive_b64, validate=True)
        except Exception as exc:
            raise BridgeRequestError(f"Invalid base64 archive payload: {exc}") from exc
        if len(archive_bytes) > self.max_archive_bytes:
            raise BridgeRequestError(f"Archive too large: {len(archive_bytes)} bytes > {self.max_archive_bytes} bytes")

        created_at = time.time()
        job_id = uuid.uuid4().hex[:12]
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(created_at))
        job_slug = _slugify(str(payload.get("title") or "interactive-arbor"), fallback="interactive-arbor")
        job_dir = self.jobs_root / f"{timestamp}_{job_slug}_{job_id}"
        input_dir = _ensure_dir(job_dir / "input")
        archive_path = job_dir / "request.zip"
        _write_bytes(archive_path, archive_bytes)
        _safe_extract_zip(archive_path, input_dir)

        manifest_path = input_dir / "manifest.json"
        if not manifest_path.is_file():
            raise BridgeRequestError("Request archive must contain manifest.json at the root")
        manifest = _read_json(manifest_path)
        title = str(manifest.get("title") or payload.get("title") or job_slug).strip() or job_slug
        prompt = str(manifest.get("prompt", "") or "").strip()
        if not prompt:
            raise BridgeRequestError("manifest.json is missing prompt")
        method_name = str(manifest.get("method") or self.method_name).strip()
        if method_name != self.method_name:
            raise BridgeRequestError(
                f"Bridge is configured for method '{self.method_name}', received '{method_name}'"
            )
        seeds = manifest.get("seeds")
        if isinstance(seeds, list) and seeds:
            variant_seeds = [int(seed) for seed in seeds]
        else:
            variant_seeds = derive_variant_seeds(
                int(manifest.get("base_seed", 0) or 0),
                int(manifest.get("variant_count", 1) or 1),
            )
        if not variant_seeds:
            raise BridgeRequestError("No variant seeds resolved from request manifest")

        record = JobRecord(
            job_id=job_id,
            title=title,
            prompt=prompt,
            variant_count=len(variant_seeds),
            method_name=self.method_name,
            job_dir=job_dir,
            manifest_path=manifest_path,
        )
        with self._cv:
            self._jobs[job_id] = record
            self._queue.append(job_id)
            self._persist_job(record)
            self._cv.notify_all()
            queue_position = max(0, self._queue.index(job_id))
        return {
            "job_id": job_id,
            "status": record.status,
            "queue_position": queue_position,
            "variant_count": len(variant_seeds),
        }

    def get_job(self, job_id: str) -> JobRecord:
        with self._cv:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(job_id)
            return record

    def get_job_payload(self, job_id: str) -> dict[str, Any]:
        with self._cv:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(job_id)
            queue_position = None
            if record.status == "queued" and job_id in self._queue:
                queue_position = self._queue.index(job_id)
            return record.to_payload(queue_position=queue_position)

    def _persist_job(self, record: JobRecord) -> None:
        _write_json(record.job_dir / "job_status.json", record.to_payload(queue_position=None))

    def _worker_loop(self) -> None:
        while True:
            with self._cv:
                while not self._shutdown and not self._queue:
                    self._cv.wait(timeout=0.5)
                if self._shutdown:
                    return
                job_id = self._queue.pop(0)
                record = self._jobs.get(job_id)
            if record is not None:
                self._run_job(record)

    def _resolve_constraint_items(self, input_dir: Path, items: list[dict[str, Any]]) -> tuple[Path, ...]:
        paths: list[Path] = []
        for item in items:
            rel = str(item.get("file", "") or "").strip()
            if not rel:
                continue
            path = _relative_safe_path(input_dir, rel)
            if not path.is_file():
                raise BridgeRequestError(f"Constraint file missing from archive: {rel}")
            paths.append(path)
        return tuple(paths)

    def _export_derived_constraints(
        self,
        *,
        record: JobRecord,
        input_dir: Path,
        manifest: Mapping[str, Any],
    ) -> tuple[ConstraintSet, dict[str, Any]]:
        constraints_block = dict(manifest.get("constraints", {}) or {})
        hull_items = [dict(item) for item in constraints_block.get("hulls", []) if isinstance(item, dict)]
        avoidance_items = [dict(item) for item in constraints_block.get("avoidance", []) if isinstance(item, dict)]
        touch_items = [dict(item) for item in constraints_block.get("touchable", []) if isinstance(item, dict)]

        hull_paths = self._resolve_constraint_items(input_dir, hull_items)
        avoidance_paths = self._resolve_constraint_items(input_dir, avoidance_items)
        touch_paths = self._resolve_constraint_items(input_dir, touch_items)
        if not hull_paths:
            raise BridgeRequestError("The public Arbor-MB release requires at least one hull constraint mesh")

        derived_dir = _ensure_dir(record.job_dir / "derived_constraints")

        def write_group(tag: str, items: list[dict[str, Any]], paths: tuple[Path, ...]) -> dict[str, Any]:
            if not paths:
                return _constraint_descriptor(items, paths, None)
            group_dir = _ensure_dir(derived_dir / tag)
            copied_paths: list[Path] = []
            for index, (item, path) in enumerate(zip(items, paths, strict=False)):
                safe_name = _slugify(str(item.get("name") or path.stem), fallback=f"{tag}-{index:02d}")
                destination = group_dir / f"{index:02d}_{safe_name}{path.suffix or '.ply'}"
                shutil.copy2(path, destination)
                copied_paths.append(destination)
            merged_path = derived_dir / f"{tag}_merged.ply"
            if len(copied_paths) == 1:
                shutil.copy2(copied_paths[0], merged_path)
            else:
                _merge_mesh_files(copied_paths, merged_path)
            return _constraint_descriptor(items, tuple(copied_paths), merged_path)

        hull_meta = write_group("hull", hull_items, hull_paths)
        avoidance_meta = write_group("avoidance", avoidance_items, avoidance_paths)
        touch_meta = write_group("touch", touch_items, touch_paths)

        constraint_set = ConstraintSet(
            hull=tuple(Path(item["resolved_path"]) for item in hull_meta["objects"]),
            avoidance=tuple(Path(item["resolved_path"]) for item in avoidance_meta["objects"]),
            touch=tuple(Path(item["resolved_path"]) for item in touch_meta["objects"]),
            source_mesh=None,
        )
        metadata = {
            "source": dict(manifest.get("source", {}) or {}),
            "derived_constraints": {
                "hull": hull_meta,
                "avoidance": avoidance_meta,
                "touch": touch_meta,
            },
        }
        _write_json(record.job_dir / "derived_constraints" / "constraint_summary.json", metadata)
        return constraint_set, metadata

    def _generation_overrides(self, manifest: Mapping[str, Any]) -> dict[str, Any]:
        generation = dict(manifest.get("generation", {}) or {})
        overrides: dict[str, Any] = {}
        schema = {
            "steps": int,
            "cfg_text_strength": float,
            "cfg_geo_strength": float,
            "cfg_cross_strength": float,
            "occ_threshold": float,
            "slat_steps": int,
            "slat_cfg_strength": float,
        }
        for key, caster in schema.items():
            value = generation.get(key)
            if value in (None, ""):
                continue
            overrides[key] = caster(value)
        if int(overrides.get("slat_steps", 0) or 0) <= 0:
            overrides["slat_steps"] = None
        if "slat_cfg_strength" in overrides and float(overrides["slat_cfg_strength"]) < 0:
            overrides["slat_cfg_strength"] = None
        return overrides

    def _package_job_bundle(self, record: JobRecord, manifest: Mapping[str, Any], metadata: Mapping[str, Any]) -> Path:
        bundle_manifest = {
            "job_id": record.job_id,
            "title": record.title,
            "prompt": record.prompt,
            "method_name": record.method_name,
            "created_at": record.created_at,
            "finished_at": record.finished_at,
            "variant_count": record.variant_count,
            "source": dict(manifest.get("source", {}) or {}),
            "constraint_summary": dict(metadata),
            "variants": list(record.variant_results),
        }
        bundle_manifest_path = record.job_dir / "bundle_manifest.json"
        _write_json(bundle_manifest_path, bundle_manifest)
        bundle_path = record.job_dir / "bundle.zip"
        with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in [record.manifest_path, record.job_dir / "job_status.json", bundle_manifest_path]:
                if path.is_file():
                    arcname = "manifest.json" if path == record.manifest_path else path.name
                    zf.write(path, arcname=arcname)
            derived_dir = record.job_dir / "derived_constraints"
            if derived_dir.is_dir():
                for path in sorted(derived_dir.rglob("*")):
                    if path.is_file():
                        zf.write(path, arcname=str(path.relative_to(record.job_dir)))
            variants_dir = record.job_dir / "variants"
            if variants_dir.is_dir():
                for path in sorted(variants_dir.rglob("*")):
                    if path.is_file():
                        zf.write(path, arcname=str(path.relative_to(record.job_dir)))
        return bundle_path

    def _run_job(self, record: JobRecord) -> None:
        metadata: dict[str, Any] = {}
        try:
            manifest = _read_json(record.manifest_path)
            variant_seeds = manifest.get("seeds")
            if isinstance(variant_seeds, list) and variant_seeds:
                seeds = [int(seed) for seed in variant_seeds]
            else:
                seeds = derive_variant_seeds(
                    int(manifest.get("base_seed", 0) or 0),
                    int(manifest.get("variant_count", 1) or 1),
                )
            input_dir = record.manifest_path.parent
            constraints, metadata = self._export_derived_constraints(record=record, input_dir=input_dir, manifest=manifest)
            generation_overrides = self._generation_overrides(manifest)

            record.status = "running"
            record.started_at = time.time()
            record.current_stage = "warming"
            self._persist_job(record)
            self.runner.warm()

            for variant_index, seed in enumerate(seeds):
                variant_dir = _ensure_dir(record.job_dir / "variants" / f"variant_{variant_index:02d}")
                record.current_variant_index = int(variant_index)
                record.current_stage = f"variant_{variant_index:02d}"
                self._persist_job(record)

                request_payload = {
                    "job_id": record.job_id,
                    "title": record.title,
                    "prompt": record.prompt,
                    "method_name": record.method_name,
                    "seed": int(seed),
                    "variant_index": int(variant_index),
                    "source": dict(manifest.get("source", {}) or {}),
                    "generation": generation_overrides,
                    "constraints": metadata.get("derived_constraints", {}),
                }
                _write_json(variant_dir / "request.json", request_payload)

                variant_t0 = time.perf_counter()
                result = self.runner.run(
                    prompt=record.prompt,
                    constraints=constraints,
                    output_dir=variant_dir,
                    seed=int(seed),
                    generation_overrides=generation_overrides,
                )
                generation_runtime_s = float(result.runtime_s)
                evaluation_runtime_s = 0.0
                evaluation_error = ""
                panel_rel = ""
                gif_rel = ""
                metrics_rel = ""
                flat_metrics_rel = ""

                if result.mesh_path is not None:
                    try:
                        evaluation_t0 = time.perf_counter()
                        evaluation = evaluate_prediction(
                            prediction_mesh=result.mesh_path,
                            hull=constraints.hull,
                            avoidance=constraints.avoidance,
                            touch=constraints.touch,
                            source_mesh=constraints.source_mesh,
                            sparse_structure=result.sparse_structure_path,
                            output_dir=variant_dir / "evaluation",
                            resolution=self.runtime.eval_resolution,
                            seed=int(seed),
                            render=self.runtime.eval_render,
                            title=f"{record.title} | variant {variant_index:02d}",
                            tile_resolution=self.runtime.tile_resolution,
                            render_sample_count=self.runtime.render_sample_count,
                            save_gif=self.runtime.eval_save_gif,
                        )
                        evaluation_runtime_s = float(time.perf_counter() - evaluation_t0)
                        metrics_rel = str(evaluation.metrics_path.relative_to(record.job_dir))
                        flat_metrics_rel = str(evaluation.flat_metrics_path.relative_to(record.job_dir))
                        if evaluation.panel_path is not None:
                            panel_rel = str(evaluation.panel_path.relative_to(record.job_dir))
                        if evaluation.gif_path is not None:
                            gif_rel = str(evaluation.gif_path.relative_to(record.job_dir))
                    except Exception as exc:
                        evaluation_error = str(exc)

                total_runtime_s = float(time.perf_counter() - variant_t0)
                status = "empty" if result.empty else "success"
                warnings = list(result.warnings)
                if evaluation_error:
                    warnings.append(f"Evaluation failed: {evaluation_error}")
                result_entry = {
                    "variant_index": int(variant_index),
                    "variant_label": f"variant_{variant_index:02d}",
                    "seed": int(seed),
                    "status": status,
                    "runtime_s": total_runtime_s,
                    "generation_runtime_s": generation_runtime_s,
                    "evaluation_runtime_s": evaluation_runtime_s,
                    "warnings": warnings,
                    "error_message": "",
                    "prediction_mesh": str(result.mesh_path.relative_to(record.job_dir)) if result.mesh_path is not None else "",
                    "appearance_mesh": str(result.mesh_path.relative_to(record.job_dir)) if result.mesh_path is not None else "",
                    "sparse_structure": str(result.sparse_structure_path.relative_to(record.job_dir)),
                    "generation_info": str(result.info_path.relative_to(record.job_dir)),
                    "condition_panel": panel_rel,
                    "condition_orbit_gif": gif_rel,
                    "metrics": metrics_rel,
                    "metrics_flat": flat_metrics_rel,
                }
                _write_json(variant_dir / "response.json", result_entry)
                record.variant_results.append(result_entry)
                record.runtime_samples.append(total_runtime_s)
                record.completed_variants += 1
                self._persist_job(record)

            record.status = "completed"
            record.finished_at = time.time()
            record.current_stage = "packaging"
            record.bundle_path = self._package_job_bundle(record, manifest, metadata)
            record.current_stage = "completed"
            self._persist_job(record)
        except Exception as exc:
            record.status = "error"
            record.error_message = str(exc)
            record.finished_at = time.time()
            record.current_stage = "failed"
            self._persist_job(record)


class _BridgeServer(ThreadingHTTPServer):
    def __init__(self, server_address: tuple[str, int], state: BlenderBridgeState):
        super().__init__(server_address, _BridgeHandler)
        self.state = state


class _BridgeHandler(BaseHTTPRequestHandler):
    server_version = f"ArborBlenderBridge/{BRIDGE_VERSION}"

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
        data = json.dumps(dict(payload), indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path, *, content_type: str) -> None:
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.end_headers()
        self.wfile.write(data)

    def _path_parts(self) -> list[str]:
        return [part for part in urlparse(self.path).path.split("/") if part]

    def do_GET(self) -> None:
        try:
            parts = self._path_parts()
            if parts == ["ready"]:
                self._send_json(HTTPStatus.OK, self.server.state.ready_payload())
                return
            if len(parts) == 2 and parts[0] == "jobs":
                self._send_json(HTTPStatus.OK, self.server.state.get_job_payload(parts[1]))
                return
            if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "bundle.zip":
                record = self.server.state.get_job(parts[1])
                if record.bundle_path is None or not record.bundle_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Bundle not ready"})
                    return
                self._send_file(record.bundle_path, content_type="application/zip")
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint {self.path}"})
        except KeyError:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown job id"})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def do_POST(self) -> None:
        try:
            parts = self._path_parts()
            if parts != ["jobs"]:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint {self.path}"})
                return
            body_size = int(self.headers.get("Content-Length", "0") or "0")
            if body_size <= 0:
                raise BridgeRequestError("Empty request body")
            if body_size > self.server.state.max_archive_bytes * 2:
                raise BridgeRequestError("Request body too large")
            payload = json.loads(self.rfile.read(body_size).decode("utf-8"))
            created = self.server.state.submit_job(payload)
            self._send_json(HTTPStatus.ACCEPTED, created)
        except BridgeRequestError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Serve a warm Arbor-MB bridge for Blender authoring.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--work-root", type=Path, default=repo_root / "outputs" / "blender_bridge")
    parser.add_argument("--method", default=DEFAULT_METHOD)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--model-repo", default=DEFAULT_MODEL_REPO)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--config", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg-text-strength", type=float, default=3.0)
    parser.add_argument("--cfg-geo-strength", type=float, default=1.5)
    parser.add_argument("--cfg-cross-strength", type=float, default=0.0)
    parser.add_argument("--occ-threshold", type=float, default=0.0)
    parser.add_argument("--slat-steps", type=int, default=0)
    parser.add_argument("--slat-cfg-strength", type=float, default=-1.0)
    parser.add_argument("--eval-resolution", type=int, default=64)
    parser.add_argument("--eval-no-render", action="store_true")
    parser.add_argument("--eval-save-gif", action="store_true")
    parser.add_argument("--tile-resolution", type=int, default=512)
    parser.add_argument("--render-sample-count", type=int, default=60000)
    parser.add_argument("--max-archive-mb", type=int, default=64)
    parser.add_argument("--cold-start", action="store_true", help="Do not warm the Arbor pipeline at server startup.")
    return parser.parse_args(argv)


def serve(args: argparse.Namespace) -> None:
    runtime = BridgeRuntimeConfig(
        model_dir=args.model_dir,
        model_repo=args.model_repo,
        checkpoint=args.checkpoint or None,
        config=args.config or None,
        device=args.device,
        download=True,
        steps=int(args.steps),
        cfg_text_strength=float(args.cfg_text_strength),
        cfg_geo_strength=float(args.cfg_geo_strength),
        cfg_cross_strength=float(args.cfg_cross_strength),
        occ_threshold=float(args.occ_threshold),
        slat_steps=int(args.slat_steps) if int(args.slat_steps) > 0 else None,
        slat_cfg_strength=float(args.slat_cfg_strength) if float(args.slat_cfg_strength) >= 0 else None,
        eval_resolution=int(args.eval_resolution),
        eval_render=not bool(args.eval_no_render),
        eval_save_gif=bool(args.eval_save_gif),
        tile_resolution=int(args.tile_resolution),
        render_sample_count=int(args.render_sample_count),
    )
    state = BlenderBridgeState(
        repo_root=args.repo_root,
        work_root=args.work_root,
        method_name=str(args.method),
        runtime=runtime,
        max_archive_bytes=int(args.max_archive_mb) * 1024 * 1024,
        warm_start=not bool(args.cold_start),
    )
    server = _BridgeServer((str(args.host), int(args.port)), state)
    print(
        json.dumps(
            {
                "ready": True,
                "version": BRIDGE_VERSION,
                "host": str(args.host),
                "port": int(args.port),
                "method": str(args.method),
                "repo_root": str(Path(args.repo_root).resolve()),
                "work_root": str(Path(args.work_root).resolve()),
                "warm_start": not bool(args.cold_start),
            },
            indent=2,
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        state.close()


def main(argv: list[str] | None = None) -> None:
    serve(parse_args(argv))


if __name__ == "__main__":
    main()
