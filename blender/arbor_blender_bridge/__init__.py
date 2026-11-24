bl_info = {
    "name": "Arbor Blender Bridge",
    "author": "Stability AI",
    "version": (1, 0, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > Arbor",
    "description": "Send hull, avoidance and touch meshes plus a prompt to a running Arbor bridge server and import the results.",
    "warning": "Needs the Arbor bridge server (arbor-bridge-server) running on a machine with a GPU.",
    "category": "3D View",
}

import base64
import json
import math
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import bpy
import gpu
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix


CACHE_ROOT = Path(tempfile.gettempdir()) / "arbor_blender_bridge"
POLL_INTERVAL_S = 3.0
ROLE_ITEMS = [
    ("NONE", "None", "Do not include this object in the Arbor request"),
    ("HULL", "Hull", "Surface the generated object should cover"),
    ("AVOIDANCE", "Avoidance", "Volume the generated object must stay out of"),
    ("TOUCHABLE", "Touch", "Patch the generated object should reach"),
]
_TIMER_ACTIVE = False
_DRAW_HANDLER = None
_WORKSPACE_HALF_EXTENT = 0.5
_WORKSPACE_GRID_DIVISIONS = 8
_WORKSPACE_FILL_COLOR = (0.18, 0.56, 0.95, 0.05)
_WORKSPACE_EDGE_COLOR = (0.24, 0.76, 1.0, 0.78)
_WORKSPACE_GRID_COLOR = (0.24, 0.76, 1.0, 0.18)


class BridgeError(RuntimeError):
    pass


def _cache_dir_for_job(job_id: str) -> Path:
    root = CACHE_ROOT / job_id
    root.mkdir(parents=True, exist_ok=True)
    return root


def _http_json(url: str, payload: dict | None = None, timeout: float = 30.0) -> dict:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST")
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _download_file(url: str, destination: Path, timeout: float = 120.0) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=timeout) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    return destination


def _matrix_is_identity(matrix: Matrix, tolerance: float = 1e-6) -> bool:
    identity = Matrix.Identity(4)
    for row_index in range(4):
        for col_index in range(4):
            if abs(matrix[row_index][col_index] - identity[row_index][col_index]) > tolerance:
                return False
    return True


def _effective_object_transform(obj: bpy.types.Object, obj_eval: bpy.types.Object | None = None) -> Matrix:
    world_matrix = (obj_eval.matrix_world if obj_eval is not None else obj.matrix_world).copy()
    basis_matrix = obj.matrix_basis.copy()
    if (
        obj.parent is None
        and not obj.constraints
        and _matrix_is_identity(world_matrix)
        and not _matrix_is_identity(basis_matrix)
    ):
        return basis_matrix
    return world_matrix


def _export_object_ascii_ply(obj: bpy.types.Object, path: Path, depsgraph) -> bool:
    if obj.type != "MESH":
        return False
    obj_eval = obj.evaluated_get(depsgraph)
    try:
        mesh = bpy.data.meshes.new_from_object(obj_eval, depsgraph=depsgraph, preserve_all_data_layers=False)
    except TypeError:
        mesh = bpy.data.meshes.new_from_object(obj_eval)
    if mesh is None:
        return False
    try:
        mesh.transform(_effective_object_transform(obj, obj_eval))
        mesh.calc_loop_triangles()
        if len(mesh.vertices) == 0 or len(mesh.loop_triangles) == 0:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            handle.write("ply\n")
            handle.write("format ascii 1.0\n")
            handle.write(f"element vertex {len(mesh.vertices)}\n")
            handle.write("property float x\n")
            handle.write("property float y\n")
            handle.write("property float z\n")
            handle.write(f"element face {len(mesh.loop_triangles)}\n")
            handle.write("property list uchar int vertex_indices\n")
            handle.write("end_header\n")
            for vertex in mesh.vertices:
                handle.write(f"{vertex.co.x:.9f} {vertex.co.y:.9f} {vertex.co.z:.9f}\n")
            for tri in mesh.loop_triangles:
                verts = tri.vertices[:]
                handle.write(f"3 {verts[0]} {verts[1]} {verts[2]}\n")
        return True
    finally:
        bpy.data.meshes.remove(mesh)


def _collect_role_objects(scene: bpy.types.Scene) -> dict[str, list[bpy.types.Object]]:
    groups = {"HULL": [], "AVOIDANCE": [], "TOUCHABLE": []}
    for obj in scene.objects:
        role = getattr(obj, "arbor_bridge_role", "NONE")
        if role in groups:
            groups[role].append(obj)
    for key in groups:
        groups[key] = sorted(groups[key], key=lambda item: item.name.lower())
    return groups


def _count_summary(scene: bpy.types.Scene) -> tuple[int, int, int]:
    groups = _collect_role_objects(scene)
    return len(groups["HULL"]), len(groups["AVOIDANCE"]), len(groups["TOUCHABLE"])


def _build_request_archive(scene: bpy.types.Scene) -> bytes:
    groups = _collect_role_objects(scene)
    if sum(len(groups[key]) for key in ("HULL", "AVOIDANCE", "TOUCHABLE")) <= 0:
        raise BridgeError("Assign at least one Hull, Avoidance, or Touchable object before submitting.")
    if len(groups["HULL"]) <= 0:
        raise BridgeError("Arbor needs at least one Hull object.")

    with tempfile.TemporaryDirectory(prefix="arbor_bridge_request_") as tmp_dir_str:
        root = Path(tmp_dir_str)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        manifest = {
            "schema_version": "1.0",
            "title": str(scene.arbor_bridge_title or scene.name or "interactive_arbor").strip(),
            "prompt": str(scene.arbor_bridge_prompt or "").strip(),
            "base_seed": int(scene.arbor_bridge_base_seed),
            "variant_count": int(scene.arbor_bridge_variant_count),
            "source": {
                "blend_path": bpy.data.filepath,
                "scene_name": scene.name,
                "frame_index": int(scene.frame_current),
            },
            "constraints": {
                "hulls": [],
                "avoidance": [],
                "touchable": [],
            },
        }
        if not manifest["prompt"]:
            raise BridgeError("Prompt is empty.")

        export_specs = [
            ("HULL", "hulls", "hulls"),
            ("AVOIDANCE", "avoidance", "avoidance"),
            ("TOUCHABLE", "touchable", "touchable"),
        ]
        for role_key, manifest_key, folder_name in export_specs:
            for index, obj in enumerate(groups[role_key]):
                safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in obj.name).strip("_") or f"object_{index:02d}"
                rel_path = Path("constraints") / folder_name / f"{index:02d}_{safe_name}.ply"
                abs_path = root / rel_path
                wrote = _export_object_ascii_ply(obj, abs_path, depsgraph)
                if not wrote:
                    continue
                item = {"name": obj.name, "file": str(rel_path).replace("\\", "/")}
                label = str(getattr(obj, "arbor_bridge_label", "") or "").strip()
                if role_key == "HULL" and label:
                    item["label"] = label
                manifest["constraints"][manifest_key].append(item)

        exported_constraints = sum(len(manifest["constraints"][key]) for key in ("hulls", "avoidance", "touchable"))
        if exported_constraints <= 0:
            raise BridgeError("No valid constraint meshes were exported.")
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        archive_path = root / "request.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(root.rglob("*")):
                if path.is_file() and path != archive_path:
                    zf.write(path, arcname=str(path.relative_to(root)))
        return archive_path.read_bytes()


def _format_status(data: dict) -> str:
    status = str(data.get("status", "unknown"))
    completed = int(data.get("completed_variants", 0) or 0)
    total = int(data.get("variant_count", 0) or 0)
    elapsed = float(data.get("elapsed_seconds", 0.0) or 0.0)
    eta = data.get("eta_seconds")
    if status == "queued":
        queue_pos = data.get("queue_position")
        suffix = f" | queue {queue_pos + 1}" if isinstance(queue_pos, int) else ""
        return f"Queued {completed}/{total}{suffix}"
    if status == "running":
        eta_text = f" | ETA {eta:.0f}s" if isinstance(eta, (int, float)) and eta is not None else ""
        return f"Running {completed}/{total} | elapsed {elapsed:.0f}s{eta_text}"
    if status == "completed":
        return f"Completed {completed}/{total} | bundle ready"
    error_message = str(data.get("error_message", "") or "")
    if error_message:
        return f"Error | {error_message}"
    return status.title()


def _extract_bundle(bundle_path: Path, extract_dir: Path) -> Path:
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_path, "r") as zf:
        zf.extractall(extract_dir)
    return extract_dir


def _rotate_imported_objects_for_blender(new_objects: list[bpy.types.Object], suffix: str) -> None:
    if suffix.lower() != ".glb":
        return
    for obj in new_objects:
        if obj.parent is None:
            obj.rotation_mode = "XYZ"
            obj.rotation_euler.x -= math.pi / 2.0


def _build_workspace_grid_points() -> list[tuple[float, float, float]]:
    h = _WORKSPACE_HALF_EXTENT
    z = -h
    step = (2.0 * h) / float(_WORKSPACE_GRID_DIVISIONS)
    points: list[tuple[float, float, float]] = []
    for index in range(1, _WORKSPACE_GRID_DIVISIONS):
        coord = -h + (index * step)
        points.extend([(-h, coord, z), (h, coord, z)])
        points.extend([(coord, -h, z), (coord, h, z)])
    return points


_WORKSPACE_VERTICES = [
    (-_WORKSPACE_HALF_EXTENT, -_WORKSPACE_HALF_EXTENT, -_WORKSPACE_HALF_EXTENT),
    (_WORKSPACE_HALF_EXTENT, -_WORKSPACE_HALF_EXTENT, -_WORKSPACE_HALF_EXTENT),
    (_WORKSPACE_HALF_EXTENT, _WORKSPACE_HALF_EXTENT, -_WORKSPACE_HALF_EXTENT),
    (-_WORKSPACE_HALF_EXTENT, _WORKSPACE_HALF_EXTENT, -_WORKSPACE_HALF_EXTENT),
    (-_WORKSPACE_HALF_EXTENT, -_WORKSPACE_HALF_EXTENT, _WORKSPACE_HALF_EXTENT),
    (_WORKSPACE_HALF_EXTENT, -_WORKSPACE_HALF_EXTENT, _WORKSPACE_HALF_EXTENT),
    (_WORKSPACE_HALF_EXTENT, _WORKSPACE_HALF_EXTENT, _WORKSPACE_HALF_EXTENT),
    (-_WORKSPACE_HALF_EXTENT, _WORKSPACE_HALF_EXTENT, _WORKSPACE_HALF_EXTENT),
]
_WORKSPACE_FACE_INDICES = [
    (0, 1, 2), (0, 2, 3),
    (4, 5, 6), (4, 6, 7),
    (0, 1, 5), (0, 5, 4),
    (1, 2, 6), (1, 6, 5),
    (2, 3, 7), (2, 7, 6),
    (3, 0, 4), (3, 4, 7),
]
_WORKSPACE_EDGE_INDICES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]
_WORKSPACE_EDGE_POINTS = [point for a, b in _WORKSPACE_EDGE_INDICES for point in (_WORKSPACE_VERTICES[a], _WORKSPACE_VERTICES[b])]
_WORKSPACE_GRID_POINTS = _build_workspace_grid_points()


def _tag_redraw_all_view3d() -> None:
    window_manager = getattr(bpy.context, "window_manager", None)
    if window_manager is None:
        return
    for window in window_manager.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _overlay_prop_update(_self=None, _context=None) -> None:
    _tag_redraw_all_view3d()


def _draw_workspace_overlay() -> None:
    scene = getattr(bpy.context, "scene", None)
    if scene is None or not bool(getattr(scene, "arbor_bridge_show_workspace_bounds", False)):
        return
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    if hasattr(gpu.state, "depth_test_set"):
        gpu.state.depth_test_set("LESS_EQUAL")
    if hasattr(gpu.state, "depth_mask_set"):
        gpu.state.depth_mask_set(False)
    try:
        face_batch = batch_for_shader(shader, "TRIS", {"pos": _WORKSPACE_VERTICES}, indices=_WORKSPACE_FACE_INDICES)
        edge_batch = batch_for_shader(shader, "LINES", {"pos": _WORKSPACE_EDGE_POINTS})
        grid_batch = batch_for_shader(shader, "LINES", {"pos": _WORKSPACE_GRID_POINTS})
        shader.bind()
        shader.uniform_float("color", _WORKSPACE_FILL_COLOR)
        face_batch.draw(shader)
        if hasattr(gpu.state, "line_width_set"):
            gpu.state.line_width_set(1.0)
        shader.uniform_float("color", _WORKSPACE_GRID_COLOR)
        grid_batch.draw(shader)
        if hasattr(gpu.state, "line_width_set"):
            gpu.state.line_width_set(1.4)
        shader.uniform_float("color", _WORKSPACE_EDGE_COLOR)
        edge_batch.draw(shader)
    finally:
        if hasattr(gpu.state, "line_width_set"):
            gpu.state.line_width_set(1.0)
        if hasattr(gpu.state, "depth_mask_set"):
            gpu.state.depth_mask_set(True)
        if hasattr(gpu.state, "depth_test_set"):
            gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")


def _ensure_draw_handler() -> None:
    global _DRAW_HANDLER
    if _DRAW_HANDLER is None and not bpy.app.background:
        _DRAW_HANDLER = bpy.types.SpaceView3D.draw_handler_add(_draw_workspace_overlay, (), "WINDOW", "POST_VIEW")


def _remove_draw_handler() -> None:
    global _DRAW_HANDLER
    if _DRAW_HANDLER is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLER, "WINDOW")
        _DRAW_HANDLER = None


def _scene_needs_poll(scene: bpy.types.Scene) -> bool:
    base_url = str(scene.arbor_bridge_server_url or "").strip()
    job_id = str(scene.arbor_bridge_job_id or "").strip()
    if not base_url or not job_id:
        return False
    status = str(scene.arbor_bridge_status or "")
    if status.startswith("Error") or status.startswith("Submit failed") or status.startswith("Polling failed"):
        return False
    if status.startswith("Completed | auto-import failed"):
        return False
    if str(scene.arbor_bridge_imported_job_id or "").strip() != job_id:
        return True
    return status.startswith("Queued") or status.startswith("Running")


def _check_server_ready(scene: bpy.types.Scene) -> dict:
    base_url = str(scene.arbor_bridge_server_url or "").rstrip("/")
    if not base_url:
        raise BridgeError("Server URL is empty.")
    return _http_json(f"{base_url}/ready", timeout=10.0)


def _poll_scene_job(scene: bpy.types.Scene) -> None:
    base_url = str(scene.arbor_bridge_server_url).rstrip("/")
    job_id = str(scene.arbor_bridge_job_id or "").strip()
    if not base_url or not job_id:
        return
    data = _http_json(f"{base_url}/jobs/{job_id}", timeout=10.0)
    scene.arbor_bridge_status = _format_status(data)
    if data.get("status") == "completed" and data.get("bundle_ready"):
        cache_dir = _cache_dir_for_job(job_id)
        bundle_path = cache_dir / "bundle.zip"
        extract_dir = cache_dir / "bundle"
        if not bundle_path.is_file():
            _download_file(f"{base_url}{data['bundle_url']}", bundle_path, timeout=300.0)
        if not extract_dir.is_dir():
            _extract_bundle(bundle_path, extract_dir)
        scene.arbor_bridge_bundle_path = str(bundle_path)
        scene.arbor_bridge_extract_dir = str(extract_dir)
        if str(scene.arbor_bridge_imported_job_id or "").strip() != job_id:
            try:
                imported_count = _import_results_from_extract_dir(scene, extract_dir)
                scene.arbor_bridge_imported_job_id = job_id
                scene.arbor_bridge_status = (
                    f"Completed {int(data.get('completed_variants', 0) or 0)}/{int(data.get('variant_count', 0) or 0)}"
                    f" | auto-imported {imported_count}"
                )
            except Exception as exc:  # noqa: BLE001
                scene.arbor_bridge_status = f"Completed | auto-import failed: {exc}"
    elif data.get("status") == "error":
        scene.arbor_bridge_status = _format_status(data)


def _poll_job_timer():
    global _TIMER_ACTIVE
    active_scenes = [scene for scene in bpy.data.scenes if _scene_needs_poll(scene)]
    if not active_scenes:
        _TIMER_ACTIVE = False
        return None
    for scene in active_scenes:
        try:
            _poll_scene_job(scene)
        except Exception as exc:  # noqa: BLE001
            scene.arbor_bridge_status = f"Polling failed: {exc}"
    if any(_scene_needs_poll(scene) for scene in bpy.data.scenes):
        return POLL_INTERVAL_S
    _TIMER_ACTIVE = False
    return None


def _ensure_timer() -> None:
    global _TIMER_ACTIVE
    if _TIMER_ACTIVE:
        return
    bpy.app.timers.register(_poll_job_timer, first_interval=POLL_INTERVAL_S)
    _TIMER_ACTIVE = True


def _import_variant_mesh(filepath: Path) -> list[bpy.types.Object]:
    before = {obj.as_pointer() for obj in bpy.data.objects}
    suffix = filepath.suffix.lower()
    if suffix == ".glb":
        bpy.ops.import_scene.gltf(filepath=str(filepath))
    elif suffix == ".ply":
        if hasattr(bpy.ops.wm, "ply_import"):
            bpy.ops.wm.ply_import(filepath=str(filepath))
        else:
            bpy.ops.import_mesh.ply(filepath=str(filepath))
    else:
        raise BridgeError(f"Unsupported mesh format for import: {filepath.suffix}")
    return [obj for obj in bpy.data.objects if obj.as_pointer() not in before]


def _import_results_from_extract_dir(scene: bpy.types.Scene, extract_dir: Path) -> int:
    manifest_path = extract_dir / "bundle_manifest.json"
    if not manifest_path.is_file():
        raise BridgeError("bundle_manifest.json is missing from the downloaded bundle.")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    job_id = str(payload.get("job_id", "results"))
    collection_name = f"Arbor Results {job_id}"
    collection = bpy.data.collections.get(collection_name)
    if collection is None:
        collection = bpy.data.collections.new(collection_name)
        scene.collection.children.link(collection)
    offset_step = float(scene.arbor_bridge_import_offset)
    imported_count = 0
    for variant in payload.get("variants", []):
        relative_path = str(variant.get("appearance_mesh") or variant.get("prediction_mesh") or "").strip()
        if not relative_path:
            continue
        mesh_path = extract_dir / relative_path
        if not mesh_path.is_file():
            continue
        new_objects = _import_variant_mesh(mesh_path)
        _rotate_imported_objects_for_blender(new_objects, mesh_path.suffix)
        x_offset = imported_count * offset_step
        variant_label = str(variant.get("variant_label") or f"variant_{imported_count:02d}")
        for obj in new_objects:
            obj.location.x += x_offset
            if collection not in obj.users_collection:
                collection.objects.link(obj)
            obj.name = f"Arbor_{variant_label}_{obj.name}"
        imported_count += 1
    return imported_count


class ARBORBRIDGE_OT_SetRole(bpy.types.Operator):
    bl_idname = "arbor_bridge.set_role"
    bl_label = "Assign Arbor Role"
    bl_description = "Assign the selected mesh objects to a Hull, Avoidance, Touchable, or None role"
    bl_options = {"REGISTER", "UNDO"}

    role: EnumProperty(name="Role", items=ROLE_ITEMS)

    def execute(self, context):
        selected = [obj for obj in context.selected_objects if obj.type == "MESH"]
        if not selected:
            self.report({"WARNING"}, "Select one or more mesh objects.")
            return {"CANCELLED"}
        for obj in selected:
            obj.arbor_bridge_role = self.role
        return {"FINISHED"}


class ARBORBRIDGE_OT_ClearRoles(bpy.types.Operator):
    bl_idname = "arbor_bridge.clear_roles"
    bl_label = "Clear All Roles"
    bl_description = "Remove every Arbor role assignment from the current scene"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        targets = [obj for obj in context.scene.objects if obj.type == "MESH" and getattr(obj, "arbor_bridge_role", "NONE") != "NONE"]
        if not targets:
            self.report({"WARNING"}, "No assigned mesh objects found in the scene.")
            return {"CANCELLED"}
        for obj in targets:
            obj.arbor_bridge_role = "NONE"
        self.report({"INFO"}, f"Cleared Arbor roles on {len(targets)} object(s).")
        return {"FINISHED"}


class ARBORBRIDGE_OT_CheckServer(bpy.types.Operator):
    bl_idname = "arbor_bridge.check_server"
    bl_label = "Check Server"
    bl_description = "Verify that the Arbor bridge server is reachable and reports ready"

    def execute(self, context):
        scene = context.scene
        try:
            payload = _check_server_ready(scene)
            method_name = str(payload.get("method_name") or payload.get("method") or "unknown")
            version = str(payload.get("version") or "")
            scene.arbor_bridge_status = f"Connected | {method_name}" + (f" | v{version}" if version else "")
            return {"FINISHED"}
        except Exception as exc:  # noqa: BLE001
            scene.arbor_bridge_status = f"Server check failed: {exc}"
            self.report({"ERROR"}, scene.arbor_bridge_status)
            return {"CANCELLED"}


class ARBORBRIDGE_OT_Submit(bpy.types.Operator):
    bl_idname = "arbor_bridge.submit"
    bl_label = "Submit To Arbor"
    bl_description = "Export the assigned constraint meshes and submit them to the running Arbor bridge server"

    def execute(self, context):
        scene = context.scene
        try:
            archive_bytes = _build_request_archive(scene)
            base_url = str(scene.arbor_bridge_server_url).rstrip("/")
            if not base_url:
                raise BridgeError("Server URL is empty.")
            payload = {
                "title": str(scene.arbor_bridge_title or scene.name or "interactive_arbor"),
                "archive_b64": base64.b64encode(archive_bytes).decode("ascii"),
            }
            response = _http_json(f"{base_url}/jobs", payload=payload, timeout=120.0)
            scene.arbor_bridge_job_id = str(response["job_id"])
            scene.arbor_bridge_imported_job_id = ""
            scene.arbor_bridge_status = f"Queued 0/{int(response.get('variant_count', 0) or 0)}"
            scene.arbor_bridge_bundle_path = ""
            scene.arbor_bridge_extract_dir = ""
            _ensure_timer()
            self.report({"INFO"}, f"Submitted Arbor job {scene.arbor_bridge_job_id}")
            return {"FINISHED"}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            scene.arbor_bridge_status = f"Submit failed: {detail or exc.reason}"
        except Exception as exc:  # noqa: BLE001
            scene.arbor_bridge_status = f"Submit failed: {exc}"
        return {"CANCELLED"}


class ARBORBRIDGE_OT_RefreshStatus(bpy.types.Operator):
    bl_idname = "arbor_bridge.refresh_status"
    bl_label = "Refresh Status"
    bl_description = "Refresh the active job status now and retry bundle download or auto-import if needed"

    def execute(self, context):
        scene = context.scene
        try:
            _poll_scene_job(scene)
            if _scene_needs_poll(scene):
                _ensure_timer()
            self.report({"INFO"}, scene.arbor_bridge_status)
            return {"FINISHED"}
        except Exception as exc:  # noqa: BLE001
            scene.arbor_bridge_status = f"Polling failed: {exc}"
            self.report({"ERROR"}, scene.arbor_bridge_status)
            return {"CANCELLED"}


class ARBORBRIDGE_PT_Panel(bpy.types.Panel):
    bl_label = "Arbor Bridge"
    bl_idname = "ARBORBRIDGE_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Arbor"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        hull_n, avoidance_n, touchable_n = _count_summary(scene)

        connection_box = layout.box()
        connection_box.label(text="Bridge Connection")
        connection_box.prop(scene, "arbor_bridge_server_url")
        connection_box.operator("arbor_bridge.check_server", icon="FILE_REFRESH")

        generation_box = layout.box()
        generation_box.label(text="Generation Request")
        generation_box.prop(scene, "arbor_bridge_prompt")
        generation_box.prop(scene, "arbor_bridge_title")
        seed_row = generation_box.row(align=True)
        seed_row.prop(scene, "arbor_bridge_base_seed")
        seed_row.prop(scene, "arbor_bridge_variant_count")

        assignment_box = layout.box()
        assignment_box.label(text="Assign Selected Mesh Objects")
        role_row = assignment_box.row(align=True)
        for role, label, _description in ROLE_ITEMS:
            op = role_row.operator("arbor_bridge.set_role", text=label)
            op.role = role
        assignment_box.operator("arbor_bridge.clear_roles", text="Clear All Scene Assignments")
        assignment_box.label(text=f"Assigned: {hull_n} hull | {avoidance_n} avoidance | {touchable_n} touchable")
        assignment_box.label(text="Arbor needs at least one Hull object.")
        active = context.active_object
        if active is not None and getattr(active, "arbor_bridge_role", "NONE") == "HULL":
            assignment_box.prop(active, "arbor_bridge_label", text=f"Part label ({active.name})")
            assignment_box.label(text="Optional, e.g. 'seat'. Up to 3 labelled hull parts are used.")

        overlay_box = layout.box()
        overlay_box.label(text="Authoring Frame")
        overlay_box.prop(scene, "arbor_bridge_show_workspace_bounds", text="Show Bounds Overlay")
        overlay_box.label(text="Canonical frame: [-0.5, 0.5]^3")

        import_box = layout.box()
        import_box.label(text="Imported Result Placement")
        import_box.prop(scene, "arbor_bridge_import_offset")
        import_box.label(text="Completed variants are auto-imported into a dedicated collection.")

        submit_row = layout.row()
        submit_row.scale_y = 1.2
        submit_row.operator("arbor_bridge.submit", icon="PLAY")
        layout.operator("arbor_bridge.refresh_status", icon="FILE_REFRESH")

        status_box = layout.box()
        status_box.label(text="Status")
        status_box.label(text=str(scene.arbor_bridge_status or "Use Check Server to verify the bridge."))
        if scene.arbor_bridge_job_id:
            status_box.label(text=f"Job: {scene.arbor_bridge_job_id}")


CLASSES = [
    ARBORBRIDGE_OT_SetRole,
    ARBORBRIDGE_OT_ClearRoles,
    ARBORBRIDGE_OT_CheckServer,
    ARBORBRIDGE_OT_Submit,
    ARBORBRIDGE_OT_RefreshStatus,
    ARBORBRIDGE_PT_Panel,
]


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)

    bpy.types.Object.arbor_bridge_role = EnumProperty(
        name="Arbor Role",
        items=ROLE_ITEMS,
        default="NONE",
        description="How this mesh should be interpreted by the Arbor bridge exporter",
    )
    bpy.types.Scene.arbor_bridge_server_url = StringProperty(
        name="Server URL",
        default="http://127.0.0.1:8765",
        description="Base URL of the running Arbor bridge server",
    )
    bpy.types.Object.arbor_bridge_label = StringProperty(
        name="Part Label",
        default="",
        description="Optional text label for this hull part, e.g. 'seat' or 'handle'",
    )
    bpy.types.Scene.arbor_bridge_prompt = StringProperty(
        name="Prompt",
        default="",
        description="Text prompt used for generation",
    )
    bpy.types.Scene.arbor_bridge_title = StringProperty(
        name="Title",
        default="",
        description="Optional human-readable job label stored in the output bundle",
    )
    bpy.types.Scene.arbor_bridge_base_seed = IntProperty(
        name="Base Seed",
        default=0,
        min=0,
        description="Base random seed used to derive per-variant generation seeds",
    )
    bpy.types.Scene.arbor_bridge_variant_count = IntProperty(
        name="Variants",
        default=1,
        min=1,
        max=16,
        description="How many seed variants to request from the bridge server",
    )
    bpy.types.Scene.arbor_bridge_status = StringProperty(
        name="Status",
        default="Use Check Server to verify the bridge.",
        description="Live bridge status text",
    )
    bpy.types.Scene.arbor_bridge_job_id = StringProperty(name="Job ID", default="")
    bpy.types.Scene.arbor_bridge_bundle_path = StringProperty(name="Bundle Path", default="")
    bpy.types.Scene.arbor_bridge_extract_dir = StringProperty(name="Extract Dir", default="")
    bpy.types.Scene.arbor_bridge_imported_job_id = StringProperty(name="Imported Job ID", default="")
    bpy.types.Scene.arbor_bridge_import_offset = FloatProperty(
        name="Variant Spacing",
        default=0.8,
        min=0.0,
        description="Offset applied along +X between imported variants",
    )
    bpy.types.Scene.arbor_bridge_show_workspace_bounds = BoolProperty(
        name="Show Arbor Bounds Overlay",
        default=False,
        update=_overlay_prop_update,
        description="Show the [-0.5, 0.5]^3 frame Arbor expects constraint meshes in",
    )
    _ensure_draw_handler()


def unregister():
    global _TIMER_ACTIVE
    _TIMER_ACTIVE = False
    _remove_draw_handler()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

    del bpy.types.Object.arbor_bridge_role
    del bpy.types.Scene.arbor_bridge_server_url
    del bpy.types.Object.arbor_bridge_label
    del bpy.types.Scene.arbor_bridge_prompt
    del bpy.types.Scene.arbor_bridge_title
    del bpy.types.Scene.arbor_bridge_base_seed
    del bpy.types.Scene.arbor_bridge_variant_count
    del bpy.types.Scene.arbor_bridge_status
    del bpy.types.Scene.arbor_bridge_job_id
    del bpy.types.Scene.arbor_bridge_bundle_path
    del bpy.types.Scene.arbor_bridge_extract_dir
    del bpy.types.Scene.arbor_bridge_imported_job_id
    del bpy.types.Scene.arbor_bridge_import_offset
    del bpy.types.Scene.arbor_bridge_show_workspace_bounds


if __name__ == "__main__":
    register()
