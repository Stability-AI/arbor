from __future__ import annotations

import ast
import zipfile
from pathlib import Path


def _read_bl_info(addon_init: Path) -> dict:
    module = ast.parse(addon_init.read_text(encoding="utf-8"), filename=str(addon_init))
    for node in module.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "bl_info":
                    return ast.literal_eval(node.value)
    raise RuntimeError(f"Could not locate bl_info in {addon_init}")


def build_addon_zip(repo_root: Path) -> Path:
    addon_dir = repo_root / "tools" / "blender_addons" / "arbor_blender_bridge"
    addon_init = addon_dir / "__init__.py"
    output_dir = repo_root / "tools" / "blender_addons"
    addon_zip = output_dir / "arbor_blender_bridge.zip"

    if addon_zip.exists():
        addon_zip.unlink()

    with zipfile.ZipFile(addon_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(addon_dir.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            zf.write(path, arcname=str(Path("arbor_blender_bridge") / path.relative_to(addon_dir)))
    return addon_zip


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    addon_zip = build_addon_zip(repo_root)
    print(f"addon_zip={addon_zip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
