import glob
import os
import sys


def ensure_repo_o_voxel_on_path() -> str:
    disable = os.environ.get("ARBOR_USE_VENDORED_OVOXEL", "").strip().lower()
    if disable in {"0", "false", "no"}:
        return ""

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    vendored_root = os.path.join(repo_root, "third_party", "o_voxel")

    build_candidates = sorted(glob.glob(os.path.join(vendored_root, "build", "lib.*")))
    for candidate in build_candidates:
        candidate_pkg = os.path.join(candidate, "o_voxel", "__init__.py")
        candidate_ext = glob.glob(os.path.join(candidate, "o_voxel", "_C*.so"))
        if os.path.exists(candidate_pkg) and candidate_ext:
            if candidate not in sys.path:
                sys.path.insert(0, candidate)
            return candidate

    vendored_pkg = os.path.join(vendored_root, "o_voxel", "__init__.py")
    vendored_ext = glob.glob(os.path.join(vendored_root, "o_voxel", "_C*.so"))
    if os.path.exists(vendored_pkg) and vendored_ext:
        if vendored_root not in sys.path:
            sys.path.insert(0, vendored_root)
        return vendored_root

    return ""
