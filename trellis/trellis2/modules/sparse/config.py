from typing import Literal

CONV = "spconv"
DEBUG = False


def __from_env() -> None:
    import os

    global CONV
    global DEBUG

    env_sparse_conv_backend = os.environ.get("SPARSE_CONV_BACKEND")
    env_sparse_debug = os.environ.get("SPARSE_DEBUG")

    if env_sparse_conv_backend is not None and env_sparse_conv_backend in [
        "none",
        "spconv",
        "torchsparse",
        "flex_gemm",
    ]:
        CONV = env_sparse_conv_backend
    if env_sparse_debug is not None:
        DEBUG = env_sparse_debug == "1"

    print(f"[SPARSE] Conv backend: {CONV}")


__from_env()


def set_conv_backend(backend: Literal["none", "spconv", "torchsparse", "flex_gemm"]):
    global CONV
    CONV = backend


def set_debug(debug: bool):
    global DEBUG
    DEBUG = debug
