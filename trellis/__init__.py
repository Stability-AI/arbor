import importlib

__submodules = [
    "constraints",
    "models",
    "modules",
    "renderers",
    "representations",
    "utils",
    "pipelines",
]

__all__ = list(__submodules)


def __getattr__(name):
    if name not in __submodules:
        raise AttributeError(f"module {__name__} has no attribute {name}")
    if name not in globals():
        try:
            globals()[name] = importlib.import_module(f".{name}", __name__)
        except Exception:
            if name == "pipelines":
                globals()[name] = None
            else:
                raise
    return globals()[name]
