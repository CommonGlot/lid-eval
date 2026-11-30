"""Model registry: one file per model family; importing this package registers them all; `get(name)` returns one.

`fasttext:PATH` loads any local fastText model (e.g. one trained with lid-train)."""
from . import cld2, cld3, fasttext, franc, langid, lingua  # noqa: F401  (each file registers its models)
from .base import REGISTRY, Model, commonlid_normalize  # noqa: F401


def get(name: str) -> Model:
    if name.startswith("fasttext:"):
        return fasttext.from_path(name.split(":", 1)[1])
    if name not in REGISTRY:
        raise SystemExit(f"unknown model {name!r}; known: {', '.join(sorted(REGISTRY))} (or fasttext:PATH)")
    return REGISTRY[name]
