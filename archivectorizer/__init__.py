"""ArchiVectorizer: architectural drawings as images, out as CAD lines.

Reads scans, screenshots and PDF pages and writes DXF with lines, arcs,
circles and polylines on one layer per pen weight, plus hatching, fills,
grey tones, repeated symbols, entourage and the text as TEXT entities.

    from archivectorizer import vectorize_image
    print(vectorize_image("section.jpg", dpi=300, scale=50).dxf)

Importing this package does not load torch; that happens on the first call.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "MODELS",
    "VectorizeResult",
    "cache_dir",
    "resolve_checkpoint",
    "vectorize",
    "vectorize_image",
]

_LAZY = {
    "VectorizeResult": "archivectorizer.api",
    "vectorize": "archivectorizer.api",
    "vectorize_image": "archivectorizer.api",
    "MODELS": "archivectorizer.weights",
    "cache_dir": "archivectorizer.weights",
    "resolve_checkpoint": "archivectorizer.weights",
}


def __getattr__(name: str):
    """Load torch and the heavy modules only when they are actually used."""
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(module), name)


def __dir__():
    return sorted(__all__)
