"""The function other programs call.

    from archivectorizer import vectorize_image

    result = vectorize_image("plan.jpg", out_dir="out", dpi=300, scale=100)
    print(result.dxf)

Everything the command line can do is a keyword here, with the same defaults,
because both read the same argument parser.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Union

from archivectorizer import pipeline

PathLike = Union[str, os.PathLike]


@dataclass
class VectorizeResult:
    """What one drawing produced. Files that were not written are ``None``."""

    source: Path
    dxf: Optional[Path]
    svg: Optional[Path] = None
    compare: Optional[Path] = None
    preview: Optional[Path] = None

    @property
    def ok(self) -> bool:
        return self.dxf is not None


def _namespace(inputs: Sequence[str], out_dir: PathLike, overrides: dict):
    """CLI defaults, with the caller's keywords written over them."""
    a = pipeline.build_parser().parse_args([*inputs])
    a.out = str(out_dir)

    unknown = []
    for key, value in overrides.items():
        if value is None:
            continue
        if hasattr(a, key):
            setattr(a, key, value)
        # the parser spells some switches off (no_hatch) and others on
        # (entourage, turned off by --no-entourage); accept either spelling
        elif key.startswith("no_") and hasattr(a, key[3:]):
            setattr(a, key[3:], not value)
        elif hasattr(a, f"no_{key}"):
            setattr(a, f"no_{key}", not value)
        else:
            unknown.append(key)
    if unknown:
        raise TypeError(
            f"unknown option(s): {', '.join(sorted(unknown))}. "
            f"Known: {', '.join(sorted(vars(a)))}"
        )
    return a


def _collect(out_dir: Path, stem: str, source: Path) -> VectorizeResult:
    def maybe(suffix: str) -> Optional[Path]:
        p = out_dir / f"{stem}{suffix}"
        return p if p.is_file() else None

    return VectorizeResult(
        source=source,
        dxf=maybe(".dxf"),
        svg=maybe(".svg"),
        compare=maybe("_compare.png"),
        preview=maybe("_preview.png"),
    )


def vectorize(
    inputs: Union[PathLike, Sequence[PathLike]],
    out_dir: PathLike = "output_vec",
    **overrides,
) -> List[VectorizeResult]:
    """Vectorize images, PDFs or folders; one result per drawing written.

    Keywords are the long command-line options with dashes as underscores, for
    example ``ckpt="clean"``, ``dpi=300``, ``scale=100``, ``device="cpu"``,
    ``no_entourage=True``, ``center_thresh=0.3``.
    """
    if isinstance(inputs, (str, os.PathLike)):
        inputs = [inputs]
    paths = [str(p) for p in inputs]
    a = _namespace(paths, out_dir, overrides)

    pipeline.run(a)

    out = Path(a.out)
    results: List[VectorizeResult] = []
    for path in pipeline.collect_inputs(paths):
        src = Path(path)
        stem = src.stem
        single = _collect(out, stem, src)
        if single.ok:
            results.append(single)
            continue
        # a multi-page PDF writes name_p1, name_p2, ...
        pages = sorted(out.glob(f"{stem}_p*.dxf"))
        if pages:
            results.extend(_collect(out, p.stem, src) for p in pages)
        else:
            results.append(single)
    return results


def vectorize_image(
    image: PathLike,
    out_dir: PathLike = "output_vec",
    **overrides,
) -> VectorizeResult:
    """One drawing in, one result out. Raises if nothing was written."""
    results = vectorize(image, out_dir, **overrides)
    if not results or not results[0].ok:
        raise RuntimeError(f"no DXF was written for {image}")
    return results[0]
