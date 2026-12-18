"""Where the trained weights come from.

Three places are tried, in order: a development checkout (the ``checkpoints_*``
folders beside ``train_vec.py``), the local cache, and finally the release
assets on GitHub, which are downloaded once and checked against a pinned
SHA-256. Set ``ARCHIVECTORIZER_CACHE`` to choose the cache folder, or
``ARCHIVECTORIZER_OFFLINE=1`` to forbid downloads.
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Union

RELEASE = "v0.1.0"
BASE_URL = f"https://github.com/NutToCrack/ArchiVectorizer/releases/download/{RELEASE}"

CHUNK = 1 << 20


@dataclass(frozen=True)
class Asset:
    """One downloadable file, pinned by hash."""

    filename: str
    sha256: str
    size: int
    note: str = ""

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self.filename}"


#: The tracing networks. Both are trained only on this project's procedural
#: generators and on AEC-Bench (Apache 2.0), so both are distributable.
MODELS: Dict[str, Asset] = {
    "fill": Asset(
        "archivectorizer-fill-v1.pth",
        "a907b96fbb89dd98088c288c2e5c5d61af43938859fa22e1d9cb5802947253c8",
        131738791,
        "default; best recall on scans, photos and web images",
    ),
    "clean": Asset(
        "archivectorizer-clean-v1.pth",
        "bc5cf011f1e98f3e2485aefb3650615236c0e863d8c8cf0b176f7dc5d9b39aee",
        131739559,
        "AEC-Bench fine-tune; better on sheets plotted from CAD, and at low resolution",
    ),
}

#: Real-ESRGAN enlargers used by ``--pre sr``/``srgen`` (BSD-3-Clause, see
#: THIRD_PARTY_LICENSES.md), mirrored in this project's release.
SR_WEIGHTS: Dict[str, Asset] = {
    "realesr-general-x4v3.pth": Asset(
        "realesr-general-x4v3.pth",
        "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
        4885111,
    ),
    "realesr-animevideov3.pth": Asset(
        "realesr-animevideov3.pth",
        "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
        2504012,
    ),
}

DEFAULT_MODEL = "fill"
#: Kept so ``--ckpt checkpoints_fill/best.pth`` from older docs still works.
LEGACY_PREFIX = "checkpoints_"


def cache_dir() -> Path:
    """Where downloaded weights are kept."""
    env = os.environ.get("ARCHIVECTORIZER_CACHE")
    if env:
        return Path(env).expanduser()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "archivectorizer" / "weights"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "archivectorizer"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "archivectorizer"


def _dev_root() -> Optional[Path]:
    """The source checkout this package was imported from, if it is one."""
    root = Path(__file__).resolve().parent.parent
    return root if (root / "train_vec.py").is_file() else None


def _offline() -> bool:
    return os.environ.get("ARCHIVECTORIZER_OFFLINE", "").strip() not in ("", "0", "false", "False")


def file_sha256(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _download(asset: Asset, dest: Path) -> Path:
    if _offline():
        raise FileNotFoundError(
            f"{dest} is missing and ARCHIVECTORIZER_OFFLINE is set. "
            f"Fetch {asset.url} by hand and put it there."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    mb = asset.size / (1 << 20)
    print(f"[weights] downloading {asset.filename} ({mb:.0f} MB) from {asset.url}", flush=True)
    got = 0
    try:
        with urllib.request.urlopen(asset.url) as src, open(part, "wb") as out:
            while True:
                block = src.read(CHUNK)
                if not block:
                    break
                out.write(block)
                got += len(block)
                if asset.size:
                    print(f"\r[weights]   {got / (1 << 20):6.0f} / {mb:.0f} MB", end="", flush=True)
        print(flush=True)
        digest = file_sha256(part)
        if digest != asset.sha256:
            raise OSError(
                f"{asset.filename} does not match its pinned hash "
                f"(got {digest}, expected {asset.sha256}); the download was dropped."
            )
        part.replace(dest)
    finally:
        if part.exists():
            part.unlink()
    print(f"[weights] saved {dest}", flush=True)
    return dest


def _fetch(asset: Asset, local_names: tuple = ()) -> Path:
    """A development copy if there is one, else the cache, else a download."""
    root = _dev_root()
    if root is not None:
        for rel in local_names:
            p = root / rel
            if p.is_file():
                return p
    cached = cache_dir() / asset.filename
    if cached.is_file():
        return cached
    return _download(asset, cached)


def resolve_checkpoint(spec: Union[str, os.PathLike, None] = None) -> Path:
    """Turn ``None``, a model name (``fill``/``clean``) or a path into a file.

    A path that exists is returned as it is, so your own trained checkpoints
    keep working; a missing ``checkpoints_<name>/best.pth`` is read as the
    model name ``<name>``.
    """
    spec = DEFAULT_MODEL if spec is None else spec
    name = str(spec)

    if name in MODELS:
        return _fetch(MODELS[name], local_names=(f"checkpoints_{name}/best.pth",))

    path = Path(name)
    if path.is_file():
        return path

    folder = path.parent.name
    if folder.startswith(LEGACY_PREFIX):
        short = folder[len(LEGACY_PREFIX):]
        if short in MODELS:
            return resolve_checkpoint(short)

    raise FileNotFoundError(
        f"No checkpoint at {name}. Give a path to one you trained, or a model "
        f"name: {', '.join(sorted(MODELS))}."
    )


def sr_weight(filename: str) -> Path:
    """The Real-ESRGAN file used by the image-preparation pass."""
    asset = SR_WEIGHTS.get(filename)
    if asset is None:
        raise KeyError(f"unknown enlarger weight {filename!r}")
    return _fetch(asset, local_names=(f"weights/realesrgan/{filename}",))


def describe() -> str:
    lines = [f"cache: {cache_dir()}", f"release: {RELEASE}", ""]
    for name, a in MODELS.items():
        cached = (cache_dir() / a.filename).is_file()
        root = _dev_root()
        local = root is not None and (root / f"checkpoints_{name}/best.pth").is_file()
        where = "source tree" if local else ("cache" if cached else "not fetched yet")
        lines.append(f"{name:6s} {a.size / (1 << 20):6.0f} MB  {where:14s}  {a.note}")
    return "\n".join(lines)
