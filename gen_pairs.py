#!/usr/bin/env python3
"""Renders training pairs from your own vector drawings, to inspect before training.

Training reads DXF, vector PDF and SVG files directly (train_vec.py --sources) and
renders degraded raster tiles with exact target maps on the fly. This script runs
that same renderer once and writes what the network would train on, so you can
check that your files load correctly — layers, line weights, dashes, hatch areas,
text — before spending hours on a training run.

    python gen_pairs.py data/vector_sources --out pairs_out --n 24
    python gen_pairs.py plan.dxf --out pairs_out --lowres-p 1 --n 8   # as small scans enlarged 3x

Each NNN.png panel shows: degraded input tile | predicted-map targets (centerline
heat + end dots) | ink classes (bg, 3 pen weights, fill) | ground-truth vectors.
With --npz the raw arrays are saved too (image, center, ends, ink, junc).

A good pair shows every drawn stroke with a thin centerline, dots on its visible
ends, the right pen-weight class, and dense hatching marked as fill. If strokes
are missing, the loader skipped them (unsupported entity, frozen layer); if
weights look wrong, set them in the DXF (entity or layer lineweight).
"""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

from train_vec import INK_PALETTE, TileDataset
from archivectorizer.vec_core import draw_prims
from archivectorizer.vec_sources import load_sources


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", help="folders or files with DXF, vector PDF or SVG drawings")
    ap.add_argument("--out", default="pairs_out")
    ap.add_argument("--n", type=int, default=24, help="tiles to render")
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0, help="same seed = same tiles")
    ap.add_argument("--screen-p", type=float, default=0.0, help="share drawn like CAD screenshots (1 px lines)")
    ap.add_argument("--lowres-p", type=float, default=0.0, help="share made like small images enlarged for tracing")
    ap.add_argument("--lowres-k", type=float, nargs=2, default=(2.0, 3.5), help="enlargement range of those tiles")
    ap.add_argument("--alias-p", type=float, default=0.0, help="share of those drawn without anti-aliasing")
    ap.add_argument("--scale", type=float, default=None, help="fixed pixels per drawing unit (default: zoom range)")
    ap.add_argument("--npz", action="store_true", help="also save the raw arrays of each tile")
    a = ap.parse_args()

    sources = load_sources(a.sources)
    if not sources:
        raise SystemExit("no drawings loaded — sources must hold .dxf, vector .pdf or .svg files")
    os.makedirs(a.out, exist_ok=True)
    ds = TileDataset(a.n, a.seed, sources, procedural_p=0.0, size=a.tile, fixed=True, screen_p=a.screen_p,
                     lowres_p=a.lowres_p, lowres_k=a.lowres_k, alias_p=a.alias_p, scale=a.scale)
    for i in range(a.n):
        t = ds.tile(i)
        img = cv2.cvtColor(t["image"], cv2.COLOR_GRAY2BGR)
        heat = cv2.applyColorMap((t["center"] * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        heat[t["ends"] > 0.3] = (255, 255, 0)
        cls = t["ink"]
        ink = INK_PALETTE[np.where(cls < len(INK_PALETTE), cls, 0)].copy()
        ink[cls == 254] = (90, 60, 60)    # ANY_LINE: a line of unknown weight
        ink[cls == 255] = (230, 230, 230)  # IGNORE: the loss skips these pixels
        if t.get("ignore") is not None:
            ink[t["ignore"] > 0] //= 2
        truth = draw_prims(np.full_like(img, 255), t["prims"])
        cv2.imwrite(os.path.join(a.out, f"{i:03d}.png"), np.hstack([img, heat, ink, truth]))
        if a.npz:
            np.savez_compressed(os.path.join(a.out, f"{i:03d}.npz"), image=t["image"], center=t["center"],
                                ends=t["ends"], ink=t["ink"], junc=t["junc"])
    print(f"{a.n} pairs from {len(sources)} drawing(s) -> {a.out}  (input | centerline+ends | ink classes | truth)")
    print("happy with the pairs? train with:")
    print(f"  python train_vec.py --init checkpoints_fill/best.pth --sources {' '.join(a.sources)} --out checkpoints_own")


if __name__ == "__main__":
    main()
