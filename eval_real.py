"""Accuracy on real vector drawings: tiles rendered from your DXF / vector PDF / SVG
files (e.g. the FloorPlanCAD test split), traced by the network, compared with the
drawing's own vectors. Synthetic validation says how well the network learned the
generator; this says how well it does on drawings people actually made.

    python eval_real.py data/raw_cad_dataset/fpcad_svg/test --sample 300 --tiles 300
    python eval_real.py my_dxfs --ckpt checkpoints_fill/best.pth --out eval_real_out
    python eval_real.py data/raw_cad_dataset/fpcad_svg/test_eval --sample 300 --tiles 300 --lowres-k 3

--lowres-k K scores small images enlarged K times for tracing (vectorize --resize K):
tiles drawn with 1 px pens at the small size, shrunk by K and enlarged back; the
metrics are taken at the enlarged size, against the drawing's own vectors.

Metrics (vec_core.vector_metrics): geom_f1 (strokes in the right place), cls_f1
(and with the right weight), end_f1 (line ends and junctions where the drawing has
them), vend_f1 (only ends visible in an image: free ends, corners, junctions, not
straight joints between segments of one line), frag (traced pieces per true
primitive; 1.0 is ideal). Tiles are fixed by
--seed, so runs with different checkpoints or extraction settings compare directly.
FloorPlanCAD draws every stroke 0.1 wide, so there cls_f1 says nothing (all strokes
load as one weight); read geom_f1 and end_f1.
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import cv2
import numpy as np
import torch

from train_vec import TileDataset, predict_batch
from archivectorizer.vec_core import draw_prims, vector_metrics
from archivectorizer.vec_extract import ExtractConfig, extract_primitives
from archivectorizer.vec_model import load_model
from archivectorizer.vec_sources import SOURCE_EXTS, load_sources

KEYS = ("geom_f1", "cls_f1", "end_f1", "vend_f1", "frag")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="*", help="folders/files with DXF, vector PDF or SVG drawings")
    ap.add_argument("--archcad", default=None, help="ArchCAD json.zip: score its eval split (optimistic, see "
                                                    "vec_sources.load_archcad)")
    ap.add_argument("--archcad-n", type=int, default=300)
    ap.add_argument("--lowres-k", type=float, default=0.0, help="score small images enlarged K times (0 = off)")
    ap.add_argument("--alias-p", type=float, default=0.0,
                    help="with --lowres-k: share of small images drawn without anti-aliasing")
    ap.add_argument("--dpi", type=float, default=0.0,
                    help="draw drawings in paper mm (vector PDF pages) at this resolution, enlarged by "
                         "--lowres-k if given, like a page exported or scanned at that DPI (0 = the usual "
                         "zoom range)")
    ap.add_argument("--real-pdf", action="store_true",
                    help="vector PDF pages only: tiles cut from MuPDF renders of the pages at --dpi (their own "
                         "line widths, fills, fonts and paint order; --alias-p of them without anti-aliasing), "
                         "enlarged by --lowres-k, instead of the training renderer (vec_pdfreal)")
    ap.add_argument("--pre", default="cubic", help="--real-pdf: image preparation before the network (vec_pre.METHODS)")
    ap.add_argument("--jpeg", type=int, default=0, help="--real-pdf: save the small image as JPEG of this quality first")
    ap.add_argument("--ckpt", default="checkpoints_fill/best.pth")
    ap.add_argument("--tiles", type=int, default=200)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--sample", type=int, default=0,
                    help="use a fixed random subset of N drawing files (0 = all); big sets load faster")
    ap.add_argument("--out", default="eval_real_out", help="per-tile comparison images and a CSV")
    ap.add_argument("--show", type=int, default=12, help="tiles drawn into the comparison image")
    ap.add_argument("--no-junc", action="store_true", help="extract without the junction maps")
    a = ap.parse_args()

    files = []
    for src in a.sources:
        if os.path.isfile(src):
            files.append(src)
        else:
            for ext in SOURCE_EXTS:
                files += glob.glob(os.path.join(src, "**", "*" + ext), recursive=True)
    files = sorted(set(files))
    if a.sample and len(files) > a.sample:
        pick = np.random.default_rng(a.seed).choice(len(files), a.sample, replace=False)
        files = [files[i] for i in sorted(pick)]
    drawings = load_sources(files, verbose=False) if files else []
    if a.archcad:
        from archivectorizer.vec_sources import load_archcad

        drawings += load_archcad(a.archcad, n=a.archcad_n, split="eval", seed=1)
    if not drawings:
        raise SystemExit("no drawings found in " + ", ".join(a.sources or [str(a.archcad)]))
    print(f"{len(drawings)} drawings, {sum(d.n_primitives() for d in drawings)} primitives")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(a.ckpt, dev).to(dev).eval()
    if dev.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    ds = TileDataset(a.tiles, a.seed, drawings, procedural_p=0.0, size=a.tile, fixed=True,
                     lowres_p=1.0 if a.lowres_k > 0 else 0.0, lowres_k=(a.lowres_k, a.lowres_k), alias_p=a.alias_p,
                     scale=a.dpi / 25.4 * (a.lowres_k if a.lowres_k > 0 else 1.0) if a.dpi > 0 else None)
    if a.real_pdf:
        from archivectorizer.vec_pdfreal import RealPdfTiles

        ds = RealPdfTiles(files, a.tiles, a.seed, size=a.tile, dpi=a.dpi or 150.0, k=a.lowres_k or 1.0,
                          alias_p=a.alias_p, pre=a.pre, jpeg_q=a.jpeg)
    cfg = ExtractConfig().chain_for(a.lowres_k)
    os.makedirs(a.out, exist_ok=True)

    rows, shown, t_net, t_ext = [], [], 0.0, 0.0
    for s in range(0, a.tiles, a.batch):
        tiles = [ds.tile(i) for i in range(s, min(s + a.batch, a.tiles))]
        t0 = time.time()
        o = predict_batch(model, torch.from_numpy(np.stack([t["image"] for t in tiles])), dev)
        t_net += time.time() - t0
        for j, t in enumerate(tiles):
            t0 = time.time()
            prims = extract_primitives(o["center"][j], o["ends"][j], o["ink"][j], cfg, image=t["image"],
                                       junc=None if o["junc"] is None or a.no_junc else o["junc"][j])
            t_ext += time.time() - t0
            m = vector_metrics(prims, t["prims"], a.tile, a.tile, ignore=t["ignore"])
            rows.append([s + j] + [m[k] for k in KEYS])
            if len(shown) < a.show:
                img = cv2.cvtColor(t["image"], cv2.COLOR_GRAY2BGR)
                gt = draw_prims(np.full_like(img, 255), t["prims"])
                pr = draw_prims(np.full_like(img, 255), prims)
                shown.append(np.hstack([img, gt, pr]))

    R = np.array(rows, dtype=np.float64)
    mean = {k: float(R[:, 1 + i].mean()) for i, k in enumerate(KEYS)}
    score = (mean["geom_f1"] + mean["vend_f1"]) / 2
    worst = R[np.argsort(R[:, 1])[:5], 0].astype(int).tolist()
    print(f"{a.tiles} tiles from {len(drawings)} drawings | "
          + "  ".join(f"{k} {mean[k]:.3f}" for k in KEYS) + f"  score (geom+vend)/2 {score:.4f}")
    print(f"network {1000 * t_net / a.tiles:.0f} ms/tile, extraction {1000 * t_ext / a.tiles:.0f} ms/tile; "
          f"worst geom tiles: {worst}")
    with open(os.path.join(a.out, "tiles.csv"), "w") as fh:
        fh.write("tile," + ",".join(KEYS) + "\n")
        for r in rows:
            fh.write(f"{int(r[0])}," + ",".join(f"{v:.4f}" for v in r[1:]) + "\n")
    if shown:
        cv2.imwrite(os.path.join(a.out, "tiles.png"), np.vstack(shown))
        print("input | drawing's vectors | traced:", os.path.join(a.out, "tiles.png"))


if __name__ == "__main__":
    main()
