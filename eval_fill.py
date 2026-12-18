"""Fill test on real renders of PDF pages that keep CAD layers.

Hatching on layers named HATCH/PATT/POCHE/INSUL/GRAVEL/EARTH (vec_sources.HATCH_LAYER)
is the true fill; everything else on the page is line art. Per tile (RealPdfTiles,
pages given as "path#page" lines in a list file):

  hatch found   share of hatch-layer ink pixels inside the predicted fill
  lines eaten   share of line-art centreline pixels (other layers) inside the fill
  precision     share of predicted fill within a few pixels of hatch-layer ink

for the network alone (P(fill) > 0.5) and after vectorize.fill_regions (the fill pass
of the vectorizer: smoothing, grey texture, closing, bands).

    python eval_fill.py data/aec_layered/fill_test.txt --dpi 77 --lowres-k 3 --ckpt checkpoints_fill/best.pth
"""
from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np
import torch

from train_vec import predict_batch
from archivectorizer.vec_core import INK_FILL
from archivectorizer.vec_model import load_model
from archivectorizer.vec_pdfreal import RealPdfTiles
from archivectorizer.vec_render import _hatch_areas_dense, centerline_mask
from archivectorizer.vec_sources import load_pdf_pages


def hatch_mask(hatch: np.ndarray, size: int, width: int) -> np.ndarray:
    m = np.zeros((size, size), np.uint8)
    for x1, y1, x2, y2 in hatch:
        cv2.line(m, (int(round(x1 * 16)), int(round(y1 * 16))), (int(round(x2 * 16)), int(round(y2 * 16))),
                 1, width, cv2.LINE_8, 4)
    return m > 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pages", nargs="+", help="list files of path#page lines, or path#page items")
    ap.add_argument("--ckpt", default="checkpoints_fill/best.pth")
    ap.add_argument("--dpi", type=float, default=150.0)
    ap.add_argument("--lowres-k", type=float, default=1.0)
    ap.add_argument("--alias-p", type=float, default=0.0)
    ap.add_argument("--pre", default="cubic")
    ap.add_argument("--tiles", type=int, default=200)
    ap.add_argument("--hatch-anchor-p", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default=None, help="folder for a contact sheet of the first tiles")
    ap.add_argument("--show", type=int, default=12)
    a = ap.parse_args()

    items = []
    for p in a.pages:
        if "#" in p:
            items.append(p)
        else:
            items += [ln.strip() for ln in open(p, encoding="utf-8") if ln.strip() and not ln.startswith("#")]
    load_pdf_pages(items)  # fills the page cache, prints the totals
    ds = RealPdfTiles(items, a.tiles, a.seed, size=512, dpi=a.dpi, k=a.lowres_k, alias_p=a.alias_p, pre=a.pre,
                      hatch_anchor_p=a.hatch_anchor_p)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(a.ckpt, dev).to(dev).eval()
    from archivectorizer.pipeline import fill_regions

    S = dict(d=0, d_net=0, d_fill=0, h=0, h_net=0, h_fill=0, l=0, l_net=0, l_fill=0, p_net=0, pn_ok=0, p_fill=0, pf_ok=0, tiles_h=0)
    shown = []
    t0 = time.time()
    for s in range(0, a.tiles, a.batch):
        tiles = [ds.tile(i) for i in range(s, min(s + a.batch, a.tiles))]
        o = predict_batch(model, torch.from_numpy(np.stack([t["image"] for t in tiles])), dev)
        for j, t in enumerate(tiles):
            size = t["image"].shape[0]
            r = float(t["lowres_k"])
            ign = t["ignore"]
            # only hatch the render shows (layers off in the default view, masks)
            dark = cv2.erode(t["plain"], np.ones((3, 3), np.uint8)) < 200
            H = hatch_mask(t["hatch"], size, max(1, int(round(r))) + 2) & ~ign & dark
            # hatch areas that read as texture at this scale (the training rule): these
            # should come out as fill; sparse hatch may stay traced lines
            hd = t["hatch"][_hatch_areas_dense(t["hatch"], r, size, size)] if len(t["hatch"]) else t["hatch"]
            HD = hatch_mask(hd, size, max(1, int(round(r))) + 2) & H
            near_h = cv2.dilate(H.astype(np.uint8), cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * int(4 * r) + 1,) * 2)) > 0
            L = cv2.dilate(centerline_mask(t["prims"], size, size).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            L &= ~ign & ~(cv2.dilate(H.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
            ink = o["ink"][j]
            net = ink[INK_FILL] > 0.5
            _, fm = fill_regions(t["plain"], ink)
            fm = fm > 0
            S["h"] += int(H.sum()); S["h_net"] += int((H & net).sum()); S["h_fill"] += int((H & fm).sum())
            S["d"] += int(HD.sum()); S["d_net"] += int((HD & net).sum()); S["d_fill"] += int((HD & fm).sum())
            S["l"] += int(L.sum()); S["l_net"] += int((L & net).sum()); S["l_fill"] += int((L & fm).sum())
            S["p_net"] += int((net & ~ign).sum()); S["pn_ok"] += int((net & near_h & ~ign).sum())
            S["p_fill"] += int((fm & ~ign).sum()); S["pf_ok"] += int((fm & near_h & ~ign).sum())
            S["tiles_h"] += int(H.sum() > 50)
            if a.out and len(shown) < a.show:
                img = cv2.cvtColor(t["plain"], cv2.COLOR_GRAY2BGR)
                gt = img.copy(); gt[H] = (0, 0, 230); gt[HD] = (200, 0, 200); gt[L] = (200, 120, 0)
                pr = img.copy(); pr[fm] = (0.5 * pr[fm] + (0, 200, 0)).astype(np.uint8)
                shown.append(np.hstack([gt, pr]))
    q = lambda x, y: x / max(y, 1)
    tag = f"{os.path.basename(os.path.dirname(a.ckpt))} {a.dpi:g}dpi k{a.lowres_k:g} {a.pre}"
    print(f"{tag} | {a.tiles} tiles, {S['tiles_h']} with hatch | "
          f"texture hatch {S['d'] / max(S['h'], 1):.2f} of hatch ink | "
          f"net: texture found {q(S['d_net'], S['d']):.3f} hatch found {q(S['h_net'], S['h']):.3f} lines eaten {q(S['l_net'], S['l']):.3f} "
          f"precision {q(S['pn_ok'], S['p_net']):.3f} | "
          f"fill pass: texture found {q(S['d_fill'], S['d']):.3f} hatch found {q(S['h_fill'], S['h']):.3f} lines eaten {q(S['l_fill'], S['l']):.3f} "
          f"precision {q(S['pf_ok'], S['p_fill']):.3f} | {time.time() - t0:.0f}s")
    if a.out and shown:
        os.makedirs(a.out, exist_ok=True)
        rows = [np.hstack(shown[i:i + 2]) if i + 1 < len(shown) else np.hstack([shown[i], np.zeros_like(shown[i])])
                for i in range(0, len(shown), 2)]
        cv2.imwrite(os.path.join(a.out, "fill_tiles.jpg"), cv2.resize(np.vstack(rows), None, fx=0.5, fy=0.5))


if __name__ == "__main__":
    main()
