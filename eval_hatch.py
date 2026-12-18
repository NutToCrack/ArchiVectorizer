"""Hatch-object test on real renders of PDF pages that keep CAD layers.

The page's hatching is known from its layers (HATCH/PATT/POCHE/INSUL/GRAVEL/EARTH,
vec_sources.HATCH_LAYER); everything else is line art. Per tile (RealPdfTiles), the
network traces the tile, extract_primitives makes the lines and vec_hatch.find_hatches
turns hatched areas into hatch objects. Measured, over all tiles:

  replaced on hatch      share of the replaced traced lines' length that lies on
                         hatch-layer ink (the rest was line art taken for hatching)
  replaced on lines      share of it on other layers' lines (real lines lost)
  pattern on hatch       share of the hatch objects' pattern lines (drawn back) that
                         lie on hatch-layer ink: position, angle and spacing right
  hatch converted        share of visible hatch-layer ink inside hatch objects
  hatch traced           share of it near any traced line (what could be converted)
  line hatch             the part of the hatch-layer ink that is straight parallel lines
                         at an even spacing (what a line pattern can stand for; batt
                         insulation, stipple, gravel and earth cannot): its share of the
                         hatch ink, converted from the traced lines, and converted by the
                         same rules from the true lines (the rules' own limit)
  pattern on ink         share of the pattern lines on dark pixels of the page image (any
                         ink, whatever its layer): drawn back, does the hatch look like the
                         page? (some pages hatch on layers HATCH_LAYER does not name, so
                         "on hatch" undercounts there)

    python eval_hatch.py data/aec_layered/fill_test.txt --dpi 150 --ckpt checkpoints_fill/best.pth
"""
from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np
import torch

from train_vec import predict_batch
from archivectorizer.vec_core import prim_sample
from archivectorizer.vec_extract import ExtractConfig, extract_primitives
from archivectorizer.vec_core import THIN, Prim
from archivectorizer.vec_hatch import _combs, _families, find_hatches, hatch_lines
from archivectorizer.vec_model import load_model
from archivectorizer.vec_pdfreal import RealPdfTiles
from archivectorizer.vec_render import centerline_mask
from archivectorizer.vec_sources import load_pdf_pages


def hatch_mask(hatch: np.ndarray, size: int, width: int) -> np.ndarray:
    m = np.zeros((size, size), np.uint8)
    for x1, y1, x2, y2 in hatch:
        cv2.line(m, (int(round(x1 * 16)), int(round(y1 * 16))), (int(round(x2 * 16)), int(round(y2 * 16))),
                 1, width, cv2.LINE_8, 4)
    return m > 0


def line_hatch(hatch: np.ndarray, size: int, width: int, plain: np.ndarray) -> np.ndarray:
    """Mask of the hatch segments that are visible straight parallel lines at an even
    spacing: combs whose lines are longer than 1.4 spacings (the zigzag strokes of batt
    insulation are not) with paper between them in the image (not lines drawn under a
    thick outline or packed into a grey tone)."""
    if len(hatch) < 4:
        return np.zeros((size, size), bool)
    g = np.asarray(hatch, np.float64)
    dv = g[:, 2:4] - g[:, 0:2]
    L = np.hypot(dv[:, 0], dv[:, 1])
    g, L, dv = g[L >= 4.0], L[L >= 4.0], dv[L >= 4.0]
    if len(g) < 4:
        return np.zeros((size, size), bool)
    th = np.degrees(np.arctan2(dv[:, 1], dv[:, 0])) % 180.0
    keep = []
    for a, fam in _families(th, L, 24.0):
        n = np.array([-np.sin(np.radians(a)), np.cos(np.radians(a))])
        for idx, sp in _combs(g[fam], a, 1.2, 40.0, 4):
            sel = fam[idx]
            if np.median(L[sel]) < 1.4 * sp:
                continue
            mid = 0.5 * (g[sel, 0:2] + g[sel, 2:4])
            q = np.round(np.concatenate([mid + 0.5 * sp * n, mid - 0.5 * sp * n])).astype(int)
            q = q[(q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < size) & (q[:, 1] < size)]
            if len(q) and float((plain[q[:, 1], q[:, 0]] >= 230).mean()) >= 0.5:
                keep += list(sel)
    return hatch_mask(g[keep], size, width) if keep else np.zeros((size, size), bool)


def poly_mask(hs, size: int) -> np.ndarray:
    m = np.zeros((size, size), np.uint8)
    for h in hs:
        cv2.fillPoly(m, [np.round(h.ext).astype(np.int32)], 1)
        for hh in h.holes:
            cv2.fillPoly(m, [np.round(hh).astype(np.int32)], 0)
    return m > 0


def on_mask(prims, mask: np.ndarray, ign: np.ndarray):
    """(points on mask, points counted) along primitives, 1 px apart, ignore area left out."""
    n = k = 0
    S = mask.shape[0]
    for p in prims:
        pts = np.round(prim_sample(p, 1.0)).astype(int)
        pts = pts[(pts[:, 0] >= 0) & (pts[:, 1] >= 0) & (pts[:, 0] < S) & (pts[:, 1] < S)]
        if not len(pts):
            continue
        keep = ~ign[pts[:, 1], pts[:, 0]]
        n += int(keep.sum())
        k += int((mask[pts[:, 1], pts[:, 0]] & keep).sum())
    return k, n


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
    ap.add_argument("--out", default=None, help="folder for a contact sheet of tiles with hatch objects")
    ap.add_argument("--show", type=int, default=10)
    a = ap.parse_args()

    items = []
    for p in a.pages:
        if "#" in p:
            items.append(p)
        else:
            items += [ln.strip() for ln in open(p, encoding="utf-8") if ln.strip() and not ln.startswith("#")]
    load_pdf_pages(items, verbose=False)
    ds = RealPdfTiles(items, a.tiles, a.seed, size=512, dpi=a.dpi, k=a.lowres_k, alias_p=a.alias_p, pre=a.pre,
                      hatch_anchor_p=a.hatch_anchor_p)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(a.ckpt, dev).to(dev).eval()
    S = dict(rep=0, rep_h=0, rep_l=0, pat=0, pat_h=0, pat_i=0, h=0, h_in=0, h_tr=0, hatches=0, tiles_h=0, tiles_with=0,
             lines=0, hl=0, hl_in=0, hl_gt=0)
    shown = []
    t0 = time.time()
    for s0 in range(0, a.tiles, a.batch):
        tiles = [ds.tile(i) for i in range(s0, min(s0 + a.batch, a.tiles))]
        o = predict_batch(model, torch.from_numpy(np.stack([t["image"] for t in tiles])), dev)
        for j, t in enumerate(tiles):
            size = t["image"].shape[0]
            r = float(t["lowres_k"])
            ign = t["ignore"].astype(bool)
            dark = cv2.erode(t["plain"], np.ones((3, 3), np.uint8)) < 230  # thin lines at 77 DPI render 195-215
            H = hatch_mask(t["hatch"], size, max(1, int(round(r))) + 2) & ~ign & dark if len(t["hatch"]) else np.zeros((size, size), bool)
            Hd = cv2.dilate(H.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            L = cv2.dilate(centerline_mask(t["prims"], size, size).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            L &= ~Hd
            HL = line_hatch(t["hatch"], size, max(1, int(round(r))) + 2, t["plain"]) & H
            junc = o["junc"][j] if o["junc"] is not None else None
            prims = extract_primitives(o["center"][j], o["ends"][j], o["ink"][j], ExtractConfig().chain_for(r),
                                       image=t["image"], junc=junc)
            kept, hs = find_hatches(prims, (size, size), r, image=t["plain"])
            kid = set(id(p) for p in kept)
            removed = [p for p in prims if id(p) not in kid]
            k_h, n = on_mask(removed, Hd, ign)
            k_l, _ = on_mask(removed, L, ign)
            S["rep"] += n; S["rep_h"] += k_h; S["rep_l"] += k_l
            from archivectorizer.vec_core import Prim
            pat = [Prim("line", h.w, sg) for h in hs for sg in hatch_lines(h)]
            k_p, n_p = on_mask(pat, Hd, ign)
            k_i, _ = on_mask(pat, cv2.dilate(dark.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, ign)
            S["pat"] += n_p; S["pat_h"] += k_p; S["pat_i"] += k_i
            hm = poly_mask(hs, size)
            if HL.any():
                # the rules on the true lines: line art plus the hatch layer's segments
                hl = np.hypot(t["hatch"][:, 2] - t["hatch"][:, 0], t["hatch"][:, 3] - t["hatch"][:, 1])
                gtp = list(t["prims"]) + [Prim("line", THIN, np.asarray(sg, float)) for sg, l in zip(t["hatch"], hl) if l >= 1.0]
                _, hg = find_hatches(gtp, (size, size), r, image=t["plain"])
                S["hl"] += int(HL.sum()); S["hl_in"] += int((HL & hm).sum()); S["hl_gt"] += int((HL & poly_mask(hg, size)).sum())
            tr = np.zeros((size, size), np.uint8)
            for p in prims:
                pts = np.round(prim_sample(p, 1.0)).astype(np.int32)
                if len(pts) >= 2:
                    cv2.polylines(tr, [pts.reshape(-1, 1, 2)], False, 1, 5)
            S["h"] += int(H.sum()); S["h_in"] += int((H & (hm > 0)).sum()); S["h_tr"] += int((H & (tr > 0)).sum())
            S["hatches"] += len(hs); S["tiles_h"] += int(H.sum() > 50); S["tiles_with"] += int(len(hs) > 0)
            S["lines"] += len(prims)
            if a.out and hs and len(shown) < a.show:
                img = cv2.cvtColor(t["plain"], cv2.COLOR_GRAY2BGR)
                gt = img.copy(); gt[H] = (0, 0, 230); gt[L & dark] = (200, 120, 0)
                res = np.full_like(img, 255)
                from archivectorizer.vec_core import draw_prims
                draw_prims(res, kept, color=(0, 0, 0))
                draw_prims(res, pat, color=(0, 160, 0))
                for h in hs:
                    cv2.polylines(res, [np.round(h.ext).astype(np.int32)], True, (0, 0, 230), 1)
                shown.append(np.hstack([gt, res]))
    q = lambda x, y: x / max(y, 1)
    tag = f"{os.path.basename(os.path.dirname(a.ckpt))} {a.dpi:g}dpi k{a.lowres_k:g} {a.pre}"
    print(f"{tag} | {a.tiles} tiles, {S['tiles_h']} with hatch ink, {S['tiles_with']} with hatch objects, "
          f"{S['hatches']} hatches | replaced {S['rep']} px: on hatch {q(S['rep_h'], S['rep']):.3f}, on lines {q(S['rep_l'], S['rep']):.3f} "
          f"| pattern on hatch {q(S['pat_h'], S['pat']):.3f}, on ink {q(S['pat_i'], S['pat']):.3f} "
          f"| hatch converted {q(S['h_in'], S['h']):.3f} (traced {q(S['h_tr'], S['h']):.3f}) "
          f"| line hatch {q(S['hl'], S['h']):.3f} of it, converted {q(S['hl_in'], S['hl']):.3f} (from true lines {q(S['hl_gt'], S['hl']):.3f}) "
          f"| {time.time() - t0:.0f}s")
    if a.out and shown:
        os.makedirs(a.out, exist_ok=True)
        cv2.imwrite(os.path.join(a.out, "hatch_tiles.jpg"), cv2.resize(np.vstack(shown), None, fx=0.6, fy=0.6))


if __name__ == "__main__":
    main()
