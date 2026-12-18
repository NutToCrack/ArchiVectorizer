#!/usr/bin/env python3
"""Turns 2D drawings into CAD lines (DXF with line weights, SVG, preview PNG).

Inputs: images (PNG, JPG, TIF, scans, screenshots) and PDFs.
  * PDF pages that still contain vectors (plotted from Archicad, AutoCAD...)
    are read directly: exact lines, arcs, circles, pen widths and text, no network.
  * Raster images and scanned PDF pages go through the network
    (vec_model), which traces every stroke, then stroke extraction and clean-up
    (vec_extract). A text detector (vec_text, EasyOCR) then finds the words: their
    strokes are taken out of the lines and the strings written as DXF TEXT.

Output units: pixels, unless you give the resolution and drawing scale
(--dpi 300 --scale 100): then the DXF is in real millimetres.

    python vectorize.py plan.png
    python vectorize.py scan.jpg --dpi 300 --scale 100
    python vectorize.py drawings.pdf --scale 50
    python vectorize.py page.pdf --force-raster --dpi 200
"""

from __future__ import annotations

import argparse
import math
import glob
import os
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

from archivectorizer.vec_core import INK_FILL, NUM_INK, NUM_JUNC, THICK, draw_prims, export_dxf, export_svg
from archivectorizer.vec_extract import ExtractConfig, extract_primitives

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
INK_PALETTE = np.array([[255, 255, 255], [200, 110, 0], [0, 140, 0], [20, 20, 20], [170, 170, 255]], np.uint8)


# ----------------------------------------------------------------------------
# Input
# ----------------------------------------------------------------------------


def to_gray(img: np.ndarray) -> np.ndarray:
    """Any image -> dark ink on white. Dark-background CAD screenshots are inverted;
    coloured lines keep their darkest channel so yellow or cyan lines stay visible."""
    if img.ndim == 2:
        g = img
        return 255 - g if np.median(g) < 128 else g
    if img.shape[2] == 4:  # alpha onto white
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3].astype(np.float32) * a + 255 * (1 - a)).astype(np.uint8)
    mx = img.max(axis=2)
    if np.median(mx) < 128:
        return 255 - mx
    return img.min(axis=2)


def estimate_resize(gray: np.ndarray, target_width: float = 3.5, max_width: float = 6.0,
                    thin_share: float = 0.6, max_pixels: float = 36e6) -> float:
    """Resize factor from the typical stroke width (ink pixels per skeleton pixel).

    The network trained on 0.6-4.5 px strokes and handles up to about 6 px, so very
    high resolution scans are shrunk to about target_width px. Drawings of 1 px
    lines (small renders, screenshots) are enlarged, 3x up to 1000 px on the long
    side and 2x above: details a few pixels across, such as small loops or boards
    3 px apart, then stay apart when traced."""
    from skimage.morphology import skeletonize

    small = gray
    f0 = 1.0
    if gray.size > 8e6:
        f0 = (8e6 / gray.size) ** 0.5
        small = cv2.resize(gray, None, fx=f0, fy=f0, interpolation=cv2.INTER_AREA)
    ink = (small < 160).astype(np.uint8)
    if ink.sum() >= 100:
        dt = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
        w = 2.0 * dt[skeletonize(ink > 0)] / f0
        w = w[w > 0]
        if len(w) and float(np.median(w)) > max_width:
            return float(np.clip(target_width / float(np.median(w)), 0.25, 1.0))
    if f0 < 1.0 or gray.size * 4 > max_pixels:
        return 1.0
    # thin: with every faint pixel counted as ink, most of the skeleton is still
    # within one pixel of the paper (strokes 1-2 px wide). Skeleton over wide ink
    # (title bars, poche, details merged into blobs) is no stroke width and is left
    # out: a page of 1 px lines with a black header still needs enlarging.
    ink = (small < ink_threshold(small)).astype(np.uint8)
    sk = skeletonize(ink > 0)
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 3)[sk]
    dt = dt[dt <= 2.5]
    if len(dt) < 100:
        return 1.0
    if float((dt <= 1.0).mean()) < thin_share:
        return 1.0
    # small whole-page images (web and catalogue images up to ~1000 px) hold details
    # a pixel or two across: 3x traced them best (riser 903 px, stadium section
    # 800 px); larger ones 2x (section details 1199 and 1415 px, 2026-12-15)
    k = 3.0 if max(gray.shape) <= 1000 else 2.0
    return k if gray.size * k * k <= max_pixels else 2.0


# ----------------------------------------------------------------------------
# Network inference with seamless tiling
# ----------------------------------------------------------------------------


@torch.no_grad()
def predict_maps(model, gray: np.ndarray, device, tile: int = 512, overlap: int = 96, batch: int = 8):
    from archivectorizer.vec_model import normalize_gray

    H, W = gray.shape
    Hp, Wp = max(H, tile), max(W, tile)
    img = np.full((Hp, Wp), 255, np.uint8)
    img[:H, :W] = gray
    stride = tile - overlap

    def starts(n):
        s = list(range(0, max(n - tile, 0) + 1, stride))
        if s[-1] + tile < n:
            s.append(n - tile)
        return s

    ramp = np.minimum(np.arange(tile) + 1, tile - np.arange(tile)).astype(np.float32)
    ramp = np.clip(ramp / max(overlap, 1), 1e-3, 1.0)
    wt = np.outer(ramp, ramp)
    acc_dtype = np.float32 if Hp * Wp <= 25e6 else np.float16
    center = np.zeros((Hp, Wp), np.float32)
    ends = np.zeros((Hp, Wp), np.float32)
    ink = np.zeros((NUM_INK, Hp, Wp), acc_dtype)
    junc = np.zeros((NUM_JUNC, Hp, Wp), acc_dtype)
    norm = np.zeros((Hp, Wp), np.float32)
    coords = [(y, x) for y in starts(Hp) for x in starts(Wp)]
    # inference_mode: without it every forward kept its autograd graph, and on
    # Windows the ballooning VRAM spills into shared memory, slowing all later
    # GPU work (OCR, detection, entourage traces) 10-100x for the whole run
    with torch.inference_mode():
        for i in range(0, len(coords), batch):
            cs = coords[i:i + batch]
            t = torch.from_numpy(np.stack([img[y:y + tile, x:x + tile] for y, x in cs])).to(device)
            x_in = normalize_gray(t).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(x_in)
            c = torch.sigmoid(out["center"].float())[:, 0].cpu().numpy()
            e = torch.sigmoid(out["ends"].float())[:, 0].cpu().numpy()
            k = torch.softmax(out["ink"].float(), dim=1).cpu().numpy()
            q = torch.sigmoid(out["junc"].float()).cpu().numpy()
            for j, (y, x) in enumerate(cs):
                center[y:y + tile, x:x + tile] += c[j] * wt
                ends[y:y + tile, x:x + tile] += e[j] * wt
                ink[:, y:y + tile, x:x + tile] += (k[j] * wt).astype(acc_dtype)
                junc[:, y:y + tile, x:x + tile] += (q[j] * wt).astype(acc_dtype)
                norm[y:y + tile, x:x + tile] += wt
    center /= norm
    ends /= norm
    ink = (ink.astype(np.float32) / norm)
    junc = (junc.astype(np.float32) / norm)
    return center[:H, :W], ends[:H, :W], ink[:, :H, :W], junc[:, :H, :W]


# ----------------------------------------------------------------------------
# Preview and raster check
# ----------------------------------------------------------------------------


def ink_threshold(gray: np.ndarray) -> float:
    """Grey level below which a pixel counts as ink: a margin under the paper level that
    grows with paper noise, so faint anti-aliased lines count on clean images and paper
    grain does not on scans."""
    paper = float(np.percentile(gray, 90))
    near = gray[gray > paper - 15].astype(np.float32)
    noise = 1.4826 * float(np.median(np.abs(near - paper))) if near.size else 0.0
    return float(np.clip(paper - max(30.0, 6.0 * noise), 100.0, 230.0))


def _band_polygon(comp: np.ndarray):
    """A long narrow fill (a hatched layer in a section, an insulation band) as a clean
    strip: its centre line fitted with lines and arcs, widened by its median width.
    None for areas that are not band-like (wide or blotchy poche)."""
    from shapely.geometry import LineString
    from shapely.ops import unary_union
    from skimage.morphology import skeletonize
    from archivectorizer.vec_core import Prim, prim_sample
    from archivectorizer.vec_extract import clean_skeleton, fit_closed, fit_open, join_strokes, prune_spurs, trace_skeleton

    dt = cv2.distanceTransform(comp, cv2.DIST_L2, 3)
    sk = clean_skeleton(skeletonize(comp > 0))
    if sk.sum() < 10:
        return None
    hw = float(np.median(dt[sk > 0]))
    if hw < 1.0 or sk.sum() < 8 * hw:
        return None
    edges, _, forced, _ = trace_skeleton(sk)
    edges = join_strokes(prune_spurs(edges, 2.5 * hw + 2.0), forced)
    cfg = ExtractConfig(line_tol=1.5, arc_tol=1.5, min_line_len=2.0)
    segs = []
    for e in edges:
        L = float(np.linalg.norm(np.diff(e.pts, axis=0), axis=1).sum())
        if L < 2 * hw and not e.closed:
            continue
        pieces = [q for q in (fit_closed(e.pts, e.node, cfg) if e.closed else fit_open(e.pts, e.node, cfg))
                  if q[0] != "skip"]
        for j, (kind, g, P) in enumerate(pieces):
            g = np.asarray(g, np.float64)
            if (not e.closed and len(pieces) > 1 and j in (0, len(pieces) - 1)
                    and float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) < 2 * hw):
                # a stub at a band's end runs into a blot where a line crosses it
                continue
            if kind == "line":
                # a band near the drawing's axes runs along them: blots where bands meet
                # tilt short traced pieces
                a = math.atan2(g[3] - g[1], g[2] - g[0])
                q = round(a / (math.pi / 2)) * (math.pi / 2)
                if abs(a - q) <= math.radians(10):
                    c, h = 0.5 * (g[0:2] + g[2:4]), 0.5 * float(np.linalg.norm(g[2:4] - g[0:2]))
                    u = np.array([math.cos(q), math.sin(q)]) * h
                    g = np.concatenate([c - u, c + u])
            S = prim_sample(Prim(kind, 0, g), 1.0)
            if len(S) < 2:
                continue
            Pi = np.round(P).astype(int)
            w = float(np.median(dt[np.clip(Pi[:, 1], 0, dt.shape[0] - 1), np.clip(Pi[:, 0], 0, dt.shape[1] - 1)]))
            segs.append((S, w, len(S)))
    if not segs:
        return None
    # one width per band: pieces within a third of the band's length-weighted width
    # take it, so a strip does not step where the trace wobbles
    ws = np.array([w for _, w, _ in segs])
    bw = float(np.average(ws, weights=[n for _, _, n in segs]))
    parts = []
    for S, w, _ in segs:
        w = bw if abs(w - bw) <= 0.35 * bw else 0.5 * (w + hw)
        parts.append(LineString(S).buffer(max(0.0, w - 0.5), cap_style=3, join_style=2))
    poly = unary_union(parts)
    # square caps reach past the band's ends: trim them to the traced area, loosely, so
    # the strip's long sides stay straight where the traced area narrows
    cs, _ = cv2.findContours(cv2.dilate(comp, np.ones((9, 9), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    from shapely.geometry import Polygon

    lim = unary_union([Polygon(c.reshape(-1, 2)).buffer(0) for c in cs if len(c) >= 3])
    poly = poly.intersection(lim).simplify(0.4)
    # accept the strip only if it stands for the area: most of it covered, little added
    r = np.zeros_like(comp)
    for p in getattr(poly, "geoms", [poly]):
        if p.geom_type == "Polygon" and not p.is_empty:
            cv2.fillPoly(r, [np.round(np.array(p.exterior.coords)).astype(np.int32)], 1)
            for h in p.interiors:
                cv2.fillPoly(r, [np.round(np.array(h.coords)).astype(np.int32)], 0)
    a = float(comp.sum())
    # long strips may carry blots where bands meet (the network over-fills corners):
    # they need to cover less of the traced area
    need = 0.65 if sk.sum() >= 12 * hw else 0.8
    if a == 0 or float((r & comp).sum()) / a < need or float(r.sum()) > 1.35 * a:
        return None
    return poly


def _texture_mask(work: np.ndarray, pf: np.ndarray, open_px: int = 5, dark: float = 35.0,
                  min_pf: float = 0.2) -> np.ndarray:
    """Grey textured areas read from the image: smoothed ink darker than `dark`, wider
    than `open_px`, grey on average (not solid ink), with no paper showing through.
    Fine hatching in a thin band often gets a low fill probability pixel by pixel, so the
    network only has to back the area as a whole (mean P(fill) >= min_pf); dense line
    art, which the network reads as lines, stays out, and so does one web of grey lines
    that holds most of the ink."""
    w = work.astype(np.float32)
    paper = float(np.percentile(w, 90))
    d = cv2.GaussianBlur(np.clip(paper - w, 0, 255), (0, 0), 1.0)
    reg = (d > dark).astype(np.uint8)
    reg = cv2.morphologyEx(reg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(reg, connectivity=8)
    if n < 2:
        return np.zeros(work.shape, bool)
    area = np.maximum(st[:, cv2.CC_STAT_AREA], 1)
    mean = np.bincount(lab.ravel(), w.ravel(), n) / area
    white = np.bincount(lab.ravel(), (w > paper - 20).ravel().astype(np.float64), n) / area
    pfm = np.bincount(lab.ravel(), pf.ravel().astype(np.float64), n) / area
    keep = (st[:, cv2.CC_STAT_AREA] >= 100) & (mean >= 120) & (white < 0.05) & (pfm >= min_pf)
    keep[0] = False
    # grey line art enlarged a few times is wider than the opening and joins up into one
    # web: an area holding most of the drawing's ink and mostly holes (low solidity) is
    # the drawing's lines, not a tone
    tot = float(st[1:, cv2.CC_STAT_AREA].sum())
    for i in np.nonzero(keep & (st[:, cv2.CC_STAT_AREA] >= 0.6 * tot))[0]:
        x, y, w_, h_ = st[i, :4]
        c = (lab[y:y + h_, x:x + w_] == i).astype(np.uint8)
        cs, _ = cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        full = np.zeros_like(c)
        cv2.drawContours(full, cs, -1, 1, -1)
        if st[i, cv2.CC_STAT_AREA] < 0.5 * float(full.sum()):
            keep[i] = False
    return keep[lab]


def fill_regions(work: np.ndarray, ink: np.ndarray, min_area: float = 120.0, thresh: float = 0.5,
                 max_hole: float = 40.0):
    """Areas the network marks as fill (solid poche, hatching too dense to trace):
    ([(exterior (n,2), [holes], solid)], mask) in working pixels. Dark areas are solid
    fills, grey ones hatching.

    The fill probability is smoothed, thresholded, joined with grey texture the network
    backs (_texture_mask) and closed, so a thin hatched band
    comes out as one strip, not a row of specks. Band-like areas are rebuilt as clean
    strips of constant width (_band_polygon); others keep their simplified outline.
    """
    H, W = work.shape
    if ink.shape[0] <= INK_FILL:
        return [], np.zeros((H, W), bool)
    pf = cv2.GaussianBlur(ink[INK_FILL].astype(np.float32), (0, 0), 1.0)
    m = ((pf > thresh) | _texture_mask(work, ink[INK_FILL])).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    small = np.nonzero(st[:, cv2.CC_STAT_AREA] < min_area)[0]
    m[np.isin(lab, small[small > 0])] = 0
    # small holes (a line crossing the band, noise) are filled
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    holes = np.nonzero(st[:, cv2.CC_STAT_AREA] < max_hole)[0]
    m[np.isin(lab, holes)] = 1

    fills = []
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        x0, y0 = max(x - 4, 0), max(y - 4, 0)
        comp = (lab[y0:y + h + 4, x0:x + w + 4] == i).astype(np.uint8)
        solid = float(work[y0:y + h + 4, x0:x + w + 4][comp > 0].mean()) < 100
        band = _band_polygon(comp)
        if band is not None and not band.is_empty:
            for poly in getattr(band, "geoms", [band]):
                if poly.geom_type != "Polygon" or poly.area < min_area / 2:
                    continue
                ext = np.array(poly.exterior.coords)[:-1] + [x0, y0]
                holes = [np.array(r.coords)[:-1] + [x0, y0] for r in poly.interiors if r.length > 8]
                fills.append((ext, holes, solid))
            continue
        cs, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is None:
            continue
        hier = hier[0]
        for k, c in enumerate(cs):
            if hier[k][3] != -1:
                continue
            ext = cv2.approxPolyDP(c, 1.8, True).reshape(-1, 2).astype(np.float64) + [x0, y0]
            if len(ext) < 3:
                continue
            holes, j = [], hier[k][2]
            while j != -1:
                hh = cv2.approxPolyDP(cs[j], 1.8, True).reshape(-1, 2).astype(np.float64) + [x0, y0]
                if len(hh) >= 3 and cv2.contourArea(hh.astype(np.float32)) >= 4:
                    holes.append(hh)
                j = hier[j][0]
            fills.append((ext, holes, solid))
    return fills, fills_mask(fills, (H, W))


def fills_mask(fills, shape) -> np.ndarray:
    """The fills rasterised: True inside an outline and outside its holes."""
    m = np.zeros(shape, np.uint8)
    for ext, holes, _ in fills:
        cv2.fillPoly(m, [np.round(ext).astype(np.int32)], 1)
        for hh in holes:
            cv2.fillPoly(m, [np.round(hh).astype(np.int32)], 0)
    return m > 0


def split_fill_prims(prims, mask: np.ndarray, inside: float = 0.6, short: float = 14.0):
    """(kept, removed): strokes lying mostly inside fill areas are tracing noise, and so
    are short ones partly inside. A kept stroke along a fill's edge loses its dashes:
    gaps read there are the hatching's texture, not a linetype."""
    from archivectorizer.vec_core import prim_length, prim_sample

    if not mask.any():
        return list(prims), []
    H, W = mask.shape
    near = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    # lines on a fill's boundary are its outline, not noise inside it
    mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    kept, removed = [], []
    for p in prims:
        S = np.round(prim_sample(p, 1.0)).astype(int)
        S[:, 0] = np.clip(S[:, 0], 0, W - 1)
        S[:, 1] = np.clip(S[:, 1], 0, H - 1)
        fin = float(mask[S[:, 1], S[:, 0]].mean())
        if fin >= inside or (fin >= 0.35 and prim_length(p) < short):
            removed.append(p)
            continue
        if p.dash and float(near[S[:, 1], S[:, 0]].mean()) >= 0.8:
            p = p.copy()
            p.dash, p.dash_px = 0, (0.0, 0.0)
        kept.append(p)
    return kept, removed


def ladder_fills(prims, fills, max_gap: float = 10.0, min_rungs: int = 3, end_tol: float = 1.8):
    """Thin hatched layers the network traced as rungs: short strokes spanning two
    parallel lines a few px apart. The strip between the lines becomes a fill and the
    rungs are dropped. Returns (prims, fills)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from archivectorizer.vec_core import prim_length

    lines = [i for i, p in enumerate(prims) if p.kind == "line" and not p.dash and prim_length(p) >= 30]
    short = [i for i, p in enumerate(prims) if p.kind == "line" and not p.dash and 2.0 <= prim_length(p) <= max_gap + 2]
    if len(lines) < 2 or len(short) < min_rungs:
        return prims, fills
    SG = np.array([prims[i].g for i in short])
    drop, new = set(), []
    for ai, a in enumerate(lines):
        ga = prims[a].g
        u = ga[2:4] - ga[0:2]
        La = float(np.linalg.norm(u))
        u /= La
        n = np.array([-u[1], u[0]])
        for b in lines[ai + 1:]:
            gb = prims[b].g
            v = gb[2:4] - gb[0:2]
            if abs(float(u @ v)) / float(np.linalg.norm(v)) < math.cos(math.radians(3)):
                continue
            off = float((gb[0:2] - ga[0:2]) @ n)
            if not 3.0 <= abs(off) <= max_gap:
                continue
            tb = sorted((float((gb[0:2] - ga[0:2]) @ u), float((gb[2:4] - ga[0:2]) @ u)))
            t0, t1 = max(0.0, tb[0]), min(La, tb[1])
            if t1 - t0 < 20:
                continue
            # rungs: one end on each line, inside the overlap
            e0, e1 = SG[:, 0:2] - ga[0:2], SG[:, 2:4] - ga[0:2]
            d0, d1 = e0 @ n, e1 @ n
            s0, s1 = e0 @ u, e1 @ u
            on = (((np.abs(d0) <= end_tol) & (np.abs(d1 - off) <= end_tol)) |
                  ((np.abs(d1) <= end_tol) & (np.abs(d0 - off) <= end_tol)))
            on &= (np.minimum(s0, s1) >= t0 - 2) & (np.maximum(s0, s1) <= t1 + 2)
            if on.sum() < min_rungs:
                continue
            drop |= {short[k] for k in np.nonzero(on)[0]}
            p0, p1 = ga[0:2] + u * t0, ga[0:2] + u * t1
            new.append(Polygon([p0, p1, p1 + n * off, p0 + n * off]))
    if not new:
        return prims, fills
    have = unary_union([Polygon(e, [h for h in hs]).buffer(0) for e, hs, _ in fills]) if fills else None
    out = list(fills)
    for poly in new:
        if have is not None:
            poly = poly.difference(have)
        for q in getattr(poly, "geoms", [poly]):
            if q.geom_type == "Polygon" and q.area >= 20:
                out.append((np.array(q.exterior.coords)[:-1], [np.array(r.coords)[:-1] for r in q.interiors], False))
    return [p for i, p in enumerate(prims) if i not in drop], out


def solid_band_fills(plain: np.ndarray, prims, fills, f: float):
    """Narrow solid dark bands (a roof edge drawn as one thick black band) rebuilt as
    clean strips. At web resolutions the network wavers between line and fill along
    such a band, so the trace gives its two edges plus patchy fill chunks. The image
    knows better: dark ink much wider than the drawing's strokes, long and with no
    paper inside, becomes one strip fill (_band_polygon); fill chunks the strip
    covers are dropped, and strokes inside it go the way of any fill interior.
    Only for enlarged drawings (f >= 2), where strokes are thin and solid ink wider
    than ~2 strokes cannot be a pen width. Returns (prims, fills)."""
    if f < 1.99:
        return prims, fills
    H, W = plain.shape
    ink = (plain < ink_threshold(plain)).astype(np.uint8)
    half = max(2.0, 1.05 * f)  # strokes run ~f px wide (dt ~f/2); a band's core lies past this
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    core = (dt >= half).astype(np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if not core.any():
        return prims, fills
    core[fills_mask(fills, (H, W))] = 0  # areas the fill pass already owns
    n, lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    min_area = 24.0 * half * half  # long enough to be a band, not a tick or a blob
    new = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < min_area:
            continue
        m = int(math.ceil(half)) + 2
        x0, y0 = max(x - m, 0), max(y - m, 0)
        x1, y1 = min(x + w + m, W), min(y + h + m, H)
        comp = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        # the full band: its core grown back out, kept on ink
        sub_ink = ink[y0:y1, x0:x1]
        for _ in range(m):
            comp = cv2.dilate(comp, np.ones((3, 3), np.uint8)) & sub_ink
        # solid black only: grey double lines whose gap scans dark must stay lines
        if float(np.median(plain[y0:y1, x0:x1][comp > 0])) >= 100.0:
            continue
        band = _band_polygon(comp)
        if band is None or band.is_empty:
            continue
        for poly in getattr(band, "geoms", [band]):
            if poly.geom_type != "Polygon" or poly.area < min_area:
                continue
            ext = np.array(poly.exterior.coords)[:-1] + [x0, y0]
            holes = [np.array(r.coords)[:-1] + [x0, y0] for r in poly.interiors if r.length > 8]
            new.append((ext, holes, True))
    if not new:
        return prims, fills
    bm = fills_mask(new, (H, W))
    kept = []
    for fl in fills:  # patchy chunks the strip covers were its pieces
        fm = fills_mask([fl], (H, W))
        a = float(fm.sum())
        if a and float((fm & bm).sum()) / a >= 0.7:
            continue
        kept.append(fl)
    prims, _ = split_fill_prims(prims, bm)
    return prims, kept + new


def wash_fills(plain: np.ndarray, taken: np.ndarray, min_area: float = 1500.0, lo: float = 150.0,
               pad: float = 14.0):
    """Pale grey tone washes read from the image: poche behind the cut, slab bands and
    glazing tints drawn as a flat light grey. Too light for the network's fill class
    and for _texture_mask, but clearly darker than paper, wide, and with no paper
    showing through (what shows paper inside is texture: seats, hatching, strokes).
    taken: areas already explained (fills, hatch objects, entourage tones), left out.
    Returns [(polygon (n,2), holes, grey)] in working px."""
    paper = float(np.percentile(plain, 90))
    hi = paper - pad
    if hi <= lo:
        return []
    sm = cv2.GaussianBlur(plain.astype(np.float32), (0, 0), 2.0)
    m = ((sm >= lo) & (sm <= hi)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    m[taken] = 0
    out = []
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < min_area:
            continue
        x, y, w, h = st[i, :4]
        comp = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        vals = plain[y:y + h, x:x + w][comp > 0]
        # a wash tolerates some paper inside: thin white step and seat lines ride on the
        # grey and blur into the mask; hatching and grass run near half paper and stay out
        if float((vals >= paper - 8).mean()) > 0.22:
            continue
        grey = int(np.median(vals))
        cs, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is None:
            continue
        hier = hier[0]
        for k, c in enumerate(cs):
            if hier[k][3] != -1 or cv2.contourArea(c) < min_area:
                continue
            poly = cv2.approxPolyDP(c, 2.0, True)[:, 0, :].astype(np.float64) + [x, y]
            if len(poly) < 3:
                continue
            holes, j = [], hier[k][2]
            while j != -1:
                hh = cv2.approxPolyDP(cs[j], 2.0, True)[:, 0, :].astype(np.float64) + [x, y]
                if len(hh) >= 3 and cv2.contourArea(hh.astype(np.float32)) >= 25:
                    holes.append(hh)
                j = hier[j][0]
            out.append((poly, holes, grey))
    return out


def washes_mask(washes, shape) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for poly, holes, _ in washes:
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
        for hh in holes:
            cv2.fillPoly(m, [np.round(hh).astype(np.int32)], 0)
    return m > 0


def sample_tones(prims, plain: np.ndarray, min_grey_share: float = 0.06) -> dict:
    """Gives each primitive the ink tone the image draws it with (Prim.tone).

    Drawings use grey pens for background, beyond-the-cut lines and entourage; the
    network traces those strokes like any other, and pen weight alone cannot carry
    the difference. The image's darkest ink is the drawing's black; strokes clearly
    lighter keep their grey (TONE_GREY / TONE_LIGHT, DXF colour 8 / 9, ByLayer when
    black). A drawing whose strokes are all about equally dark (plain scans) stays
    all black, so compression noise cannot grey out faint lines.

    Returns {tone: measured grey 0-255} for the grey and light bins, the drawing's
    own palette: a sheet drawn almost white (stroke median 208) must not come back
    at the fixed mid-greys, which double its visual weight."""
    from archivectorizer.vec_core import TONE_GREY, TONE_LIGHT, prim_length, prim_sample

    prims = list(prims)
    if not prims:
        return {}
    H, W = plain.shape
    # a sample half a pixel off a thin stroke still reads its ink, not the paper
    dark = cv2.erode(plain, np.ones((3, 3), np.uint8))
    paper = float(np.percentile(plain, 90))
    ink = plain[plain < ink_threshold(plain)]
    if ink.size < 64:
        return {}
    black = float(np.percentile(ink, 2))
    span = max(paper - black, 1.0)
    greys = np.empty(len(prims))
    lens = np.empty(len(prims))
    for i, p in enumerate(prims):
        S = np.round(prim_sample(p, 2.0)).astype(int)
        v = dark[np.clip(S[:, 1], 0, H - 1), np.clip(S[:, 0], 0, W - 1)]
        # the darker third of the samples: crossings sit on other strokes and dash
        # gaps on paper, but a stroke's own ink is its darkest run
        greys[i] = float(np.percentile(v, 30))
        lens[i] = max(prim_length(p), 1.0)
    t = np.clip((greys - black) / span, 0.0, 1.0)
    tone = np.where(t < 0.32, 0, np.where(t < 0.62, TONE_GREY, TONE_LIGHT))
    if float(lens[tone > 0].sum()) / float(lens.sum()) < min_grey_share:
        return {}
    for p, tn in zip(prims, tone):
        p.tone = int(tn)
    return {int(tn): int(np.median(greys[tone == tn]))
            for tn in (TONE_GREY, TONE_LIGHT) if np.any(tone == tn)}


def _snap_ring(V: np.ndarray, LP: np.ndarray, LU: np.ndarray, LL: np.ndarray, dist: float,
               ang: float, min_edge: float, corner_run: float, dark: np.ndarray, hole: bool,
               bridge_run: float = 24.0) -> np.ndarray:
    """One fill outline with its edges moved onto the traced lines they run along
    (LP points, LU unit directions, LL lengths). A line is taken only if the image is
    inked just on its fill side (`dark`), so an outline that spread past a gap does
    not snap to the next line out. Edges on one line merge into one, short kinks
    between two snapped edges become a clean corner; unsnapped edges stay."""
    n = len(V)
    H, W = dark.shape
    area2 = float(np.sum(V[:, 0] * np.roll(V[:, 1], -1) - np.roll(V[:, 0], -1) * V[:, 1]))
    side = (1.0 if area2 > 0 else -1.0) * (-1.0 if hole else 1.0)

    def inked(li, t0, t1, nrm):
        t = np.arange(t0 + 2.0, t1 - 1.0, 1.0)
        if len(t) < 2:
            return False
        P = LP[li] + LU[li] * t[:, None]
        P = np.concatenate([P + nrm * 1.5, P + nrm * 2.5])
        xi = np.clip(np.round(P[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(P[:, 1]).astype(int), 0, H - 1)
        return float(dark[yi, xi].mean()) >= 0.5

    E0, E1 = V, np.roll(V, -1, axis=0)
    D = E1 - E0
    Ls = np.linalg.norm(D, axis=1)
    sin_tol = math.sin(math.radians(ang))
    line_of = np.full(n, -1)
    for i in range(n):
        if Ls[i] < min_edge:
            continue
        d = D[i] / Ls[i]
        m = 0.5 * (E0[i] + E1[i])
        ok = np.abs(d[0] * LU[:, 1] - d[1] * LU[:, 0]) <= sin_tol
        if not ok.any():
            continue
        r = m - LP
        off = np.abs(LU[:, 0] * r[:, 1] - LU[:, 1] * r[:, 0])
        ta = np.einsum("ij,ij->i", E0[i] - LP, LU)
        tb = np.einsum("ij,ij->i", E1[i] - LP, LU)
        ov = np.minimum(np.maximum(ta, tb), LL + 2) - np.maximum(np.minimum(ta, tb), -2)
        ok &= (off <= dist) & (ov >= 0.5 * Ls[i])
        nrm = side * np.array([-d[1], d[0]])
        for li in np.nonzero(ok)[0][np.argsort(off[ok])]:
            u = LU[li] if float(LU[li] @ d) > 0 else -LU[li]
            if inked(li, float(min(ta[li], tb[li])), float(max(ta[li], tb[li])), nrm):
                line_of[i] = int(li)
                break
    if (line_of < 0).all():
        return V

    def same(a, b):
        if a < 0 or b < 0:
            return False
        if a == b:
            return True
        c = abs(LU[a, 0] * LU[b, 1] - LU[a, 1] * LU[b, 0])
        r = LP[b] - LP[a]
        return c <= sin_tol and abs(LU[a, 0] * r[1] - LU[a, 1] * r[0]) <= 1.0

    # walk from a snapped edge; runs of edges become segments with one support line
    s0 = int(np.nonzero(line_of >= 0)[0][0])
    order = [(s0 + k) % n for k in range(n)]
    segs = []  # [line or -1, [edge ids]]
    for i in order:
        li = int(line_of[i])
        if segs and li >= 0 and same(segs[-1][0], li):
            segs[-1][1].append(i)
            continue
        if segs and li < 0 and segs[-1][0] < 0 and len(segs) >= 2:
            segs[-1][1].append(i)
            continue
        segs.append([li, [i]])
    # an unsnapped bump between two edges on one line is absorbed: the line goes on
    k = 1
    while k < len(segs) - 1:
        a, mid, b = segs[k - 1], segs[k], segs[k + 1]
        if mid[0] < 0 and Ls[mid[1]].sum() <= bridge_run and same(a[0], b[0]):
            a[1] += mid[1] + b[1]
            del segs[k:k + 2]
            continue
        k += 1
    if len(segs) > 1 and same(segs[-1][0], segs[0][0]):
        segs[0][1] = segs[-1][1] + segs[0][1]
        segs.pop()

    def proj(p, li):
        return LP[li] + LU[li] * float((p - LP[li]) @ LU[li])

    def cross_pt(a, b, near):
        u, v = LU[a], LU[b]
        den = u[0] * v[1] - u[1] * v[0]
        if abs(den) < math.sin(math.radians(20)):
            return None
        r = LP[b] - LP[a]
        t = (r[0] * v[1] - r[1] * v[0]) / den
        X = LP[a] + u * t
        return X if np.linalg.norm(X - near) <= 3 * dist + 5 else None

    out = []
    m = len(segs)
    for k in range(m):
        cur, nxt = segs[k], segs[(k + 1) % m]
        a, b = cur[0], nxt[0]
        if a < 0:
            # unsnapped run: its own inner vertices stay
            out.extend(E1[i] for i in cur[1][:-1])
        v = E1[cur[1][-1]]
        if a >= 0 and b >= 0:
            X = cross_pt(a, b, v)
            out.extend([X] if X is not None else [proj(v, a), proj(v, b)])
        elif a >= 0:
            # a short kink after a snapped edge, before the next snapped one: one corner
            nn = segs[(k + 2) % m][0] if m > 2 else -1
            if b < 0 and nn >= 0 and Ls[nxt[1]].sum() <= corner_run:
                X = cross_pt(a, nn, v)
                if X is not None:
                    out.append(X)
                    nxt[0] = -2  # consumed: the next pass adds nothing for it
                    continue
            out.append(proj(v, a))
        elif a == -2:
            continue
        elif b >= 0:
            out.append(proj(v, b))
        else:
            out.append(v)
    out = [p for p in out if p is not None]
    R = [out[0]] if out else []
    for p in out[1:]:
        if np.linalg.norm(p - R[-1]) > 0.3:
            R.append(p)
    if len(R) > 2 and np.linalg.norm(R[0] - R[-1]) <= 0.3:
        R.pop()
    return np.array(R) if len(R) >= 3 else V


def snap_fill_edges(fills, prims, work: np.ndarray, dist: float = 6.5, ang: float = 6.0,
                    min_edge: float = 6.0, corner_run: float = 10.0):
    """Fill outlines onto the drawing's lines: an edge of a fill that runs along a traced
    line within `dist` px takes that line, so the hatch meets its boundary lines exactly,
    as a CAD hatch would. Outlines that would turn invalid, lose much of their area or
    grow past the snap distance keep their traced shape."""
    from shapely.geometry import Polygon
    from archivectorizer.vec_core import prim_length

    L = [p for p in prims if p.kind == "line" and prim_length(p) >= 8]
    if not L or not fills:
        return list(fills)
    G = np.array([p.g for p in L], np.float64)
    LP = G[:, 0:2]
    LL = np.linalg.norm(G[:, 2:4] - G[:, 0:2], axis=1)
    LU = (G[:, 2:4] - G[:, 0:2]) / LL[:, None]
    dark = work < float(np.percentile(work, 90)) - 25
    out = []
    for ext, holes, solid in fills:
        e2 = _snap_ring(np.asarray(ext, np.float64), LP, LU, LL, dist, ang, min_edge, corner_run, dark, False)
        h2 = [_snap_ring(np.asarray(h, np.float64), LP, LU, LL, dist, ang, min_edge, corner_run, dark, True)
              for h in holes]
        try:
            P0, P1 = Polygon(ext, holes), Polygon(e2, h2)
            # fills traced from a blurred mask come out too wide, so snapping may trim
            # them; it must not grow them past the snap distance
            good = (P1.is_valid and P1.area >= 0.6 * P0.area
                    and P1.difference(P0.buffer(dist + 1.5)).area <= 0.02 * P0.area + 5)
        except Exception:
            good = False
        out.append((e2, h2, solid) if good else (ext, holes, solid))
    return out


def fill_outline_prims(fills, prims, near: float = 2.5, min_run: float = 4.0):
    """Edges of fill areas no traced line runs along (the band's edge line was lost
    under the hatching), as thin polylines, so every fill has a closed outline."""
    from scipy.spatial import cKDTree
    from archivectorizer.vec_core import THIN, Prim, prim_sample

    if not len(fills):
        return []
    S = [prim_sample(p, 1.0) for p in prims]
    tree = cKDTree(np.vstack(S)) if S else None
    out = []
    for ext, holes, _ in fills:
        for ring in [ext] + list(holes):
            loop = np.vstack([ring, ring[:1]]).astype(np.float64)
            pts = prim_sample(Prim("poly", THIN, loop), 1.0)
            cov = np.zeros(len(pts), bool) if tree is None else tree.query(pts)[0] <= near
            if cov.all():
                continue
            if not cov.any():
                out.append(Prim("poly", THIN, loop))
                continue
            k = int(np.argmax(cov))  # start the walk on a covered point, so runs do not wrap
            pts, cov = np.roll(pts, -k, axis=0), np.roll(cov, -k)
            i = 0
            while i < len(pts):
                if cov[i]:
                    i += 1
                    continue
                j = i
                while j < len(pts) and not cov[j]:
                    j += 1
                seg = pts[max(i - 1, 0):min(j + 1, len(pts))]
                if len(seg) - 1 >= min_run:
                    q = cv2.approxPolyDP(seg.astype(np.float32).reshape(-1, 1, 2), 0.7, False).reshape(-1, 2)
                    out.append(Prim("line", THIN, np.r_[q[0], q[-1]].astype(np.float64)) if len(q) == 2
                               else Prim("poly", THIN, q.astype(np.float64)))
                i = j
    return out


def draw_fills(canvas: np.ndarray, fills, alpha: float = 1.0) -> None:
    for ext, holes, solid in fills:
        m = np.zeros(canvas.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.round(ext).astype(np.int32)], 1)
        for h in holes:
            cv2.fillPoly(m, [np.round(h).astype(np.int32)], 0)
        col = np.array((70, 70, 70) if solid else (205, 190, 190), np.float32)
        canvas[m > 0] = (canvas[m > 0] * (1 - alpha) + col * alpha).astype(np.uint8)


def raster_check(gray: np.ndarray, prims, regions, tol: float = 2.0, fill_mask: Optional[np.ndarray] = None):
    """How well the vectors cover the drawing's ink (text and fill areas left out)."""
    H, W = gray.shape
    ink = gray < ink_threshold(gray)
    excl = np.zeros((H, W), np.uint8) if fill_mask is None else fill_mask.astype(np.uint8)
    for polys in regions.values():
        for p in polys:
            cv2.fillPoly(excl, [np.round(p).astype(np.int32)], 1)
    excl = cv2.dilate(excl, np.ones((5, 5), np.uint8)) > 0
    ink &= ~excl
    pred = np.zeros((H, W, 3), np.uint8)
    draw_prims(pred, prims, color=(255, 255, 255))
    pm = (pred[:, :, 0] > 100) & ~excl
    if not ink.any() or not pm.any():
        return {"precision": 0.0, "recall": 0.0}, np.full((H, W, 3), 255, np.uint8)
    d_ink = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)
    d_pred = cv2.distanceTransform((~pm).astype(np.uint8), cv2.DIST_L2, 3)
    prec = float((d_ink[pm] <= tol).mean())
    # recall over stroke centres, so thick strokes are not penalised for their width
    from skimage.morphology import skeletonize

    sk = skeletonize(ink)
    rec = float((d_pred[sk] <= tol + 1).mean()) if sk.any() else 0.0
    diff = np.full((H, W, 3), 255, np.uint8)
    diff[ink & (d_pred <= tol + 1)] = (40, 175, 40)
    diff[ink & (d_pred > tol + 1)] = (220, 90, 20)
    diff[pm & (d_ink > tol)] = (30, 30, 230)
    diff[excl & (gray < ink_threshold(gray))] = (200, 200, 200)
    return {"precision": prec, "recall": rec}, diff


def draw_tones(canvas: np.ndarray, tones) -> None:
    """Entourage grey shading (polygon, grey) filled under the strokes."""
    for poly, grey in tones or ():
        P = np.round(np.asarray(poly)).astype(np.int32)
        if len(P) >= 3:
            cv2.fillPoly(canvas, [P], (int(grey),) * 3)


def draw_washes(canvas: np.ndarray, washes) -> None:
    """Grey tone washes (polygon, holes, grey) filled under everything else."""
    for poly, holes, grey in washes or ():
        P = np.round(np.asarray(poly)).astype(np.int32)
        if len(P) < 3:
            continue
        cv2.fillPoly(canvas, [P], (int(grey),) * 3)
        for hh in holes:
            Q = np.round(np.asarray(hh)).astype(np.int32)
            if len(Q) >= 3:
                cv2.fillPoly(canvas, [Q], (255, 255, 255))


def make_comparison(gray, prims, boxes, path: str, max_side: int = 3600, fills=(), tones=(),
                    washes=(), tone_rgb=None) -> None:
    """Input | vectors as plotted (pen widths, DXF text, fills, tones) | vectors in red
    over the faded input, at the working resolution, for checking a result by eye."""
    from archivectorizer.vec_core import MEDIUM, THIN

    H, W = gray.shape
    k = max(1, round(W / 1000))
    a = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    v = np.full_like(a, 255)
    draw_washes(v, washes)
    draw_fills(v, fills)
    draw_tones(v, tones)
    from archivectorizer.vec_core import TONE_BGR

    for tn in (2, 1, 0):  # light under dark, as a plotter would layer pens
        sel = [p for p in prims if p.tone == tn]
        if sel:
            col = TONE_BGR[tn]
            if tn and tone_rgb and tn in tone_rgb:
                # the sheet's own grey, held at 175 so hairlines survive the downscale
                col = (min(int(tone_rgb[tn]), 175),) * 3
            draw_prims(v, sel, thickness={THICK: 2 * k + 1, MEDIUM: k + 1, THIN: k}, color=col)
    for b in boxes:  # the DXF strings, drawn where the DXF places them
        if not b.text:
            continue
        h = b.height * 0.62  # cap height, as in vec_text.dxf_texts
        L = float(np.linalg.norm(b.poly[1] - b.poly[0]))
        th_px = max(1, k)
        fs = h / 22.0
        tw = cv2.getTextSize(b.text, cv2.FONT_HERSHEY_SIMPLEX, fs, th_px)[0][0]
        fs *= min(1.0, L / max(tw, 1))
        yb = int(h * 1.4) + 2
        patch = np.full((yb + int(h * 0.6) + 4, int(L) + 8), 255, np.uint8)
        cv2.putText(patch, b.text, (2, yb), cv2.FONT_HERSHEY_SIMPLEX, fs, 0, th_px, cv2.LINE_AA)
        u = (b.poly[1] - b.poly[0]) / max(L, 1e-9)
        up = (b.poly[0] - b.poly[3]) / max(b.height, 1e-9)
        base = b.poly[3] + up * b.height * 0.18
        src = np.float32([[2, yb], [2 + L, yb], [2, yb - h]])
        dst = np.float32([base, base + u * L, base + up * h])
        warped = cv2.warpAffine(patch, cv2.getAffineTransform(src, dst), (W, H), flags=cv2.INTER_LINEAR,
                                borderValue=255)
        v = np.minimum(v, warped[:, :, None])
    o = (255 - (255 - a.astype(np.float32)) * 0.35).astype(np.uint8)
    draw_fills(o, fills, 0.5)
    draw_prims(o, prims, thickness={THICK: k, MEDIUM: k, THIN: k}, color=(0, 0, 230))
    sep = np.full((H, max(4, W // 200), 3), 160, np.uint8)
    grid = np.hstack([a, sep, v, sep, o])
    f = min(1.0, max_side / grid.shape[1])
    if f < 1.0:
        grid = cv2.resize(grid, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, grid)


def make_preview(gray, center, ends, ink, prims, regions, diff, path: str, max_side: int = 2400,
                 text_prims=(), fills=(), tones=(), washes=()) -> None:
    H, W = gray.shape
    a = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if center is not None:
        m = INK_PALETTE[ink.argmax(0)].copy()
        cm = center > 0.35
        m[cm] = (m[cm] * 0.3 + np.array([0, 0, 255]) * 0.7).astype(np.uint8)
        m[ends > 0.3] = (255, 0, 255)
    else:
        m = np.full_like(a, 255)
    v = np.full_like(a, 255)
    draw_washes(v, washes)
    draw_fills(v, fills)
    draw_tones(v, tones)
    for p in regions.get("text", []):
        cv2.polylines(v, [np.round(p).astype(np.int32)], True, (120, 120, 255), 1, cv2.LINE_AA)
    draw_prims(v, text_prims, color=(185, 185, 185))
    draw_prims(v, prims, thickness={0: max(2, W // 700), 1: 1, 2: 1})
    grid = np.vstack([np.hstack([a, m]), np.hstack([v, diff])])
    f = min(1.0, max_side / max(grid.shape[:2]))
    if f < 1.0:
        grid = cv2.resize(grid, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, grid)


# ----------------------------------------------------------------------------
# Pipelines
# ----------------------------------------------------------------------------


def run_raster(gray: np.ndarray, name: str, out_dir: str, model, device, a, px_per_mm: Optional[float]) -> None:
    t0 = time.time()
    f = estimate_resize(gray) if a.resize == "auto" else float(a.resize)
    plain = gray if abs(f - 1.0) < 1e-3 else cv2.resize(gray, None, fx=f, fy=f,
                                                          interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    # the network and the tracing see the prepared image (super-resolved or denoised);
    # fills, the coverage check and the previews keep the plain enlargement of the input
    from archivectorizer.vec_pre import prepare_image

    work, pre = (plain, "cubic") if a.pre == "cubic" else prepare_image(gray, f, a.pre, device)
    center, ends, ink, junc = predict_maps(model, work, device, a.tile, a.overlap, a.batch)
    if getattr(a, "fill_model", None) is not None:
        # fill areas from a second network (one that tells hatching from dense line art),
        # the line classes of the main one scaled to make up the rest
        _, _, ink2, _ = predict_maps(a.fill_model, work, device, a.tile, a.overlap, a.batch)
        rest = np.maximum(1.0 - ink[INK_FILL], 1e-6)
        ink = ink * ((1.0 - ink2[INK_FILL]) / rest)[None]
        ink[INK_FILL] = ink2[INK_FILL]
    t1 = time.time()
    cfg = ExtractConfig(center_thresh=a.center_thresh).chain_for(f)
    prims = extract_primitives(center, ends, ink, cfg, image=work, junc=junc)
    t2 = time.time()
    H = work.shape[0]
    boxes, text_prims = [], []
    if not a.no_text:
        from archivectorizer.vec_text import detect_text, split_text_prims

        # on the original image: the detector scales internally, and enlarged
        # symbols read as words more easily
        boxes = detect_text(gray, langs=a.text_langs.split(","), gpu=device.type == "cuda",
                            window=a.text_window, min_conf=a.text_min_conf)
        for b in boxes:
            b.poly = b.poly * f
        prims, text_prims = split_text_prims(prims, boxes, H, work.shape[1])
    t_text = time.time()
    sym_groups, sym_vis, sym_tone_vis = [], [], []
    if getattr(a, "symbols", True):
        # repeated elements (seats, feet, fixtures): found by template matching
        # (vec_symbol), one representative traced freehand, written as a block with
        # an insert per copy, so fixing the block once fixes every copy
        try:
            from archivectorizer.vec_entourage import Box, inside_share
            from archivectorizer.vec_entourage import trace as ent_trace
            from archivectorizer.vec_symbol import claim, find_symbol_groups, instance_prims, instance_tones

            sym_groups = find_symbol_groups(gray, exclude=[b.poly / f for b in boxes])
            for g in sym_groups:
                ps, ts, _ = ent_trace(gray, Box(*g.box, label="symbol", score=1.0), f, model, device)
                # strokes mostly outside the box are the margin's architecture: they
                # differ between the copies and must not repeat with the block
                bw = (g.box[0] * f - 2, g.box[1] * f - 2, g.box[2] * f + 2, g.box[3] * f + 2)
                g.prims = [p for p in ps if inside_share(p, bw) >= 0.5]
                g.tones = ts
            prims = claim(prims, sym_groups, f, plain < ink_threshold(plain))
            sym_groups = [g for g in sym_groups if g.places and g.prims]
            sym_vis = [q for g in sym_groups for q in instance_prims(g, f)]
            sym_tone_vis = [t for g in sym_groups for t in instance_tones(g, f)]
        except Exception as e:
            print(f"   symbol pass skipped ({type(e).__name__}: {e})")
            sym_groups, sym_vis, sym_tone_vis = [], [], []
    ent_prims, tones, ent_boxes = [], [], []
    if getattr(a, "entourage", False):
        # people, vehicles, chairs, trees: their own freehand pass (vec_entourage).
        # The pass needs transformers and the OWLv2 weights; without them the run
        # goes on with the main pass alone.
        try:
            from archivectorizer.vec_entourage import detect, swap_in, trace

            ent_boxes = detect(gray, device, thr=a.entourage_thr)
            if sym_groups:
                # a copy already replaced by a block insert is not entourage
                def _in_sym(b):
                    cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
                    return any(g.box[0] + dx <= cx <= g.box[2] + dx and
                               g.box[1] + dy <= cy <= g.box[3] + dy
                               for g in sym_groups for dx, dy in g.places)
                ent_boxes = [b for b in ent_boxes if not _in_sym(b)]
            ent_groups, tone_groups = [], []
            for b in ent_boxes:
                ps, ts, _ = trace(gray, b, f, model, device)
                ent_groups.append(ps)
                tone_groups.append(ts)
            bw = [(b.x0 * f, b.y0 * f, b.x1 * f, b.y1 * f) for b in ent_boxes]
            prims, ent_prims, tones = swap_in(prims, bw, ent_groups, tone_groups,
                                              ink=plain < ink_threshold(plain))
        except Exception as e:
            print(f"   entourage pass skipped ({type(e).__name__}: {e})")
            ent_prims, tones, ent_boxes = [], [], []
    if device.type == "cuda":
        # give cached blocks back after the last GPU user of this drawing, so a
        # long queue of drawings cannot creep into shared-memory spill
        torch.cuda.empty_cache()
    t_ent = time.time()
    fills, _ = fill_regions(plain, ink)
    fills = snap_fill_edges(fills, prims, plain)
    prims, fill_prims = split_fill_prims(prims, fills_mask(fills, work.shape))
    prims, fills = ladder_fills(prims, fills)
    prims, fills = solid_band_fills(plain, prims, fills, f)
    prims += fill_outline_prims(fills, prims)
    if ent_boxes or sym_groups:
        # fills of the main pass inside entourage boxes and block placements: the
        # tones and the block's own strokes stand for them
        def _in_box(ext):
            cx, cy = ext[:, 0].mean(), ext[:, 1].mean()
            if any(b.x0 * f <= cx <= b.x1 * f and b.y0 * f <= cy <= b.y1 * f for b in ent_boxes):
                return True
            return any((g.box[0] + dx) * f <= cx <= (g.box[2] + dx) * f and
                       (g.box[1] + dy) * f <= cy <= (g.box[3] + dy) * f
                       for g in sym_groups for dx, dy in g.places)
        fills = [fl for fl in fills if not _in_box(fl[0])]
    fill_mask = fills_mask(fills, work.shape)
    # stroke tones from the image (grey pens stay grey), before hatching takes
    # its lines over, so a hatch keeps the tone its lines were drawn with
    tone_rgb = sample_tones(prims + ent_prims + sym_vis, plain) or None
    hatches, hatch_vis = [], []
    if not getattr(a, "no_hatch", False):
        # hatched areas traced as loose parallel lines become hatch objects (vec_hatch)
        from archivectorizer.vec_hatch import find_hatches, hatch_prims

        n0 = len(prims)
        prims, hatches = find_hatches(prims, work.shape, f, image=plain)
        hatch_vis = hatch_prims(hatches)  # drawn back for the previews and the coverage check
        hatch_removed = n0 - len(prims)
    # pale grey washes (poche, slab bands) the fill class is too strict for; areas
    # already explained by fills, hatch objects or entourage tones are left out
    taken = fill_mask.astype(np.uint8)
    for hh in hatches:
        cv2.fillPoly(taken, [np.round(hh.ext).astype(np.int32)], 1)
    for poly, _g in list(tones) + sym_tone_vis:
        cv2.fillPoly(taken, [np.round(np.asarray(poly)).astype(np.int32)], 1)
    washes = wash_fills(plain, taken > 0)
    wash_mask = washes_mask(washes, work.shape)
    t3 = time.time()
    regions = {"text": [b.poly for b in boxes]}
    if px_per_mm:
        units, insunits = 1.0 / (px_per_mm * f) * a.scale, 4
    else:
        units, insunits = 1.0 / f, 0
    base = os.path.join(out_dir, name)
    from archivectorizer.vec_text import dxf_texts

    sym_export = [(g.name, g.prims, g.tones,
                   (g.box[0] * f, g.box[1] * f, g.box[2] * f, g.box[3] * f),
                   [(dx * f, dy * f) for dx, dy in g.places]) for g in sym_groups]
    vis_tones = list(tones) + sym_tone_vis
    export_dxf(base + ".dxf", prims, H, units_per_px=units, insunits=insunits, regions=regions,
               texts=dxf_texts(boxes), text_prims=text_prims if a.keep_text_lines else (),
               fills=fills, fill_spacing_px=4.0 * f, entourage=ent_prims, tones=tones, hatches=hatches,
               washes=washes, tone_rgb=tone_rgb, symbols=sym_export)
    export_svg(base + ".svg", prims + ent_prims + hatch_vis + sym_vis, work.shape[1], work.shape[0], fills=fills,
               tones=vis_tones, washes=washes, tone_rgb=tone_rgb)
    met, diff = raster_check(plain, prims + ent_prims + hatch_vis + sym_vis, regions,
                             fill_mask=fill_mask | wash_mask)
    make_preview(plain, center, ends, ink, prims + ent_prims + hatch_vis + sym_vis, regions, diff,
                 base + "_preview.png", text_prims=text_prims, fills=fills, tones=vis_tones, washes=washes)
    make_comparison(plain, prims + ent_prims + hatch_vis + sym_vis, boxes, base + "_compare.png", fills=fills,
                    tones=vis_tones, washes=washes, tone_rgb=tone_rgb)
    kinds = {k: sum(1 for p in prims if p.kind == k) for k in ("line", "arc", "circle", "poly")}
    print(f"[{name}] {work.shape[1]}x{work.shape[0]} px (resize {f:.2f}, {pre}): {kinds['line']} lines, {kinds['arc']} arcs, "
          f"{kinds['circle']} circles, {kinds['poly']} polylines, {len(fills)} fills "
          f"({len(fill_prims)} strokes inside removed); "
          + (f"{len(washes)} tone washes; " if washes else "")
          + (f"{len(sym_groups)} symbol blocks ({sum(len(g.places) for g in sym_groups)} inserts); " if sym_groups else "")
          + (f"{len(ent_boxes)} entourage objects ({len(ent_prims)} strokes, {len(tones)} tones); " if ent_boxes else "")
          + (f"{len(hatches)} hatches ({hatch_removed} traced lines replaced); " if hatches else "")
          + f"{len(boxes)} words of text "
          f"({len(text_prims)} traced strokes removed) | "
          f"ink coverage precision {met['precision']:.3f} recall {met['recall']:.3f} | "
          f"network {t1 - t0:.1f}s, extraction {t2 - t1:.1f}s, text {t_text - t2:.1f}s, "
          f"entourage {t_ent - t_text:.1f}s, cleanup {t3 - t_ent:.1f}s")
    print(f"   -> {base}.dxf, .svg, _preview.png, _compare.png  (DXF units: {'mm' if insunits == 4 else 'px'})")


def run_vector_pdf(path: str, page: int, name: str, out_dir: str, a) -> bool:
    from archivectorizer.vec_render import make_view, scene_prims, transform_drawing
    from archivectorizer.vec_sources import load_pdf

    ds = load_pdf(path, pages=[page], min_paths=a.min_vector_paths)
    if not ds:
        return False
    d = ds[0]
    import fitz

    with fitz.open(path) as doc:
        r = doc[page].rect
    Wmm, Hmm = r.width * 25.4 / 72, r.height * 25.4 / 72
    px = 4.0  # preview resolution, px per paper mm
    M = make_view((Wmm / 2, Hmm / 2), px, 0.0, False, int(Wmm * px), int(Hmm * px))
    sc = transform_drawing(d, M, int(Wmm * px), int(Hmm * px), margin=1e9)
    prims = scene_prims(sc)
    base = os.path.join(out_dir, name)
    export_dxf(base + ".dxf", prims, Hmm * px, units_per_px=a.scale / px, insunits=4, texts=sc.texts)
    export_svg(base + ".svg", prims, int(Wmm * px), int(Hmm * px))
    prev = np.full((int(Hmm * px), int(Wmm * px), 3), 255, np.uint8)
    draw_prims(prev, prims, thickness={THICK: 2, 1: 1, 2: 1})
    cv2.imwrite(base + "_preview.png", prev)
    kinds = {k: sum(1 for p in prims if p.kind == k) for k in ("line", "arc", "circle", "poly")}
    print(f"[{name}] vector PDF page: {kinds['line']} lines, {kinds['arc']} arcs, {kinds['circle']} circles, "
          f"{kinds['poly']} curves, "
          f"{len(sc.texts)} texts read directly (no network)")
    print(f"   -> {base}.dxf (mm at 1:{a.scale:g}), .svg, _preview.png")
    return True


def collect_inputs(paths: List[str]) -> List[str]:
    out = []
    for p in paths:
        if os.path.isdir(p):
            for ext in IMG_EXTS + (".pdf",):
                out += glob.glob(os.path.join(p, "*" + ext))
        else:
            out += glob.glob(p) or [p]
    return sorted(set(out))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="images, PDFs or folders")
    ap.add_argument("--ckpt", default="fill",
                    help="model name (fill, clean) or a path to your own checkpoint; "
                         "named models are downloaded once and cached")
    ap.add_argument("--out", default="output_vec")
    ap.add_argument("--dpi", type=float, default=None,
                    help="scan/render resolution; with --scale gives a DXF in real mm (PDF pages render at this dpi, default 200)")
    ap.add_argument("--scale", type=float, default=1.0, help="drawing scale denominator, e.g. 100 for 1:100")
    ap.add_argument("--resize", default="auto",
                    help="'auto' or a factor; auto shrinks scans with thick strokes and enlarges 1 px line drawings 3x (up to 1000 px) or 2x")
    ap.add_argument("--pre", default="auto", choices=("auto", "cubic", "nlm", "sr", "srgen"),
                    help="image preparation before the network: auto = learned super-resolution (srgen) when "
                         "enlarging 2.5x or more, else plain bicubic; nlm denoising erases light-grey lines")
    ap.add_argument("--entourage", action="store_true", default=True,
                    help="find people, vehicles, chairs and trees (OWLv2, local) and trace them in a freehand "
                         "pass at 4x with their grey tones (layers VEC-ENTOURAGE, VEC-ENTOURAGE-TONE); "
                         "on by default for raster inputs")
    ap.add_argument("--no-entourage", dest="entourage", action="store_false",
                    help="skip the entourage pass")
    ap.add_argument("--symbols", action="store_true", default=True,
                    help="find repeated elements (seats, feet, fixtures) and write each "
                         "as one DXF block with an insert per copy; on by default for "
                         "raster inputs")
    ap.add_argument("--no-symbols", dest="symbols", action="store_false",
                    help="skip the repeated-symbol pass")
    ap.add_argument("--entourage-thr", type=float, default=0.15, help="detector score threshold")
    ap.add_argument("--no-hatch", action="store_true",
                    help="keep hatched areas as the traced lines instead of DXF hatch objects")
    ap.add_argument("--fill-ckpt", default=None,
                    help="take fill areas (hatching, poche) from this second network instead of --ckpt")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"),
                    help="where the network runs (cpu while the GPU trains)")
    ap.add_argument("--force-raster", action="store_true", help="vectorize PDF pages from pixels even if they hold vectors")
    ap.add_argument("--min-vector-paths", type=int, default=50, help="vector paths a PDF page needs to be read as vectors")
    ap.add_argument("--center-thresh", type=float, default=0.35)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=96)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-text", action="store_true", help="skip text detection: text strokes stay as lines")
    ap.add_argument("--keep-text-lines", action="store_true",
                    help="keep the traced strokes of text on layer VEC-TEXT-LINES instead of dropping them")
    ap.add_argument("--text-langs", default="en,pl", help="EasyOCR recognizer languages for the strings")
    ap.add_argument("--text-min-conf", type=float, default=0.4,
                    help="drop detected words read with lower confidence (texture, symbols)")
    ap.add_argument("--text-window", type=int, default=1600, help="sliding window size of the text detector, px")
    return ap


def run(a) -> None:
    """Vectorize everything in ``a.inputs``; ``a`` comes from build_parser()."""
    os.makedirs(a.out, exist_ok=True)

    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    model, device = None, torch.device(dev)

    def get_model():
        nonlocal model
        if model is None:
            from archivectorizer.vec_model import load_model
            from archivectorizer.weights import resolve_checkpoint

            model = load_model(str(resolve_checkpoint(a.ckpt)), device).to(
                memory_format=torch.channels_last
            )
        return model

    a.fill_model = None
    if a.fill_ckpt:
        from archivectorizer.vec_model import load_model
        from archivectorizer.weights import resolve_checkpoint

        a.fill_model = load_model(str(resolve_checkpoint(a.fill_ckpt)), device).to(
            memory_format=torch.channels_last
        )

    for path in collect_inputs(a.inputs):
        stem = os.path.splitext(os.path.basename(path))[0]
        if path.lower().endswith(".pdf"):
            import fitz

            with fitz.open(path) as doc:
                n_pages = len(doc)
            for pg in range(n_pages):
                name = f"{stem}_p{pg + 1}" if n_pages > 1 else stem
                if not a.force_raster and run_vector_pdf(path, pg, name, a.out, a):
                    continue
                dpi = a.dpi or 200.0
                with fitz.open(path) as doc:
                    pix = doc[pg].get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
                    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()
                run_raster(to_gray(gray), name, a.out, get_model(), device, a, dpi / 25.4)
        else:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                print(f"[skip] cannot read {path}")
                continue
            run_raster(to_gray(img), stem, a.out, get_model(), device, a, a.dpi / 25.4 if a.dpi else None)


def main(argv=None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
