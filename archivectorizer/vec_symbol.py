"""Repeated symbols: one block, many inserts.

Catalog pages and furnished plans repeat one drawn element many times: tip-up
seats along a riser, chairs at tables, feet under platforms. At a few pixels a
piece the element itself is often unrecoverable, and tracing each copy separately
multiplies the damage: the architect must then fix the same spot twenty times.
CAD practice draws such an element once, as a block, and inserts it everywhere;
fixing the block fixes every copy. This module finds the copies and makes that
the output:

1. Seeds: patches of solid ink (density over 0.55 in a 7 px window), where strokes
   have merged and tracing is least trustworthy. Nearby patches join into one seed
   (a seat's back, pivot and arm are separate blobs of one symbol).
2. Matches: each seed, with a margin, is a template matched against the whole page
   (normalized cross-correlation on the ink mask). Two or more matches make a
   group; peaks are refined to sub-pixel, so inserts land exactly on the ink.
3. Groups that repeat each other's placements are merged away, best (most copies,
   largest) first.

vectorize traces one representative per group (the freehand entourage pass) and
export_dxf writes it as a BLOCK with an INSERT per placement, on layer VEC-SYMBOL.
claim() swaps the main-pass strokes out from under the placements, box by box and
never at a loss, like the entourage swap.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from archivectorizer.vec_core import Prim, prim_sample


@dataclass
class SymbolGroup:
    box: Tuple[float, float, float, float]  # representative, input px
    places: List[Tuple[float, float]]  # (dx, dy) input px, (0, 0) = representative
    score: float = 1.0
    name: str = ""
    prims: list = field(default_factory=list)  # traced representative, working px
    tones: list = field(default_factory=list)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(u, 1e-9)


def _subpixel(res: np.ndarray, x: int, y: int) -> Tuple[float, float]:
    """Peak position refined by a parabola through the three samples per axis."""
    def fit(m, c, p):
        d = m - 2.0 * c + p
        return 0.0 if abs(d) < 1e-9 else float(np.clip(0.5 * (m - p) / d, -0.5, 0.5))

    dx = fit(res[y, x - 1], res[y, x], res[y, x + 1]) if 0 < x < res.shape[1] - 1 else 0.0
    dy = fit(res[y - 1, x], res[y, x], res[y + 1, x]) if 0 < y < res.shape[0] - 1 else 0.0
    return x + dx, y + dy


def find_symbol_groups(gray: np.ndarray, ncc_thr: float = 0.75, min_matches: int = 2,
                       min_side: int = 8, max_side: int = 170, margin: int = 3,
                       max_seeds: int = 60, max_places: int = 64,
                       exclude: Sequence[np.ndarray] = ()) -> List[SymbolGroup]:
    """Groups of repeated symbols in the (original) image, by template matching.

    exclude: polygons (n, 2) in input px, detected text: words repeat too, but they
    are the text pass's to handle, not blocks."""
    from archivectorizer.pipeline import ink_threshold

    ink = (gray < ink_threshold(gray)).astype(np.float32)
    dens = cv2.boxFilter(ink, -1, (7, 7))
    core = (dens > 0.55).astype(np.uint8)
    H, W = gray.shape
    banned = np.zeros((H, W), np.uint8)
    for poly in exclude:
        cv2.fillPoly(banned, [np.round(np.asarray(poly)).astype(np.int32)], 1)
    # two granularities: raw solid patches (one folded seat in a stack), and patches
    # merged across small gaps (back, pivot and arm of one chair as a single seed)
    seeds = []
    for it in (0, 2):
        m = core if it == 0 else cv2.dilate(
            core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=it)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if max(w, h) < min_side or w > max_side or h > max_side or area < 25:
                continue
            if banned[y:y + h, x:x + w].mean() > 0.2:
                continue
            b = (x, y, x + w, y + h)
            if any(_iou(b, (sx, sy, sx + sw, sy + sh)) > 0.8 for _, sx, sy, sw, sh in seeds):
                continue
            seeds.append((area, x, y, w, h))
    seeds.sort(reverse=True)
    cands: List[SymbolGroup] = []
    for area, x, y, w, h in seeds[:max_seeds]:
        x0, y0 = max(0, x - margin), max(0, y - margin)
        x1, y1 = min(W, x + w + margin), min(H, y + h + margin)
        tpl = ink[y0:y1, x0:x1]
        if tpl.sum() < 30 or min(tpl.shape) < 4:
            continue
        res = cv2.matchTemplate(ink, tpl, cv2.TM_CCOEFF_NORMED)
        th, tw = tpl.shape
        # periodic texture (hatching, treads) matches itself a small fraction of its
        # own size away: that ink is the hatch pass's to replace, not a block's.
        # Stacked true copies (folded seats in a rack) repeat a full height apart
        # and stay outside this window.
        ry, rx = int(0.45 * th), int(0.45 * tw)
        r0, r1 = max(0, y0 - ry), min(res.shape[0], y0 + ry + 1)
        c0, c1 = max(0, x0 - rx), min(res.shape[1], x0 + rx + 1)
        near = res[r0:r1, c0:c1].copy()
        near[max(0, y0 - r0 - 2):y0 - r0 + 3, max(0, x0 - c0 - 2):x0 - c0 + 3] = -1.0
        if near.size and near.max() >= 0.72:
            continue
        peaks = []
        r = res.copy()
        while len(peaks) < max_places:
            _, mx, _, (px, py) = cv2.minMaxLoc(r)
            if mx < ncc_thr:
                break
            peaks.append((*_subpixel(res, px, py), float(mx)))
            r[max(0, py - th // 2):py + th // 2 + 1, max(0, px - tw // 2):px + tw // 2 + 1] = -1.0
        if len(peaks) < min_matches:
            continue
        # placements relative to the template's own match (the ~1.0 peak at the seed)
        sx, sy, _ = min(peaks, key=lambda p: abs(p[0] - x0) + abs(p[1] - y0))
        places = [(px - sx, py - sy) for px, py, _ in peaks]
        places = [(dx, dy) for dx, dy in places
                  if not banned[min(H - 1, max(0, int(y0 + dy + (y1 - y0) / 2))),
                                min(W - 1, max(0, int(x0 + dx + (x1 - x0) / 2)))]]
        if len(places) < min_matches:
            continue
        score = float(np.mean([s for _, _, s in peaks]))
        cands.append(SymbolGroup((x0, y0, x1, y1), places, score))
    # the same symbol seeds several groups (each copy is a seed): keep the best
    # cover of each spot, most copies and largest first
    cands.sort(key=lambda g: -len(g.places) * (g.box[2] - g.box[0]) * (g.box[3] - g.box[1]))
    taken: List[Tuple[float, float, float, float]] = []
    out: List[SymbolGroup] = []
    for g in cands:
        bx = [(g.box[0] + dx, g.box[1] + dy, g.box[2] + dx, g.box[3] + dy) for dx, dy in g.places]
        fresh = [(pl, b) for pl, b in zip(g.places, bx) if all(_iou(b, t) <= 0.3 for t in taken)]
        if len(fresh) < max(2, min_matches):
            continue
        # the representative must stay a fresh placement: shift the box onto one
        if not any(abs(dx) + abs(dy) < 1e-6 for (dx, dy), _ in fresh):
            (dx0, dy0), _ = fresh[0]
            g.box = (g.box[0] + dx0, g.box[1] + dy0, g.box[2] + dx0, g.box[3] + dy0)
            fresh = [((dx - dx0, dy - dy0), b) for (dx, dy), b in fresh]
        g.places = [pl for pl, _ in fresh]
        taken += [b for _, b in fresh]
        g.name = f"VEC-SYM-{len(out) + 1:02d}"
        out.append(g)
    return out


def move_prim(p: Prim, dx: float, dy: float) -> Prim:
    q = p.copy()
    g = np.asarray(q.g, dtype=np.float64).copy()
    if q.kind == "line":
        g[[0, 2]] += dx
        g[[1, 3]] += dy
    elif q.kind == "poly":
        g = g + np.array([dx, dy])
    else:  # arc or circle: centre first
        g[0], g[1] = g[0] + dx, g[1] + dy
    q.g = g
    q.tag = (-1, -1)
    return q


def instance_prims(g: SymbolGroup, f: float) -> List[Prim]:
    """The group's strokes repeated at every placement, for previews and coverage."""
    out = []
    for dx, dy in g.places:
        out += [move_prim(p, dx * f, dy * f) for p in g.prims]
    return out


def instance_tones(g: SymbolGroup, f: float) -> list:
    out = []
    for dx, dy in g.places:
        out += [(np.asarray(poly) + [dx * f, dy * f], grey) for poly, grey in g.tones]
    return out


def claim(main: Sequence[Prim], groups: Sequence[SymbolGroup], f: float, ink: np.ndarray,
          keep_share: float = 0.7, max_loss: float = 0.08, min_on_ink: float = 0.8) -> List[Prim]:
    """Swaps the placements in: main-pass primitives mostly inside a placement box are
    dropped, the block's insert takes their place. Never at a loss: a placement whose
    block strokes plus tones would cover clearly less of its ink than the strokes they
    replace is dropped from the group instead, and keeps the main pass. Never beside
    the ink: correlation finds near-copies too (one dimension figure for another), so a
    placement where the block's strokes do not land on drawn ink (min_on_ink of their
    points, ink widened 2 px) is dropped the same way."""
    from archivectorizer.vec_entourage import inside_share

    boxes, owner_group = [], []
    for gi, g in enumerate(groups):
        for dx, dy in g.places:
            boxes.append(((g.box[0] + dx) * f, (g.box[1] + dy) * f,
                          (g.box[2] + dx) * f, (g.box[3] + dy) * f))
            owner_group.append(gi)
    owner = np.full(len(main), -1, int)
    for i, p in enumerate(main):
        best, bi = 0.0, -1
        for j, b in enumerate(boxes):
            s = inside_share(p, b)
            if s > best:
                best, bi = s, j
        if best >= keep_share:
            owner[i] = bi
    kept = [p for i, p in enumerate(main) if owner[i] < 0]
    H, W = ink.shape
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    wide = cv2.dilate(ink.astype(np.uint8), ker) > 0

    def on_ink(prims) -> float:
        pts = [prim_sample(q, 1.0) for q in prims]
        if not pts:
            return 1.0
        P = np.round(np.vstack(pts)).astype(int)
        P = P[(P[:, 0] >= 0) & (P[:, 0] < W) & (P[:, 1] >= 0) & (P[:, 1] < H)]
        return float(wide[P[:, 1], P[:, 0]].mean()) if len(P) else 1.0

    def cover(prims, tones, x0, y0, x1, y1) -> float:
        c = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for q in prims:
            P = np.round(prim_sample(q, 1.0)).astype(int) - [x0, y0]
            P = P[(P[:, 0] >= 0) & (P[:, 0] < x1 - x0) & (P[:, 1] >= 0) & (P[:, 1] < y1 - y0)]
            c[P[:, 1], P[:, 0]] = 1
        c = cv2.dilate(c, ker)
        for poly, _ in tones:
            cv2.fillPoly(c, [np.round(np.asarray(poly) - [x0, y0]).astype(np.int32)], 1)
        B = ink[y0:y1, x0:x1]
        return float(c.astype(bool)[B].mean()) if B.any() else 1.0

    drop: dict = {}
    for j, b in enumerate(boxes):
        rem = [main[i] for i in np.nonzero(owner == j)[0]]
        g = groups[owner_group[j]]
        x0, y0 = int(max(0, b[0])), int(max(0, b[1]))
        x1, y1 = int(min(W, b[2] + 1)), int(min(H, b[3] + 1))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        k = j - sum(len(g2.places) for g2 in groups[:owner_group[j]])
        dxy = g.places[k]
        inst = [move_prim(p, dxy[0] * f, dxy[1] * f) for p in g.prims]
        tns = [(np.asarray(poly) + [dxy[0] * f, dxy[1] * f], grey) for poly, grey in g.tones]
        bad = on_ink(inst) < min_on_ink
        if not bad and rem:
            before = cover(rem, [], x0, y0, x1, y1)
            after = cover(inst, tns, x0, y0, x1, y1)
            bad = after < before - max_loss
        if bad:
            kept += rem
            drop.setdefault(owner_group[j], set()).add(k)
    for gi, ks in drop.items():
        groups[gi].places = [pl for k, pl in enumerate(groups[gi].places) if k not in ks]
    return kept
