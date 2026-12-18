"""Entourage: people, vehicles, chairs and trees in a drawing, vectorized by their own pass.

The main pass draws architecture: straight lines, squared corners, merged chains. Small
freehand objects lose their shape under those rules (a bus front loses its wipers, plate
and rounded roof). Here they are

1. found by an open-vocabulary detector run locally (OWLv2, google/owlv2-base-patch16-
   ensemble, Apache 2.0) on enlarged windows of the image;
2. cut out with a margin, enlarged 4x by super-resolution (vec_pre, srgen) and traced
   by the same network in a freehand mode: no chain merge, axis snapping, squaring or
   parallel grouping, so curves and small parts stay;
3. given their grey shading as solid fills with the grey of the image (tones).

vectorize --entourage swaps them in: main-pass primitives mostly inside a box are
replaced, architecture running through the box (floor lines, walls) stays, and
entourage strokes that repeat a kept line are dropped.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from archivectorizer.vec_core import Prim, prim_sample

PROMPTS = (
    ("person", "a drawing of a person"),
    ("vehicle", "a drawing of a car"),
    ("vehicle", "a drawing of a bus"),
    ("chair", "a drawing of a chair"),
    ("tree", "a drawing of a tree"),
)
DETECTOR = "google/owlv2-base-patch16-ensemble"
_det_cache: dict = {}


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    label: str
    score: float


def _detector(device):
    key = str(device)
    if key not in _det_cache:
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        proc = Owlv2Processor.from_pretrained(DETECTOR)
        model = Owlv2ForObjectDetection.from_pretrained(DETECTOR).to(device).eval()
        _det_cache[key] = (proc, model)
    return _det_cache[key]


def _iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    inter = ix * iy
    u = (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - inter
    return inter / max(u, 1e-9)


def detect(gray: np.ndarray, device, thr: float = 0.15, win: int = 320, max_share: float = 0.25) -> List[Box]:
    """Entourage boxes in the (original) image: windows of about win px enlarged to
    960 px, half overlap; boxes over max_share of a window are layout, not objects."""
    import torch

    proc, model = _detector(device)
    H, W = gray.shape
    win = min(win, max(H, W))
    texts = [p for _, p in PROMPTS]
    boxes: List[Box] = []
    step = max(1, win // 2)
    for y0 in range(0, max(1, H - step), step):
        for x0 in range(0, max(1, W - step), step):
            crop = gray[y0:y0 + win, x0:x0 + win]
            f = 960.0 / max(crop.shape)
            big = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
            rgb = cv2.cvtColor(big, cv2.COLOR_GRAY2RGB)
            inp = proc(text=[texts], images=rgb, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**inp)
            S = max(rgb.shape[:2])
            res = proc.post_process_grounded_object_detection(out, threshold=thr, target_sizes=[(S, S)])[0]
            for b, s, l in zip(res["boxes"].cpu().tolist(), res["scores"].cpu().tolist(), res["labels"].cpu().tolist()):
                bx = Box(b[0] / f + x0, b[1] / f + y0, b[2] / f + x0, b[3] / f + y0, PROMPTS[int(l)][0], float(s))
                if (bx.x1 - bx.x0) * (bx.y1 - bx.y0) > max_share * win * win:
                    continue
                boxes.append(bx)
    boxes.sort(key=lambda b: -b.score)
    keep: List[Box] = []
    for b in boxes:
        if all(_iou(b, k) <= 0.4 for k in keep):
            keep.append(b)
    return keep


def _freehand_cfg(f: float):
    from archivectorizer.vec_extract import ExtractConfig

    cfg = ExtractConfig()
    cfg.chain_merge = False
    cfg.square_up = False
    cfg.par_tol = 0.0
    cfg.axis_snap = 0.0
    cfg.ortho_tol = 0.0
    cfg.ortho_tol_max = 0.0
    return cfg


def _move_prim(p: Prim, s: float, ox: float, oy: float) -> Prim:
    q = p.copy()
    g = np.asarray(q.g, dtype=np.float64).copy()
    if q.kind in ("line",):
        g[[0, 2]] = g[[0, 2]] * s + ox
        g[[1, 3]] = g[[1, 3]] * s + oy
    elif q.kind == "poly":
        g = g * s + np.array([ox, oy])
    else:  # arc (cx, cy, r, t0, sweep) or circle (cx, cy, r)
        g[0], g[1], g[2] = g[0] * s + ox, g[1] * s + oy, g[2] * s
    q.g = g
    q.tag = (-1, -1)
    return q


def trace(gray: np.ndarray, box: Box, f: float, model, device, pad: float = 0.12, tile: int = 512,
          tone_lo: int = 150, tone_hi: int = 238, min_tone_px: float = 20.0):
    """Freehand primitives and grey tones of one box, in the working pixels of the main
    pass (the image enlarged f times). Returns (prims, tones [(polygon (n,2), grey)], area box)."""
    from archivectorizer.vec_extract import extract_primitives
    from archivectorizer.vec_pre import super_resolve
    from archivectorizer.pipeline import predict_maps

    H, W = gray.shape
    mx, my = pad * (box.x1 - box.x0) + 3, pad * (box.y1 - box.y0) + 3
    x0, y0 = int(max(0, np.floor(box.x0 - mx))), int(max(0, np.floor(box.y0 - my)))
    x1, y1 = int(min(W, np.ceil(box.x1 + mx))), int(min(H, np.ceil(box.y1 + my)))
    crop = np.ascontiguousarray(gray[y0:y1, x0:x1])
    big = super_resolve(crop, "srgen", device)  # 4x
    center, ends, ink, junc = predict_maps(model, big, device, tile, 96, 8)
    prims = extract_primitives(center, ends, ink, _freehand_cfg(4.0), image=big, junc=junc)
    # big pixel u (centres on integers) is crop pixel (u + 0.5) / 4 - 0.5, i.e. source
    # x0 + (u + 0.5) / 4 - 0.5, which the main pass puts at (x + 0.5) f - 0.5
    s = f / 4.0
    ox, oy = (x0 + 0.125) * f - 0.5, (y0 + 0.125) * f - 0.5
    out = [_move_prim(p, s, ox, oy) for p in prims]
    # grey shading: mid tones away from the strokes, as polygons with their mean grey
    tones = []
    sm = cv2.GaussianBlur(big, (0, 0), 1.5)
    tm = ((sm >= tone_lo) & (sm <= tone_hi)).astype(np.uint8)
    tm = cv2.morphologyEx(tm, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    tm = cv2.morphologyEx(tm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(tm)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < min_tone_px * 16:
            continue
        # areas running out of the cut-out are architecture (wall and floor bands, slabs)
        bx, by, bw_, bh_ = st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_TOP], st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if bx <= 2 or by <= 2 or bx + bw_ >= big.shape[1] - 2 or by + bh_ >= big.shape[0] - 2:
            continue
        comp = (lab == i).astype(np.uint8)
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 1.5, True)[:, 0, :].astype(np.float64)
        if len(c) < 3:
            continue
        grey = int(np.median(big[comp > 0]))
        tones.append((c * s + np.array([ox, oy]), grey))
    area = (x0 * f, y0 * f, x1 * f, y1 * f)
    return out, tones, area


def inside_share(p: Prim, box: Tuple[float, float, float, float]) -> float:
    P = prim_sample(p, 1.0)
    if len(P) == 0:
        return 0.0
    x0, y0, x1, y1 = box
    return float(((P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)).mean())


def swap_in(main: Sequence[Prim], boxes_work: Sequence[Tuple[float, float, float, float]],
            ent_groups: Sequence[List[Prim]], tone_groups: Optional[Sequence[list]] = None,
            ink: Optional[np.ndarray] = None, keep_share: float = 0.7, dup_px: float = 2.0,
            max_loss: float = 0.08) -> Tuple[List[Prim], List[Prim], list]:
    """Swaps the boxes' freehand traces in for the main pass, box by box, and never
    at a loss: main-pass primitives mostly (keep_share) inside a box are dropped and
    the box's entourage strokes take their place, but where the freehand trace plus
    its tones would cover clearly less of the box's ink than the strokes it replaces
    (max_loss of it, dense seat rows and crowds at a few px), the box is reverted and
    keeps the main-pass strokes; its tones stay, as shading under them. Entourage
    primitives that repeat a kept main-pass line within dup_px are dropped first.
    Returns (main kept, entourage strokes, tones)."""
    boxes = list(boxes_work)
    tone_groups = [list(t) for t in tone_groups] if tone_groups is not None else [[] for _ in boxes]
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
    if not any(len(g) for g in ent_groups):
        return list(main), [], [t for g in tone_groups for t in g]
    # kept lines crossing the boxes: rasterize near the boxes, drop entourage repeats
    xs = [b[0] for b in boxes] + [b[2] for b in boxes]
    ys = [b[1] for b in boxes] + [b[3] for b in boxes]
    X0, Y0 = int(max(0, min(xs) - 4)), int(max(0, min(ys) - 4))
    X1, Y1 = int(max(xs) + 5), int(max(ys) + 5)
    m = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
    for p in kept:
        P = prim_sample(p, 0.5)
        if not len(P):
            continue
        sel = (P[:, 0] >= X0) & (P[:, 0] < X1) & (P[:, 1] >= Y0) & (P[:, 1] < Y1)
        if sel.any():
            Q = np.round(P[sel] - [X0, Y0]).astype(int)
            Q[:, 0] = np.clip(Q[:, 0], 0, X1 - X0 - 1)
            Q[:, 1] = np.clip(Q[:, 1], 0, Y1 - Y0 - 1)
            m[Q[:, 1], Q[:, 0]] = 1
    near = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(dup_px) + 1,) * 2)) > 0

    def fresh(p: Prim) -> bool:
        P = prim_sample(p, 0.5)
        if not len(P):
            return False
        Q = np.round(P - [X0, Y0]).astype(int)
        ok = (Q[:, 0] >= 0) & (Q[:, 0] < X1 - X0) & (Q[:, 1] >= 0) & (Q[:, 1] < Y1 - Y0)
        hit = np.zeros(len(Q), bool)
        hit[ok] = near[Q[ok, 1], Q[ok, 0]]
        return hit.mean() < 0.8

    groups = [[p for p in g if fresh(p)] for g in ent_groups]
    if ink is not None:
        H, W = ink.shape
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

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

        for j, b in enumerate(boxes):
            rem = [main[i] for i in np.nonzero(owner == j)[0]]
            if not rem:
                continue
            x0, y0 = int(max(0, b[0])), int(max(0, b[1]))
            x1, y1 = int(min(W, b[2] + 1)), int(min(H, b[3] + 1))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            before = cover(rem, [], x0, y0, x1, y1)
            after = cover(groups[j], tone_groups[j], x0, y0, x1, y1)
            if after < before - max_loss:  # the freehand trace lost detail: keep the main pass
                kept += rem
                groups[j] = []
    return kept, [p for g in groups for p in g], [t for g in tone_groups for t in g]
