"""Renders vector drawings into training tiles with exact per-pixel targets.

A tile has:
  image   (H, W) uint8   the drawing as a scan, screenshot or PDF render would show it
  ink     (H, W) uint8   line weight class per pixel (vec_core.INK_*), ANY_LINE where a
                         stroke's weight is unknown, IGNORE where nothing is
  center  (H, W) float32 soft centerline map of every stroke
  ends    (H, W) float32 soft map of stroke endpoints
  prims   list[Prim]     the true primitives in pixel space (for vector metrics)
  ignore  (H, W) bool    text areas, which have no exact vector ground truth

The renderer draws at 2x and downsamples, so stroke widths and positions are
sub-pixel and edges anti-aliased like real renders. Every stroke is a line to the
network: hatch lines are lines, and text strokes get centerlines from the skeleton
of the rendered glyphs. Text is told apart later by a text detector (vec_text),
not by the network. Solid fills get no centerline and no ink target.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from archivectorizer.vec_core import (
    DASHDOT,
    DASHED,
    INK_BG,
    INK_FILL,
    INK_THIN,
    MEDIUM,
    SOLID,
    THICK,
    THIN,
    Drawing,
    NUM_JUNC,
    Prim,
    junction_points,
    merge_collinear,
    arc_point,
    prim_endpoints,
    weight_to_ink,
)

SS = 2  # supersampling factor
SHIFT = 4  # sub-pixel bits for cv2 drawing
FONTS = (
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_PLAIN,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX_SMALL,
    cv2.FONT_HERSHEY_TRIPLEX,
)


@dataclass
class Style:
    width_px: Tuple[float, float, float]  # stroke width at 1x for THICK, MEDIUM, THIN
    ink: Tuple[int, int, int]  # gray level for THICK, MEDIUM, THIN
    text_ink: int
    hatch_ink: int
    hatch_w: float
    fill_ink: int
    dash: Tuple[float, float, float]  # dash, gap, dot lengths in px
    font: int
    screen: bool = False  # CAD screen capture: all pens ~1 px, weights not visible


IGNORE = 255  # ink target value the loss skips
# ink target for a stroke whose weight is not known (screen captures draw every line
# 1 px; some sources draw every line alike): the loss asks for some line class
ANY_LINE = 254


def random_style(rng: np.random.Generator, max_thick: Optional[float] = None, screen_p: float = 0.0) -> Style:
    if rng.random() < screen_p:
        # AutoCAD-style screenshot: 1 px lines, layer colours become different grays
        w = rng.uniform(0.8, 1.3)
        inks = tuple(int(rng.choice([0, 0, 0, int(rng.integers(0, 150))])) for _ in range(3))
        return Style(width_px=(w, w, w), ink=inks, text_ink=int(rng.integers(0, 120)),
                     hatch_ink=int(rng.integers(0, 160)), hatch_w=w, fill_ink=int(rng.integers(0, 200)),
                     dash=(rng.uniform(6, 18), rng.uniform(2.5, 6), rng.uniform(1.0, 2.5)),
                     font=int(rng.choice(FONTS)), screen=True)
    thick = rng.uniform(1.6, 4.5)
    if max_thick is not None:
        thick = max(1.4, min(thick, max_thick))
    med = rng.uniform(0.8, min(1.8, thick / 1.5))
    thin = rng.uniform(0.6, min(1.2, med))
    if rng.random() < 0.5:  # plotted black
        ink = (int(rng.integers(0, 30)),) * 3
    else:  # weights also differ in darkness
        k = int(rng.integers(0, 40))
        ink = (k, int(rng.integers(k, 110)), int(rng.integers(k + 20, 170)))
    return Style(
        width_px=(thick, med, thin),
        ink=ink,
        text_ink=int(rng.integers(0, 90)),
        hatch_ink=int(rng.integers(40, 180)),
        hatch_w=rng.uniform(0.6, 1.2),
        fill_ink=int(rng.integers(0, 200)),
        dash=(rng.uniform(6, 18), rng.uniform(2.5, 6), rng.uniform(1.0, 2.5)),
        font=int(rng.choice(FONTS)),
    )


# ----------------------------------------------------------------------------
# View transform
# ----------------------------------------------------------------------------


def make_view(
    center_xy: Tuple[float, float], scale: float, angle_deg: float, mirror: bool, W: int, H: int
) -> np.ndarray:
    """2x3 matrix mapping drawing (x, y up) to pixel (u, v down)."""
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    m = -1.0 if mirror else 1.0
    L = np.array([[m * scale * c, -m * scale * s], [-scale * s, -scale * c]])
    t = np.array([W / 2.0, H / 2.0]) - L @ np.asarray(center_xy, dtype=np.float64)
    return np.concatenate([L, t[:, None]], axis=1)


def _tf(M: np.ndarray, P: np.ndarray) -> np.ndarray:
    return P @ M[:, :2].T + M[:, 2]


@dataclass
class Scene:
    """A drawing in pixel space, culled to a W x H tile."""

    lines: np.ndarray
    line_w: np.ndarray
    line_dash: np.ndarray
    arcs: np.ndarray  # (M, 5) pixel arcs cx, cy, r, t0, sweep
    arc_w: np.ndarray
    arc_dash: np.ndarray
    circles: np.ndarray
    circle_w: np.ndarray
    circle_dash: np.ndarray
    texts: List[Tuple[float, float, float, float, str]]  # u, v, h_px, angle_px, text
    hatch_lines: np.ndarray
    fills: List[Tuple[np.ndarray, List[np.ndarray]]]
    curves: List[Tuple[np.ndarray, int, int]]  # pixel polylines (N, 2), weight, dash


# Arcs and circles wider than this (pixels) are drawn as polylines of the part that
# crosses the tile: CAD files hold nearly straight arcs with radii of kilometres,
# whose centres overflow cv2's fixed-point coordinates.
HUGE_RADIUS_PX = 20000.0


def _huge_arc_runs(cx: float, cy: float, R: float, t0: float, sw: float, W: int, H: int,
                   margin: float) -> List[np.ndarray]:
    """Visible pieces of a huge arc (screen convention: points c + R (cos t, sin t), t
    from t0 to t0 + sw degrees) as polylines, sampled every half pixel along it."""
    if -margin <= cx <= W + margin and -margin <= cy <= H + margin:
        return []  # centre in the tile: the arc itself runs far outside
    phi = math.atan2(H / 2.0 - cy, W / 2.0 - cx)
    rel = []
    for x, y in ((-margin, -margin), (W + margin, -margin), (-margin, H + margin), (W + margin, H + margin)):
        a = math.atan2(y - cy, x - cx) - phi
        rel.append((a + math.pi) % (2 * math.pi) - math.pi)
    lo, hi = phi + min(rel), phi + max(rel)
    n = int(min(20000, math.ceil((hi - lo) * R / 0.5))) + 2
    t = np.linspace(lo, hi, n)
    inside = ((np.degrees(t) - t0) % 360.0) <= sw + 1e-9
    P = np.stack([cx + R * np.cos(t), cy + R * np.sin(t)], axis=1)
    inside &= (P[:, 0] >= -margin) & (P[:, 0] <= W + margin) & (P[:, 1] >= -margin) & (P[:, 1] <= H + margin)
    runs, start = [], None
    for i, v in enumerate(np.append(inside, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= 2:
                runs.append(P[start:i])
            start = None
    return runs


def transform_drawing(d: Drawing, M: np.ndarray, W: int, H: int, margin: float = 8.0) -> Scene:
    L = M[:, :2]
    scale = math.sqrt(abs(np.linalg.det(L)))
    flips = np.linalg.det(L) < 0  # y flip without mirror: CCW drawing arcs run clockwise on screen

    def keep_box(x0, y0, x1, y1):
        return (x1 >= -margin) & (x0 <= W + margin) & (y1 >= -margin) & (y0 <= H + margin)

    # lines
    if len(d.lines):
        a = _tf(M, d.lines[:, 0:2])
        b = _tf(M, d.lines[:, 2:4])
        m = keep_box(np.minimum(a[:, 0], b[:, 0]), np.minimum(a[:, 1], b[:, 1]),
                     np.maximum(a[:, 0], b[:, 0]), np.maximum(a[:, 1], b[:, 1]))
        lines = np.concatenate([a, b], axis=1)[m]
        lw, ld = d.line_w[m], d.line_dash[m]
    else:
        lines, lw, ld = np.zeros((0, 4)), d.line_w, d.line_dash

    # arcs
    arcs, aw, ad = [], [], []
    huge = []  # (points, weight, dash) of huge arcs and circles, drawn as curves
    for (cx, cy, r, a0, sw), w, dash in zip(d.arcs, d.arc_w, d.arc_dash):
        c = _tf(M, np.array([[cx, cy]]))[0]
        R = r * scale
        if not keep_box(c[0] - R, c[1] - R, c[0] + R, c[1] + R):
            continue
        ps = _tf(M, np.array([[cx + r * math.cos(math.radians(a0)), cy + r * math.sin(math.radians(a0))]]))[0]
        pe = _tf(M, np.array([[cx + r * math.cos(math.radians(a0 + sw)), cy + r * math.sin(math.radians(a0 + sw))]]))[0]
        ts = math.degrees(math.atan2(ps[1] - c[1], ps[0] - c[0]))
        te = math.degrees(math.atan2(pe[1] - c[1], pe[0] - c[0]))
        t0 = te if flips else ts
        if R > HUGE_RADIUS_PX:
            huge += [(P, int(w), int(dash)) for P in _huge_arc_runs(c[0], c[1], R, t0 % 360.0, sw, W, H, margin)]
            continue
        arcs.append((c[0], c[1], R, t0 % 360.0, sw))
        aw.append(w)
        ad.append(dash)
    arcs = np.array(arcs, dtype=np.float64).reshape(-1, 5)

    # circles
    if len(d.circles):
        c = _tf(M, d.circles[:, 0:2])
        R = d.circles[:, 2] * scale
        m = keep_box(c[:, 0] - R, c[:, 1] - R, c[:, 0] + R, c[:, 1] + R)
        for i in np.flatnonzero(m & (R > HUGE_RADIUS_PX)):
            huge += [(P, int(d.circle_w[i]), int(d.circle_dash[i]))
                     for P in _huge_arc_runs(c[i, 0], c[i, 1], R[i], 0.0, 360.0, W, H, margin)]
        m &= R <= HUGE_RADIUS_PX
        circles = np.concatenate([c, R[:, None]], axis=1)[m]
        cw, cd = d.circle_w[m], d.circle_dash[m]
    else:
        circles, cw, cd = np.zeros((0, 3)), d.circle_w, d.circle_dash

    # texts
    texts = []
    for x, y, h, ang, s in d.texts:
        u, v = _tf(M, np.array([[x, y]]))[0]
        hp = h * scale
        reach = hp * (len(s) + 2)
        if not keep_box(u - reach, v - reach, u + reach, v + reach):
            continue
        dv = L @ np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
        a = math.degrees(math.atan2(dv[1], dv[0]))
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        if ca < -0.05 or (abs(ca) <= 0.05 and sa > 0):  # keep text readable after mirroring
            a += 180.0
        texts.append((u, v, hp, a, s))

    # hatch
    if len(d.hatch_lines):
        a = _tf(M, d.hatch_lines[:, 0:2])
        b = _tf(M, d.hatch_lines[:, 2:4])
        m = keep_box(np.minimum(a[:, 0], b[:, 0]), np.minimum(a[:, 1], b[:, 1]),
                     np.maximum(a[:, 0], b[:, 0]), np.maximum(a[:, 1], b[:, 1]))
        hatch = np.concatenate([a, b], axis=1)[m]
    else:
        hatch = np.zeros((0, 4))

    fills = []
    for ext, holes in d.fills:
        e = _tf(M, ext)
        if not keep_box(e[:, 0].min(), e[:, 1].min(), e[:, 0].max(), e[:, 1].max()):
            continue
        fills.append((e, [_tf(M, h) for h in holes]))

    curves = list(huge)
    for P, w, dash in getattr(d, "curves", ()):
        Q = _tf(M, P)
        if keep_box(Q[:, 0].min(), Q[:, 1].min(), Q[:, 0].max(), Q[:, 1].max()):
            curves.append((Q, int(w), int(dash)))

    sc = Scene(lines, lw, ld, arcs, np.array(aw, dtype=np.int8), np.array(ad, dtype=np.int8),
               circles, cw, cd, texts, hatch, fills, curves)
    sc.layered = bool(getattr(d, "layered", False))  # PDF page with CAD layers (vec_sources.load_pdf)
    sc.hatch_layers = bool(getattr(d, "hatch_layers", False))
    return sc


# ----------------------------------------------------------------------------
# Drawing helpers (2x canvas)
# ----------------------------------------------------------------------------


def _p2(u: float, v: float) -> Tuple[int, int]:
    """1x pixel coordinate -> fixed-point 2x canvas coordinate."""
    f = 1 << SHIFT
    return (int(round((u * SS + (SS - 1) / 2.0) * f)), int(round((v * SS + (SS - 1) / 2.0) * f)))


def _p1(u: float, v: float) -> Tuple[int, int]:
    f = 1 << SHIFT
    return (int(round(u * f)), int(round(v * f)))


def _dash_intervals(length: float, style: int, pat: Tuple[float, float, float], phase: float):
    dash, gap, dot = pat
    if style == DASHED:
        seq = [(dash, True), (gap, False)]
    else:
        seq = [(dash * 1.6, True), (gap, False), (dot, True), (gap, False)]
    period = sum(s for s, _ in seq)
    t = -(phase % period)
    out = []
    while t < length:
        for s, on in seq:
            if on:
                a, b = max(t, 0.0), min(t + s, length)
                if b > a:
                    out.append((a, b))
            t += s
            if t >= length:
                break
    return out


def _draw_line(img, cls, a, b, ink, th2, cls_id, dash, pat, rng):
    if dash == SOLID:
        segs = [(a, b)]
    else:
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if L < 1e-6:
            return
        u = ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
        segs = [((a[0] + u[0] * s, a[1] + u[1] * s), (a[0] + u[0] * e, a[1] + u[1] * e))
                for s, e in _dash_intervals(L, dash, pat, rng.uniform(0, 20))]
    for p, q in segs:
        P, Q = _p2(*p), _p2(*q)
        cv2.line(img, P, Q, ink, th2, cv2.LINE_AA, SHIFT)
        cv2.line(cls, P, Q, cls_id, th2, cv2.LINE_8, SHIFT)


def _draw_arc(img, cls, cx, cy, r, t0, sw, ink, th2, cls_id, dash, pat, rng):
    C = _p2(cx, cy)
    R = int(round(r * SS * (1 << SHIFT)))
    if R <= 0:
        return
    if dash == SOLID:
        spans = [(t0, t0 + sw)]
    else:
        L = r * math.radians(sw)
        spans = [(t0 + math.degrees(s / r), t0 + math.degrees(e / r))
                 for s, e in _dash_intervals(L, dash, pat, rng.uniform(0, 20))]
    for s, e in spans:
        cv2.ellipse(img, C, (R, R), 0.0, s, e, ink, th2, cv2.LINE_AA, SHIFT)
        cv2.ellipse(cls, C, (R, R), 0.0, s, e, cls_id, th2, cv2.LINE_8, SHIFT)


def _cut_polyline(P: np.ndarray, cum: np.ndarray, a: float, b: float) -> np.ndarray:
    """Part of polyline P (cumulative lengths cum) between arc lengths a and b."""
    i0, i1 = np.searchsorted(cum, a, "right"), np.searchsorted(cum, b, "left")
    pa = np.array([np.interp(a, cum, P[:, 0]), np.interp(a, cum, P[:, 1])])
    pb = np.array([np.interp(b, cum, P[:, 0]), np.interp(b, cum, P[:, 1])])
    return np.vstack([pa, P[i0:i1], pb])


def _draw_curve(img, cls, P, ink, th2, cls_id, dash, pat, rng):
    if dash == SOLID:
        parts = [P]
    else:
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
        parts = [_cut_polyline(P, cum, s, e) for s, e in _dash_intervals(cum[-1], dash, pat, rng.uniform(0, 20))]
    f = 1 << SHIFT
    for Q in parts:
        q = np.round((Q * SS + (SS - 1) / 2.0) * f).astype(np.int32)
        cv2.polylines(img, [q], False, ink, th2, cv2.LINE_AA, SHIFT)
        cv2.polylines(cls, [q], False, cls_id, th2, cv2.LINE_8, SHIFT)


def _nearest_weight(st: Style, width_px: float) -> int:
    return int(np.argmin([abs(w - width_px) for w in st.width_px]))


def _draw_text(img, cls, tmask, u, v, h_px, ang, text, ink, st: Style, rng):
    """Draws text with its baseline start at (u, v), rotated by ang (pixel degrees).
    Glyph pixels go into tmask (2x) for the centerline targets."""
    font = st.font
    hs = h_px * SS
    if hs < 5:
        return
    thick = max(1, int(round(hs / rng.uniform(9, 16))))
    (tw, th), base = cv2.getTextSize(text, font, 1.0, thick)
    fs = hs / max(th, 1)
    (tw, th), base = cv2.getTextSize(text, font, fs, thick)
    pad = 2 + thick
    pw, ph = tw + 2 * pad, th + base + 2 * pad
    if pw * ph > 4_000_000 or max(pw, ph) >= 32000:  # OpenCV warps take under 32767 px a side
        return
    patch = np.zeros((ph, pw), np.uint8)
    cv2.putText(patch, text, (pad, pad + th), font, fs, 255, thick, cv2.LINE_AA)
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    U, V = u * SS + (SS - 1) / 2.0, v * SS + (SS - 1) / 2.0
    bx, by = pad, pad + th
    tx, ty = U - (c * bx - s * by), V - (s * bx + c * by)
    corners = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], np.float64)
    cc = np.stack([c * corners[:, 0] - s * corners[:, 1] + tx, s * corners[:, 0] + c * corners[:, 1] + ty], 1)
    x0, y0 = int(max(math.floor(cc[:, 0].min()), 0)), int(max(math.floor(cc[:, 1].min()), 0))
    x1, y1 = int(min(math.ceil(cc[:, 0].max()) + 1, img.shape[1])), int(min(math.ceil(cc[:, 1].max()) + 1, img.shape[0]))
    if x1 <= x0 or y1 <= y0:
        return
    Mw = np.array([[c, -s, tx - x0], [s, c, ty - y0]], np.float64)
    warped = cv2.warpAffine(patch, Mw, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=0)
    alpha = warped.astype(np.float32) / 255.0
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (roi * (1 - alpha) + ink * alpha).astype(np.uint8)
    cid = weight_to_ink(_nearest_weight(st, thick / SS))
    croi = cls[y0:y1, x0:x1]
    croi[(warped > 100) & (croi < cid)] = cid
    tmask[y0:y1, x0:x1] |= warped > 100


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------


def merge_gt_lines(prims: List[Prim], perp_tol: float = 1.0, gap_tol: float = 0.5) -> List[Prim]:
    """Target lines as the image shows them: segments of one straight line that touch
    or overlap (CAD files split walls into pieces and draw lines twice) become one
    line, so the targets hold no ends a reader could not see."""
    idx = [i for i, p in enumerate(prims) if p.kind == "line"]
    if len(idx) < 2:
        return prims
    L = np.array([prims[i].g for i in idx], np.float64)
    keys = np.array([prims[i].w * 16 + prims[i].dash for i in idx])
    out_l, out_k, groups = merge_collinear(L, keys, angle_tol=1.5, perp_tol=perp_tol, gap_tol=gap_tol)
    merged = [Prim("line", prims[idx[g[0]]].w, out_l[n].copy(), dash=prims[idx[g[0]]].dash)
              for n, g in enumerate(groups)]
    return [p for p in prims if p.kind != "line"] + merged


# Dense groups of plain lines in drawings without layers become fill targets (the
# hatching guess). train_vec --no-dense-fill turns it off: they are then only left out.
# Read from the environment so data loader worker processes see it too.
DENSE_GROUPS_FILL = os.environ.get("VEC_DENSE_FILL", "1") != "0"


def render_scene(sc: Scene, W: int, H: int, st: Style, rng: np.random.Generator, sigma_c: float = 1.0,
                 sigma_e: float = 1.5, merge_gt: bool = False):
    img = np.full((H * SS, W * SS), 255, np.uint8)
    cls = np.zeros((H * SS, W * SS), np.uint8)
    fill = np.zeros((H * SS, W * SS), np.uint8)
    tmask = np.zeros((H * SS, W * SS), bool)

    # fills (poche), holes cleared back to paper; ink class FILL, no line targets inside
    for ext, holes in sc.fills:
        pts = [np.round((ext * SS + (SS - 1) / 2.0) * (1 << SHIFT)).astype(np.int32)]
        cv2.fillPoly(img, pts, st.fill_ink, cv2.LINE_AA, SHIFT)
        cv2.fillPoly(fill, pts, 1, cv2.LINE_8, SHIFT)
        for h in holes:
            hp = [np.round((h * SS + (SS - 1) / 2.0) * (1 << SHIFT)).astype(np.int32)]
            cv2.fillPoly(img, hp, 255, cv2.LINE_AA, SHIFT)
            cv2.fillPoly(fill, hp, 0, cv2.LINE_8, SHIFT)

    # hatch lines are ordinary lines with the weight their width looks like; hatching
    # too dense to see single lines reads as a grey fill and gets no line targets
    hatch_w = _nearest_weight(st, st.hatch_w)
    th_h = max(1, int(round(st.hatch_w * SS)))
    dense = _dense_hatch(sc.hatch_lines, st.hatch_w + 2.0)
    if getattr(sc, "hatch_layers", False) and len(dense):
        # hatching known from the drawing's layers: fill where it reads as texture
        # (gaps under the pen width + 4 px, or specks such as concrete stipple); sparse
        # patterns seen up close stay lines to trace, like sparse hatch above
        dense = _hatch_areas_dense(sc.hatch_lines, st.hatch_w, W, H)
    for (x1, y1, x2, y2), dn in zip(sc.hatch_lines, dense):
        P, Q = _p2(x1, y1), _p2(x2, y2)
        cv2.line(img, P, Q, st.hatch_ink, th_h, cv2.LINE_AA, SHIFT)
        if dn:
            cv2.line(fill, P, Q, 1, th_h + 2 * SS, cv2.LINE_8, SHIFT)
        else:
            cv2.line(cls, P, Q, weight_to_ink(hatch_w), th_h, cv2.LINE_8, SHIFT)
    sc.hatch_lines = sc.hatch_lines[~dense] if len(dense) else sc.hatch_lines

    for u, v, h, a, s in sc.texts:
        _draw_text(img, cls, tmask, u, v, h, a, s, st.text_ink, st, rng)

    # drawings from files carry their hatching as plain lines: dense groups become fill
    # targets like dense hatch above, and areas the line metrics leave out
    dense_l = np.zeros(len(sc.lines), bool)
    dmask = np.zeros((H * SS, W * SS), np.uint8)
    if merge_gt and len(sc.lines) >= 3:
        # with layers, only groups whose gaps close up (under half a pixel) are left out
        sp = st.width_px[MEDIUM] + (0.5 if getattr(sc, "layered", False) else 2.0)
        dense_l = _dense_groups(sc.lines, sp) & (sc.line_dash == SOLID)

    # on a page with CAD layers the hatching is on its own layers: dense line art on
    # the others (stair treads, louvres, grilles) is no fill, only left out of the targets
    dense_fill = DENSE_GROUPS_FILL and not getattr(sc, "layered", False)
    for w in (THIN, MEDIUM, THICK):
        th2 = max(1, int(round(st.width_px[w] * SS)))
        ink, cid = st.ink[w], weight_to_ink(w)
        for (x1, y1, x2, y2), lw, ld, dn in zip(sc.lines, sc.line_w, sc.line_dash, dense_l):
            if lw == w and dn:
                P, Q = _p2(x1, y1), _p2(x2, y2)
                cv2.line(img, P, Q, ink, th2, cv2.LINE_AA, SHIFT)
                if dense_fill:
                    cv2.line(fill, P, Q, 1, th2 + 2 * SS, cv2.LINE_8, SHIFT)
                cv2.line(dmask, P, Q, 1, th2 + 2 * SS, cv2.LINE_8, SHIFT)
            elif lw == w:
                _draw_line(img, cls, (x1, y1), (x2, y2), ink, th2, cid, int(ld), st.dash, rng)
        for (cx, cy, r, t0, sw), aw, ad in zip(sc.arcs, sc.arc_w, sc.arc_dash):
            if aw == w:
                _draw_arc(img, cls, cx, cy, r, t0, sw, ink, th2, cid, int(ad), st.dash, rng)
        for (cx, cy, r), cw, cd in zip(sc.circles, sc.circle_w, sc.circle_dash):
            if cw == w:
                _draw_arc(img, cls, cx, cy, r, 0.0, 360.0, ink, th2, cid, int(cd), st.dash, rng)
        for P, cw, cd in sc.curves:
            if cw == w:
                _draw_curve(img, cls, P, ink, th2, cid, cd, st.dash, rng)

    image = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    ink = cls.reshape(H, SS, W, SS).max(axis=(1, 3))
    ink[(fill.reshape(H, SS, W, SS).max(axis=(1, 3)) > 0) & (ink == INK_BG)] = INK_FILL
    if st.screen:
        ink[(ink >= INK_THIN) & (ink != INK_FILL)] = ANY_LINE

    if dense_l.any():
        sc.lines, sc.line_w, sc.line_dash = sc.lines[~dense_l], sc.line_w[~dense_l], sc.line_dash[~dense_l]
    prims = scene_prims(sc, hatch_w)
    if merge_gt:
        prims = merge_gt_lines(prims)
    cmask = centerline_mask(prims, W, H)
    emask = endpoint_mask(prims, W, H)
    ignore = np.zeros((H, W), bool)
    if tmask.any():
        tc, te = _text_skeleton(tmask, W, H)
        cmask |= tc
        emask |= te
        ignore = cv2.dilate(tmask.reshape(H, SS, W, SS).max(axis=(1, 3)).astype(np.uint8),
                            np.ones((5, 5), np.uint8)) > 0
    if dmask.any():
        ignore |= cv2.dilate(dmask.reshape(H, SS, W, SS).max(axis=(1, 3)), np.ones((5, 5), np.uint8)) > 0
    center = _gauss_from_mask(cmask, sigma_c)
    ends = _gauss_from_mask(emask, sigma_e)
    return image, ink, center, ends, prims, ignore


def _dense_groups(lines: np.ndarray, min_spacing: float, min_group: int = 3) -> np.ndarray:
    """True for lines in a local group of >= min_group parallel lines side by side,
    each closer than min_spacing px to the next: hatching drawn as plain lines (as in
    CAD files), which an image shows as grey texture, not as single lines."""
    from scipy.spatial import cKDTree

    n = len(lines)
    out = np.zeros(n, bool)
    if n < min_group:
        return out
    d = lines[:, 2:4] - lines[:, 0:2]
    L = np.hypot(d[:, 0], d[:, 1])
    u = d / np.maximum(L, 1e-9)[:, None]
    P, own = [], []
    for i in range(n):
        k = max(2, int(L[i] / 3.0) + 1)
        t = np.linspace(0.0, 1.0, k)
        P.append(lines[i, 0:2] + t[:, None] * d[i])
        own.append(np.full(k, i))
    P, own = np.vstack(P), np.concatenate(own)
    pairs = cKDTree(P).query_pairs(min_spacing, output_type="ndarray")
    if not len(pairs):
        return out
    a, b = own[pairs[:, 0]], own[pairs[:, 1]]
    m = (a != b) & (np.abs(np.einsum("ij,ij->i", u[a], u[b])) > math.cos(math.radians(3)))
    a, b = a[m], b[m]
    # side by side, not end to end: the other line's points lie off this line's axis
    r = lines[b, 0:2] - lines[a, 0:2]
    off = np.abs(r[:, 0] * u[a, 1] - r[:, 1] * u[a, 0])
    m = (off > 0.5) & (off < min_spacing)
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in zip(a[m], b[m]):
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[ri] = rj
    roots = np.array([find(i) for i in range(n)])
    _, inv, cnt = np.unique(roots, return_inverse=True, return_counts=True)
    return cnt[inv] >= min_group


def _hatch_areas_dense(lines: np.ndarray, pen: float, W: int, H: int) -> np.ndarray:
    """Hatch-layer lines (pixels) that read as texture, decided per hatch area so one
    area is all fill or all lines: lines are grouped into areas by closing their mask,
    and an area is fill when most of its length is dense (parallel gaps under the pen
    width + 4 px) or specks (concrete stipple)."""
    n = len(lines)
    if n == 0:
        return np.zeros(0, bool)
    L = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
    tex = _dense_hatch(lines, pen + 4.0) | (L < 4.0)
    m = np.zeros((H + 2, W + 2), np.uint8)
    for x1, y1, x2, y2 in lines:
        cv2.line(m, (int(round(x1)) + 1, int(round(y1)) + 1), (int(round(x2)) + 1, int(round(y2)) + 1), 1, 1)
    k = 2 * int(round(pen + 4.0)) + 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    nlab, lab = cv2.connectedComponents(m)
    mx = np.clip(np.round(0.5 * (lines[:, 0] + lines[:, 2])).astype(int) + 1, 0, W + 1)
    my = np.clip(np.round(0.5 * (lines[:, 1] + lines[:, 3])).astype(int) + 1, 0, H + 1)
    comp = lab[my, mx]
    tot = np.bincount(comp, weights=L, minlength=nlab)
    dl = np.bincount(comp, weights=L * tex, minlength=nlab)
    area_dense = dl >= 0.5 * np.maximum(tot, 1e-9)
    out = area_dense[comp]
    out[comp == 0] = tex[comp == 0]  # midpoints off the canvas: their own verdict
    return out


def _dense_hatch(lines: np.ndarray, min_spacing: float) -> np.ndarray:
    """True for hatch lines whose parallel neighbours are closer than min_spacing px."""
    n = len(lines)
    out = np.zeros(n, bool)
    if n < 3:
        return out
    d = lines[:, 2:4] - lines[:, 0:2]
    th = np.arctan2(d[:, 1], d[:, 0]) % math.pi
    rho = -np.sin(th) * lines[:, 0] + np.cos(th) * lines[:, 1]
    key = np.round(np.degrees(th) * 2).astype(int) % 360
    for k in np.unique(key):
        idx = np.nonzero(key == k)[0]
        r = np.unique(np.round(rho[idx], 2))
        if len(r) < 3:
            continue
        gaps = np.diff(r)
        gaps = gaps[gaps > 0.05]
        if len(gaps) and float(np.median(gaps)) < min_spacing:
            out[idx] = True
    return out


def _text_skeleton(tmask: np.ndarray, W: int, H: int):
    """Centerline and endpoint masks (1x) of rendered glyphs, from their 2x skeleton."""
    from skimage.morphology import skeletonize

    sk = skeletonize(tmask)
    ys, xs = np.nonzero(sk)
    c = np.zeros((H, W), bool)
    e = np.zeros((H, W), bool)
    if not len(ys):
        return c, e
    to1 = lambda a, n: np.clip(np.round((a - (SS - 1) / 2.0) / SS).astype(int), 0, n - 1)
    c[to1(ys, H), to1(xs, W)] = True
    nb = cv2.filter2D(sk.astype(np.uint8), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - 1
    ey, ex = np.nonzero(sk & (nb == 1))
    e[to1(ey, H), to1(ex, W)] = True
    return c, e


def scene_prims(sc: Scene, hatch_w: int = THIN) -> List[Prim]:
    prims = [Prim("line", int(w), l.copy()) for l, w in zip(sc.lines, sc.line_w)]
    prims += [Prim("arc", int(w), a.copy()) for a, w in zip(sc.arcs, sc.arc_w)]
    prims += [Prim("circle", int(w), c.copy()) for c, w in zip(sc.circles, sc.circle_w)]
    prims += [Prim("poly", int(w), P.copy()) for P, w, _ in sc.curves]
    prims += [Prim("line", int(hatch_w), l.copy()) for l in sc.hatch_lines]
    return prims


def _gauss_from_mask(mask: np.ndarray, sigma: float) -> np.ndarray:
    if not mask.any():
        return np.zeros(mask.shape, np.float32)
    dist = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    out = np.exp(-(dist * dist) / (2.0 * sigma * sigma)).astype(np.float32)
    out[dist > 3.5 * sigma] = 0.0
    return out


def centerline_mask(prims: Sequence[Prim], W: int, H: int) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    f = 1 << SHIFT
    for p in prims:
        g = p.g
        if p.kind == "poly":
            cv2.polylines(m, [np.round(g * f).astype(np.int32)], False, 1, 1, cv2.LINE_8, SHIFT)
        elif p.kind == "line":
            cv2.line(m, _p1(g[0], g[1]), _p1(g[2], g[3]), 1, 1, cv2.LINE_8, SHIFT)
        else:
            t0, sw = (g[3], g[4]) if p.kind == "arc" else (0.0, 360.0)
            R = int(round(g[2] * f))
            if R > 0:
                cv2.ellipse(m, _p1(g[0], g[1]), (R, R), 0.0, t0, t0 + sw, 1, 1, cv2.LINE_8, SHIFT)
    return m > 0


def junction_maps(prims: Sequence[Prim], W: int, H: int, sigma: float = 1.5) -> np.ndarray:
    """(NUM_JUNC, H, W) heatmaps of free ends, corners, T junctions and crossings."""
    P, K = junction_points(prims, W=W, H=H)
    out = np.zeros((NUM_JUNC, H, W), np.float32)
    for k in range(NUM_JUNC):
        m = np.zeros((H, W), bool)
        for x, y in np.round(P[K == k]).astype(int):
            if 0 <= x < W and 0 <= y < H:
                m[y, x] = True
        out[k] = _gauss_from_mask(m, sigma)
    return out


def endpoint_mask(prims: Sequence[Prim], W: int, H: int) -> np.ndarray:
    m = np.zeros((H, W), bool)
    for p in prims:
        for e in prim_endpoints(p):
            x, y = int(round(e[0])), int(round(e[1]))
            if 0 <= x < W and 0 <= y < H:
                m[y, x] = True
    return m


def centerline_map(prims: Sequence[Prim], W: int, H: int, sigma: float = 1.0) -> np.ndarray:
    return _gauss_from_mask(centerline_mask(prims, W, H), sigma)


def endpoint_map(prims: Sequence[Prim], W: int, H: int, sigma: float = 1.5) -> np.ndarray:
    return _gauss_from_mask(endpoint_mask(prims, W, H), sigma)


# ----------------------------------------------------------------------------
# Degradations (scan, print, screenshot, compression)
# ----------------------------------------------------------------------------


def lowres_style(rng: np.random.Generator, k: float) -> Style:
    """Pens of a small render, catalogue image or screenshot: about 1 px at the source
    size, drawn k times larger (the tile is shrunk by k afterwards). Half of them draw
    every pen alike, so weights are not visible."""
    if rng.random() < 0.5:
        w = rng.uniform(0.75, 1.35) * k
        widths, screen = (w, w, w), True
    else:
        thin = rng.uniform(0.6, 1.0)
        med = rng.uniform(max(thin, 0.85), 1.3)
        thick = rng.uniform(max(med + 0.3, 1.4), 2.4)
        widths, screen = (thick * k, med * k, thin * k), False
    if rng.random() < 0.6:
        ink = (int(rng.integers(0, 40)),) * 3
    else:
        a = int(rng.integers(0, 40))
        ink = (a, int(rng.integers(a, 110)), int(rng.integers(a + 20, 150)))
    return Style(
        width_px=widths,
        ink=ink,
        text_ink=int(rng.integers(0, 110)),
        hatch_ink=int(rng.integers(40, 170)),
        hatch_w=rng.uniform(0.6, 1.1) * k,
        fill_ink=int(rng.integers(0, 200)),
        dash=(rng.uniform(4, 10) * k, rng.uniform(2, 4) * k, rng.uniform(0.8, 1.6) * k),
        font=int(rng.choice(FONTS)),
        screen=screen,
    )


def alias_strokes(lo: np.ndarray, keep: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A small image as renderers without anti-aliasing draw it (catalogue pages, 1-bit
    scans, old screenshots): each stroke pixel takes the pen's full ink when the stroke
    covers about half of it or more, else paper. Pixels in keep (fills, poche) stay
    grey, so their targets stay true."""
    x = lo.astype(np.float32)
    pen = cv2.erode(x, np.ones((3, 3), np.uint8))
    cov = (255.0 - x) / np.maximum(255.0 - pen, 1.0)
    out = np.where((cov >= rng.uniform(0.35, 0.6)) & (x < 250), pen, 255.0)
    out[keep] = x[keep]
    return out.astype(np.uint8)


def degrade(img: np.ndarray, rng: np.random.Generator, res_loss: bool = True) -> np.ndarray:
    x = img.astype(np.float32)
    H, W = x.shape
    if rng.random() < 0.3:  # faded ink
        x = 255.0 - (255.0 - x) * rng.uniform(0.55, 1.0)
    if rng.random() < 0.15:  # ink bleed: strokes a bit thicker
        x = cv2.erode(x, np.ones((2, 2), np.uint8))
    if rng.random() < 0.3:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 0.9))
    if rng.random() < 0.4:  # paper tint and texture
        low = cv2.resize(rng.normal(0, 1, (max(2, H // 64), max(2, W // 64))).astype(np.float32), (W, H),
                         interpolation=cv2.INTER_CUBIC)
        paper = rng.uniform(215, 255) + low * rng.uniform(0, 10)
        x = x / 255.0 * paper
    if rng.random() < 0.4:
        x = x + rng.normal(0, rng.uniform(2, 12), x.shape)
    if rng.random() < 0.1:  # dust
        n = int(rng.integers(5, 60))
        ys, xs = rng.integers(0, H, n), rng.integers(0, W, n)
        x[ys, xs] = rng.uniform(0, 120, n)
    if res_loss and rng.random() < 0.2:  # resolution loss
        f = rng.uniform(0.55, 0.9)
        small = cv2.resize(x, (max(8, int(W * f)), max(8, int(H * f))), interpolation=cv2.INTER_AREA)
        x = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        q = int(rng.integers(25, 90))
        ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            x = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return x


# ----------------------------------------------------------------------------
# Tile sampling
# ----------------------------------------------------------------------------


def _random_anchor(d: Drawing, rng: np.random.Generator) -> Tuple[float, float]:
    if getattr(d, "hatch_layers", False) and len(d.hatch_lines) and rng.random() < 0.4:
        # pages with hatch layers: many views on the hatching (fill targets)
        i = int(rng.integers(len(d.hatch_lines)))
        return (0.5 * (d.hatch_lines[i, 0] + d.hatch_lines[i, 2]), 0.5 * (d.hatch_lines[i, 1] + d.hatch_lines[i, 3]))
    if len(d.lines) and rng.random() < 0.85:
        i = int(rng.integers(len(d.lines)))
        t = rng.random()
        return (d.lines[i, 0] * (1 - t) + d.lines[i, 2] * t, d.lines[i, 1] * (1 - t) + d.lines[i, 3] * t)
    x0, y0, x1, y1 = d.bounds()
    return (rng.uniform(x0, x1), rng.uniform(y0, y1))


def sample_tile(d: Drawing, rng: np.random.Generator, size: int = 512, degrade_p: float = 0.85,
                scale: Optional[float] = None, max_thick_px: Optional[float] = None, tries: int = 6,
                screen_p: float = 0.0, junc: bool = True, lowres_p: float = 0.0,
                lowres_k: Tuple[float, float] = (2.0, 3.5), alias_p: float = 0.0) -> dict:
    """Random view of a drawing rendered as one training tile.

    With probability lowres_p the tile copies a small image enlarged k times for
    tracing (vectorize --resize k): pens about 1 px at the small size, the tile shrunk
    by k, degraded at that size and enlarged back with the interpolation vectorize
    uses. The targets stay sharp at the enlarged size, so the network learns to pull
    apart strokes that the small image blurs together. alias_p of those small images
    draw their strokes without anti-aliasing (alias_strokes)."""
    s0, s1 = d.default_scale_range()
    lowres = lowres_p > 0 and rng.random() < lowres_p
    k = float(rng.uniform(*lowres_k)) if lowres else 1.0
    out = None
    for _ in range(tries):
        s = scale if scale is not None else float(math.exp(rng.uniform(math.log(s0), math.log(s1))))
        if lowres and d.min_gap and scale is None:
            # nearest parallel lines at least ~2 px apart at the small size: closer ones
            # are one blob there, and no target can say how many lines it holds (a fixed
            # scale, e.g. a page at a given DPI, is kept as it is, merged lines and all)
            s = max(s, rng.uniform(1.7, 2.6) * k / d.min_gap)
        r = rng.random()
        if r < 0.6:
            ang = 0.0
        elif r < 0.85:
            ang = float(rng.choice([90.0, 180.0, 270.0]))
        else:
            ang = float(rng.uniform(0, 360))
        M = make_view(_random_anchor(d, rng), s, ang, bool(rng.random() < 0.3), size, size)
        sc = transform_drawing(d, M, size, size)
        mt = max_thick_px
        if mt is None and d.min_gap:
            mt = s * d.min_gap / 2.4
        if lowres:
            st = lowres_style(rng, k)
            if not st.screen and d.min_gap:
                thick, med, thin = st.width_px
                st.width_px = (max(min(thick, s * d.min_gap / 1.6), med), med, thin)
        else:
            st = random_style(rng, mt, screen_p)
        # drawings from files may split lines and draw them twice; generated ones do not
        merge = not str(getattr(d, "name", "")).startswith("procedural")
        image, ink, center, ends, prims, ignore = render_scene(sc, size, size, st, rng, merge_gt=merge)
        if not getattr(d, "weights_known", True):
            ink[(ink >= INK_THIN) & (ink != INK_FILL) & (ink < ANY_LINE)] = ANY_LINE
        out = dict(image=image, ink=ink, center=center, ends=ends, prims=prims, ignore=ignore, scale=s,
                   screen=st.screen, lowres_k=1.0)
        if junc:
            out["junc"] = junction_maps(prims, size, size)
        if (image < 200).mean() > 0.004 and len(prims) >= 3:
            break
    if lowres:
        n = max(16, int(round(size / k)))
        lo = cv2.resize(out["image"], (n, n), interpolation=cv2.INTER_AREA)
        aliased = rng.random() < alias_p
        if aliased:
            keep = cv2.resize((out["ink"] == INK_FILL).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA) > 0.5
            lo = alias_strokes(lo, keep, rng)
        if rng.random() < (degrade_p * 0.5 if aliased else degrade_p):
            lo = degrade(lo, rng, res_loss=False)
        out["image"] = cv2.resize(lo, (size, size), interpolation=cv2.INTER_CUBIC)
        out["lowres_k"] = size / n
    elif rng.random() < degrade_p:
        out["image"] = degrade(out["image"], rng)
    return out
