"""Core data structures and geometry for the raster-to-CAD vectorizer.

Two coordinate systems are used throughout:

* Drawing space (class Drawing): drawing units (usually mm), y axis up, arcs given
  by start angle and counter-clockwise sweep in degrees, as in DXF.
* Pixel space (class Prim): pixel coordinates of one image, y axis down, pixel
  centres on integer coordinates. Arcs are (cx, cy, r, t0, sweep) where a point is
  (cx + r cos t, cy + r sin t) and t grows from t0 to t0 + sweep, the convention of
  cv2.ellipse.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ----------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------

# Line weight classes of vector primitives (pen widths in the output DXF).
THICK, MEDIUM, THIN = 0, 1, 2
WEIGHT_NAMES = ("030", "009", "005")
WEIGHT_LW = (30, 9, 5)  # DXF lineweight, hundredths of a mm

# Per-pixel ink classes predicted by the network: the line weight of the stroke
# under the pixel. Every stroke counts as a line (text strokes and hatch lines too);
# text is found separately (vec_text) and removed after tracing. Where strokes
# overlap, the higher id wins. FILL marks solid poche and hatching too dense to
# trace line by line: it is exported as a HATCH area, not as lines.
INK_BG, INK_THIN, INK_MEDIUM, INK_THICK, INK_FILL = range(5)
INK_NAMES = ("background", "line_005", "line_009", "line_030", "fill")
NUM_INK = 5

# Dash styles of drawing primitives.
SOLID, DASHED, DASHDOT = 0, 1, 2


def weight_to_ink(w: int) -> int:
    return INK_THICK - int(w)


def ink_to_weight(c: int) -> int:
    return INK_THICK - int(c)


# ----------------------------------------------------------------------------
# Drawing (vector source, drawing units, y up)
# ----------------------------------------------------------------------------


@dataclass
class Drawing:
    lines: np.ndarray  # (N, 4) x1, y1, x2, y2
    line_w: np.ndarray  # (N,) weight class
    line_dash: np.ndarray  # (N,) dash style
    arcs: np.ndarray  # (M, 5) cx, cy, r, start_deg, sweep_deg (CCW)
    arc_w: np.ndarray
    arc_dash: np.ndarray
    circles: np.ndarray  # (K, 3) cx, cy, r
    circle_w: np.ndarray
    circle_dash: np.ndarray
    texts: List[Tuple[float, float, float, float, str]]  # x, y (baseline start), height, angle_deg, text
    hatch_lines: np.ndarray  # (H, 4)
    fills: List[Tuple[np.ndarray, List[np.ndarray]]]  # (exterior ring, holes)
    name: str = ""
    # Pixels per drawing unit to sample render scales from; None = derive from content.
    scale_range: Optional[Tuple[float, float]] = None
    # Narrowest gap between parallel lines that must stay apart (e.g. thinnest wall),
    # in drawing units; the renderer keeps thick strokes thinner than that gap.
    min_gap: Optional[float] = None
    # Smooth curves (splines, freehand outlines) as dense polylines: (points (N, 2), weight, dash).
    # Unlike polylines of lines, their inner vertices are not endpoints. Closed when the
    # first point repeats at the end.
    curves: List[Tuple[np.ndarray, int, int]] = field(default_factory=list)
    # False when the source draws every stroke the same (FloorPlanCAD SVG): training
    # then leaves line weights of its strokes out of the loss.
    weights_known: bool = True

    def bounds(self) -> Tuple[float, float, float, float]:
        xs, ys = [], []
        if len(self.lines):
            xs += [self.lines[:, 0], self.lines[:, 2]]
            ys += [self.lines[:, 1], self.lines[:, 3]]
        if len(self.arcs):
            xs += [self.arcs[:, 0] - self.arcs[:, 2], self.arcs[:, 0] + self.arcs[:, 2]]
            ys += [self.arcs[:, 1] - self.arcs[:, 2], self.arcs[:, 1] + self.arcs[:, 2]]
        if len(self.circles):
            xs += [self.circles[:, 0] - self.circles[:, 2], self.circles[:, 0] + self.circles[:, 2]]
            ys += [self.circles[:, 1] - self.circles[:, 2], self.circles[:, 1] + self.circles[:, 2]]
        for P, _, _ in self.curves:
            xs.append(P[:, 0])
            ys.append(P[:, 1])
        if not xs:
            return (0.0, 0.0, 1.0, 1.0)
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        return float(x.min()), float(y.min()), float(x.max()), float(y.max())

    def n_primitives(self) -> int:
        return len(self.lines) + len(self.arcs) + len(self.circles) + len(self.curves)

    def default_scale_range(self) -> Tuple[float, float]:
        """Pixels per unit so the median line lands at roughly 15-90 px."""
        if self.scale_range is not None:
            return self.scale_range
        if len(self.lines):
            L = np.hypot(self.lines[:, 2] - self.lines[:, 0], self.lines[:, 3] - self.lines[:, 1])
            L = L[L > 0]
            med = float(np.median(L)) if len(L) else 1.0
        else:
            x0, y0, x1, y1 = self.bounds()
            med = max(x1 - x0, y1 - y0) / 20.0
        med = max(med, 1e-9)
        return (15.0 / med, 90.0 / med)


class DrawingBuilder:
    """Collects drawing primitives, optionally inside a local frame (offset + rotation)."""

    def __init__(self) -> None:
        self._lines: List[Tuple[float, float, float, float, int, int]] = []
        self._arcs: List[Tuple[float, float, float, float, float, int, int]] = []
        self._circles: List[Tuple[float, float, float, int, int]] = []
        self._texts: List[Tuple[float, float, float, float, str]] = []
        self._hatch: List[Tuple[float, float, float, float]] = []
        self._fills: List[Tuple[np.ndarray, List[np.ndarray]]] = []
        self._curves: List[Tuple[np.ndarray, int, int]] = []
        self._frames: List[Tuple[float, float, float]] = []  # (ox, oy, rot_deg)

    # --- frames ---------------------------------------------------------------
    def push(self, ox: float, oy: float, rot_deg: float = 0.0) -> None:
        self._frames.append((ox, oy, rot_deg))

    def pop(self) -> None:
        self._frames.pop()

    def _tp(self, x: float, y: float) -> Tuple[float, float]:
        for ox, oy, rot in reversed(self._frames):
            c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
            x, y = ox + c * x - s * y, oy + s * x + c * y
        return x, y

    def _trot(self) -> float:
        return sum(f[2] for f in self._frames)

    # --- primitives -------------------------------------------------------------
    def line(self, x1, y1, x2, y2, w=MEDIUM, dash=SOLID) -> None:
        a = self._tp(x1, y1)
        b = self._tp(x2, y2)
        if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-6:
            self._lines.append((a[0], a[1], b[0], b[1], w, dash))

    def polyline(self, pts: Sequence[Tuple[float, float]], w=MEDIUM, closed=False, dash=SOLID) -> None:
        pts = list(pts)
        n = len(pts)
        for i in range(n - 1 + (1 if closed else 0)):
            p, q = pts[i], pts[(i + 1) % n]
            self.line(p[0], p[1], q[0], q[1], w, dash)

    def curve(self, pts: Sequence[Tuple[float, float]], w=MEDIUM, closed=False, dash=SOLID) -> None:
        """A smooth curve given as a dense polyline (vertices are not corners)."""
        P = np.array([self._tp(x, y) for x, y in pts], dtype=np.float64).reshape(-1, 2)
        if len(P) < 2:
            return
        if closed and np.linalg.norm(P[0] - P[-1]) > 1e-9:
            P = np.vstack([P, P[:1]])
        self._curves.append((P, int(w), int(dash)))

    def rect(self, x0, y0, x1, y1, w=MEDIUM, dash=SOLID) -> None:
        self.polyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], w, closed=True, dash=dash)

    def rounded_rect(self, x0, y0, x1, y1, r, w=MEDIUM) -> None:
        r = min(r, (x1 - x0) / 2 - 1e-6, (y1 - y0) / 2 - 1e-6)
        if r <= 0:
            self.rect(x0, y0, x1, y1, w)
            return
        self.line(x0 + r, y0, x1 - r, y0, w)
        self.line(x1, y0 + r, x1, y1 - r, w)
        self.line(x1 - r, y1, x0 + r, y1, w)
        self.line(x0, y1 - r, x0, y0 + r, w)
        self.arc(x1 - r, y0 + r, r, 270, 90, w)
        self.arc(x1 - r, y1 - r, r, 0, 90, w)
        self.arc(x0 + r, y1 - r, r, 90, 90, w)
        self.arc(x0 + r, y0 + r, r, 180, 90, w)

    def arc(self, cx, cy, r, start_deg, sweep_deg, w=MEDIUM, dash=SOLID) -> None:
        c = self._tp(cx, cy)
        if r > 1e-6 and abs(sweep_deg) > 1e-6:
            if sweep_deg < 0:
                start_deg, sweep_deg = start_deg + sweep_deg, -sweep_deg
            self._arcs.append((c[0], c[1], r, (start_deg + self._trot()) % 360.0, sweep_deg, w, dash))

    def circle(self, cx, cy, r, w=MEDIUM, dash=SOLID) -> None:
        c = self._tp(cx, cy)
        if r > 1e-6:
            self._circles.append((c[0], c[1], r, w, dash))

    def text(self, x, y, height, text, angle_deg=0.0) -> None:
        p = self._tp(x, y)
        if text.strip():
            self._texts.append((p[0], p[1], float(height), (angle_deg + self._trot()) % 360.0, text))

    def hatch_line(self, x1, y1, x2, y2) -> None:
        a = self._tp(x1, y1)
        b = self._tp(x2, y2)
        self._hatch.append((a[0], a[1], b[0], b[1]))

    def fill(self, exterior: np.ndarray, holes: Optional[List[np.ndarray]] = None) -> None:
        ext = np.array([self._tp(x, y) for x, y in exterior], dtype=np.float64)
        hs = [np.array([self._tp(x, y) for x, y in h], dtype=np.float64) for h in (holes or [])]
        self._fills.append((ext, hs))

    def add_drawing_arrays(self, lines, lw, ld) -> None:
        for (x1, y1, x2, y2), w, d in zip(lines, lw, ld):
            self.line(x1, y1, x2, y2, int(w), int(d))

    # --- result -----------------------------------------------------------------
    def build(self, name: str = "", scale_range=None, min_gap=None) -> Drawing:
        L = np.array(self._lines, dtype=np.float64).reshape(-1, 6)
        A = np.array(self._arcs, dtype=np.float64).reshape(-1, 7)
        C = np.array(self._circles, dtype=np.float64).reshape(-1, 5)
        return Drawing(
            lines=L[:, :4].copy(),
            line_w=L[:, 4].astype(np.int8),
            line_dash=L[:, 5].astype(np.int8),
            arcs=A[:, :5].copy(),
            arc_w=A[:, 5].astype(np.int8),
            arc_dash=A[:, 6].astype(np.int8),
            circles=C[:, :3].copy(),
            circle_w=C[:, 3].astype(np.int8),
            circle_dash=C[:, 4].astype(np.int8),
            texts=list(self._texts),
            hatch_lines=np.array(self._hatch, dtype=np.float64).reshape(-1, 4),
            fills=list(self._fills),
            name=name,
            scale_range=scale_range,
            min_gap=min_gap,
            curves=list(self._curves),
        )


# ----------------------------------------------------------------------------
# Pixel-space primitives
# ----------------------------------------------------------------------------


@dataclass
class Prim:
    kind: str  # "line" | "arc" | "circle" | "poly"
    w: int  # weight class
    g: np.ndarray  # line: x1,y1,x2,y2 ; arc: cx,cy,r,t0,sweep ; circle: cx,cy,r ; poly: (N, 2) points
    score: float = 1.0
    # Topology ids of the two ends, in prim_endpoints order (-1 = none). Ends with
    # the same id (after union) are one vertex; extraction welds them together.
    tag: Tuple[int, int] = (-1, -1)
    # Dash style (SOLID, DASHED, DASHDOT) and the measured dash and gap lengths in px.
    dash: int = 0
    dash_px: Tuple[float, float] = (0.0, 0.0)
    # Ink tone sampled from the image: TONE_BLACK draws by layer, grey strokes keep
    # their grey (drawings use grey for what is beyond the cut or background).
    tone: int = 0

    def copy(self) -> "Prim":
        return Prim(self.kind, self.w, self.g.copy(), self.score, self.tag, self.dash, self.dash_px, self.tone)


def arc_point(cx: float, cy: float, r: float, t_deg: float) -> np.ndarray:
    t = math.radians(t_deg)
    return np.array([cx + r * math.cos(t), cy + r * math.sin(t)])


def poly_closed(g: np.ndarray) -> bool:
    return len(g) > 2 and float(np.hypot(*(g[0] - g[-1]))) < 1e-6


def prim_endpoints(p: Prim) -> List[np.ndarray]:
    g = p.g
    if p.kind == "poly":
        return [] if poly_closed(g) else [g[0].copy(), g[-1].copy()]
    if p.kind == "line":
        return [g[0:2].copy(), g[2:4].copy()]
    if p.kind == "arc":
        return [arc_point(g[0], g[1], g[2], g[3]), arc_point(g[0], g[1], g[2], g[3] + g[4])]
    return []


def prim_length(p: Prim) -> float:
    g = p.g
    if p.kind == "poly":
        return float(np.hypot(*np.diff(g, axis=0).T).sum())
    if p.kind == "line":
        return float(math.hypot(g[2] - g[0], g[3] - g[1]))
    if p.kind == "arc":
        return float(g[2] * math.radians(g[4]))
    return float(2 * math.pi * g[2])


def prim_sample(p: Prim, step: float = 1.0) -> np.ndarray:
    """Points along a primitive, about `step` px apart, endpoints included."""
    g = p.g
    if p.kind == "poly":
        seg = np.hypot(*np.diff(g, axis=0).T)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        n = max(2, int(math.ceil(cum[-1] / step)) + 1)
        t = np.linspace(0.0, cum[-1], n)
        return np.stack([np.interp(t, cum, g[:, 0]), np.interp(t, cum, g[:, 1])], axis=1)
    if p.kind == "line":
        n = max(2, int(math.ceil(prim_length(p) / step)) + 1)
        t = np.linspace(0.0, 1.0, n)[:, None]
        return g[0:2][None] * (1 - t) + g[2:4][None] * t
    if p.kind == "arc":
        n = max(2, int(math.ceil(prim_length(p) / step)) + 1)
        t = np.radians(np.linspace(g[3], g[3] + g[4], n))
    else:
        n = max(8, int(math.ceil(prim_length(p) / step)))
        t = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    return np.stack([g[0] + g[2] * np.cos(t), g[1] + g[2] * np.sin(t)], axis=1)


def prim_end_dirs(p: Prim) -> List[np.ndarray]:
    """Unit directions leaving each end outwards (the way the primitive would be
    extended), in prim_endpoints order."""
    g = p.g

    def unit(v):
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-9 else np.zeros(2)

    if p.kind == "line":
        u = unit(g[2:4] - g[0:2])
        return [-u, u]
    if p.kind == "arc":
        t0, t1 = math.radians(g[3]), math.radians(g[3] + g[4])
        # angle grows from t0 to t1: the tangent along the arc is (-sin t, cos t)
        return [np.array([math.sin(t0), -math.cos(t0)]), np.array([-math.sin(t1), math.cos(t1)])]
    if p.kind == "poly" and not poly_closed(g):
        def leave(P):
            d = np.linalg.norm(P - P[0], axis=1)
            k = int(np.searchsorted(d, 3.0)) if d[-1] >= 3.0 else len(P) - 1
            return unit(P[0] - P[max(k, 1)])

        return [leave(g), leave(g[::-1])]
    return []


def set_prim_end(p: Prim, k: int, pt: np.ndarray) -> None:
    """Moves end k of a line, arc or open polyline to pt, keeping the other end.

    An arc is re-made through its new ends and its old midpoint; if that turns its
    end order round, the tags swap with it. An arc that would change shape too much
    becomes a three-point polyline.
    """
    pt = np.asarray(pt, np.float64)
    if p.kind == "line":
        p.g[2 * k: 2 * k + 2] = pt
    elif p.kind == "poly":
        p.g[0 if k == 0 else -1] = pt
    elif p.kind == "arc":
        a, b = prim_endpoints(p)
        if k == 0:
            a = pt
        else:
            b = pt
        g = p.g
        m = arc_point(g[0], g[1], g[2], g[3] + g[4] / 2)
        arc = arc_from_3pts(a, m, b)
        if arc is None or arc[2] > 4 * g[2] + 5 or abs(arc[4] - g[4]) > 60:
            p.kind, p.g = "poly", np.array([a, m, b])
            return
        p.g = np.array(arc, np.float64)
        if np.linalg.norm(arc_point(*arc[:4]) - a) > np.linalg.norm(arc_point(*arc[:4]) - b):
            p.tag = (p.tag[1], p.tag[0])


def arc_from_3pts(a, m, b) -> Optional[Tuple[float, float, float, float, float]]:
    """Pixel-space arc through start a, mid m and end b: (cx, cy, r, t0, sweep) or None."""
    (x1, y1), (x2, y2), (x3, y3) = a, m, b
    d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-9:
        return None
    s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    cx = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    cy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    r = math.hypot(x1 - cx, y1 - cy)
    ta = math.degrees(math.atan2(y1 - cy, x1 - cx))
    tm = math.degrees(math.atan2(y2 - cy, x2 - cx))
    tb = math.degrees(math.atan2(y3 - cy, x3 - cx))
    sw_ab = (tb - ta) % 360.0
    sw_am = (tm - ta) % 360.0
    if sw_am <= sw_ab:
        return (cx, cy, r, ta % 360.0, sw_ab)
    return (cx, cy, r, tb % 360.0, 360.0 - sw_ab)


# ----------------------------------------------------------------------------
# Collinear merging of line arrays (used for sources and for post-processing)
# ----------------------------------------------------------------------------


class _UF:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, a: int) -> int:
        p = self.p
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def merge_collinear(
    lines: np.ndarray,
    keys: np.ndarray,
    angle_tol: float = 2.0,
    perp_tol: float = 1.5,
    gap_tol: float = 4.0,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, List[List[int]]]:
    """Merges lines that lie on one straight line with gaps up to gap_tol.

    Only lines with equal key merge. Returns (lines, keys, groups) where groups[i]
    lists the input indices merged into output line i.
    """
    n = len(lines)
    if n == 0:
        return lines.reshape(0, 4), keys[:0], []
    if weights is None:
        weights = np.ones(n)
    d = lines[:, 2:4] - lines[:, 0:2]
    L = np.hypot(d[:, 0], d[:, 1])
    th = np.arctan2(d[:, 1], d[:, 0]) % math.pi
    rho = -np.sin(th) * lines[:, 0] + np.cos(th) * lines[:, 1]
    ab = math.radians(max(angle_tol, 0.5))
    nb = max(1, int(math.pi / ab))
    tb = np.minimum((th / (math.pi / nb)).astype(int), nb - 1)
    rb_size = max(perp_tol * 2.0, 1e-9)
    bins: Dict[Tuple[int, int, int], List[int]] = {}
    for i in range(n):
        bins.setdefault((int(keys[i]), int(tb[i]), int(math.floor(rho[i] / rb_size))), []).append(i)

    cos_tol = math.cos(math.radians(angle_tol))
    uf = _UF(n)
    for i in range(n):
        if L[i] < 1e-9:
            continue
        ui = d[i] / L[i]
        for dt in (-1, 0, 1):
            t2 = tb[i] + dt
            r = rho[i]
            if t2 < 0 or t2 >= nb:
                t2 %= nb
                r = -r
            rc = int(math.floor(r / rb_size))
            for dr in (-1, 0, 1):
                for j in bins.get((int(keys[i]), int(t2), rc + dr), ()):
                    if j <= i or L[j] < 1e-9:
                        continue
                    uj = d[j] / L[j]
                    if abs(float(ui @ uj)) < cos_tol:
                        continue
                    # reference = longer line
                    a, b = (i, j) if L[i] >= L[j] else (j, i)
                    ua = d[a] / L[a]
                    na = np.array([-ua[1], ua[0]])
                    o = lines[a, 0:2]
                    pb1, pb2 = lines[b, 0:2] - o, lines[b, 2:4] - o
                    if abs(pb1 @ na) > perp_tol or abs(pb2 @ na) > perp_tol:
                        continue
                    s1, s2 = sorted((float(pb1 @ ua), float(pb2 @ ua)))
                    gap = max(s1 - L[a], -s2, 0.0)
                    if gap <= gap_tol:
                        uf.union(i, j)

    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)
    out_l, out_k, out_g = [], [], []
    for root, idx in groups.items():
        if len(idx) == 1:
            out_l.append(lines[idx[0]].copy())
            out_k.append(keys[idx[0]])
            out_g.append(idx)
            continue
        out_l.append(_fit_merged(lines[idx], L[idx] * weights[idx]))
        out_k.append(keys[idx[0]])
        out_g.append(idx)
    return np.array(out_l).reshape(-1, 4), np.array(out_k), out_g


def _fit_merged(segs: np.ndarray, w: np.ndarray) -> np.ndarray:
    ref = int(np.argmax(w))
    u0 = segs[ref, 2:4] - segs[ref, 0:2]
    u0 /= max(np.linalg.norm(u0), 1e-12)
    dirs = segs[:, 2:4] - segs[:, 0:2]
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    sign = np.where(dirs @ u0 < 0, -1.0, 1.0)[:, None]
    u = (dirs * sign * w[:, None]).sum(0)
    u /= max(np.linalg.norm(u), 1e-12)
    nrm = np.array([-u[1], u[0]])
    mids = 0.5 * (segs[:, 0:2] + segs[:, 2:4])
    off = float(((mids @ nrm) * w).sum() / max(w.sum(), 1e-12))
    pts = np.concatenate([segs[:, 0:2], segs[:, 2:4]])
    t = pts @ u
    base = nrm * off
    return np.concatenate([base + u * t.min(), base + u * t.max()])


# ----------------------------------------------------------------------------
# Vector metrics
# ----------------------------------------------------------------------------


def _sample_with_class(prims: Sequence[Prim], step: float, W: int, H: int):
    pts, cls = [], []
    for p in prims:
        s = prim_sample(p, step)
        pts.append(s)
        cls.append(np.full(len(s), p.w, dtype=np.int8))
    if not pts:
        return np.zeros((0, 2)), np.zeros(0, dtype=np.int8)
    P = np.concatenate(pts)
    C = np.concatenate(cls)
    m = (P[:, 0] >= 0) & (P[:, 0] <= W - 1) & (P[:, 1] >= 0) & (P[:, 1] <= H - 1)
    return P[m], C[m]


def vector_metrics(
    pred: Sequence[Prim], gt: Sequence[Prim], W: int, H: int, tol: float = 2.0, end_tol: float = 3.0,
    ignore: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compares predicted primitives with ground truth inside a W x H image.

    geom_*: points along the primitives within tol px of the other set, any class.
    cls_*: same, but a point only counts when the nearby primitive has the same weight.
    end_*: endpoints matched one-to-one within end_tol px.
    vend_*: the same for endpoints visible in an image only (free ends, corners,
    junctions): a joint where one stroke just goes on straight, as CAD files often
    have along a wall, is not counted in either set.
    frag: predicted / true number of primitives (1.0 = no fragmentation).
    ignore: (H, W) bool, areas without exact ground truth (rendered text): points and
    endpoints of both sets there, and predicted primitives mostly there, are left out.
    """
    from scipy.spatial import cKDTree

    def ignored(P: np.ndarray) -> np.ndarray:
        if ignore is None or not len(P):
            return np.zeros(len(P), bool)
        xi = np.clip(np.round(P[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(P[:, 1]).astype(int), 0, H - 1)
        return ignore[yi, xi]

    Pp, Cp = _sample_with_class(pred, 1.0, W, H)
    keep = ~ignored(Pp)
    Pp, Cp = Pp[keep], Cp[keep]
    Pg, Cg = _sample_with_class(gt, 1.0, W, H)
    keep = ~ignored(Pg)
    Pg, Cg = Pg[keep], Cg[keep]
    out: Dict[str, float] = {}

    def prf(prefix: str, tp_p: float, n_p: int, tp_g: float, n_g: int) -> None:
        p = tp_p / n_p if n_p else (1.0 if n_g == 0 else 0.0)
        r = tp_g / n_g if n_g else (1.0 if n_p == 0 else 0.0)
        out[prefix + "_p"] = p
        out[prefix + "_r"] = r
        out[prefix + "_f1"] = 2 * p * r / (p + r) if p + r > 0 else 0.0

    if len(Pp) and len(Pg):
        tg = cKDTree(Pg)
        tp = cKDTree(Pp)
        dp, _ = tg.query(Pp, distance_upper_bound=tol + 1e-6)
        dg, _ = tp.query(Pg, distance_upper_bound=tol + 1e-6)
        prf("geom", float((dp <= tol).sum()), len(Pp), float((dg <= tol).sum()), len(Pg))
        tp_p = tp_g = 0.0
        for c in (THICK, MEDIUM, THIN):
            mp, mg = Cp == c, Cg == c
            if mp.any() and mg.any():
                d1, _ = cKDTree(Pg[mg]).query(Pp[mp], distance_upper_bound=tol + 1e-6)
                d2, _ = cKDTree(Pp[mp]).query(Pg[mg], distance_upper_bound=tol + 1e-6)
                tp_p += float((d1 <= tol).sum())
                tp_g += float((d2 <= tol).sum())
        prf("cls", tp_p, len(Pp), tp_g, len(Pg))
    else:
        prf("geom", 0.0, len(Pp), 0.0, len(Pg))
        prf("cls", 0.0, len(Pp), 0.0, len(Pg))

    def ends(prims):
        e = [q for p in prims for q in prim_endpoints(p)]
        if not e:
            return np.zeros((0, 2))
        e = np.array(e)
        m = (e[:, 0] >= 3) & (e[:, 0] <= W - 4) & (e[:, 1] >= 3) & (e[:, 1] <= H - 4)
        return e[m]

    def match_ends(prefix, Ep, Eg):
        Ep, Eg = Ep[~ignored(Ep)], Eg[~ignored(Eg)]
        if not (len(Ep) and len(Eg)):
            prf(prefix, 0.0, len(Ep), 0.0, len(Eg))
            return
        # Coincident endpoints (corners) count once.
        Ep = _unique_points(Ep, 1.0)
        Eg = _unique_points(Eg, 1.0)
        tg = cKDTree(Eg)
        pairs = tg.query_ball_point(Ep, end_tol)
        cand = sorted(
            ((float(np.hypot(*(Ep[i] - Eg[j]))), i, j) for i, js in enumerate(pairs) for j in js)
        )
        used_p, used_g = set(), set()
        for _, i, j in cand:
            if i not in used_p and j not in used_g:
                used_p.add(i)
                used_g.add(j)
        prf(prefix, float(len(used_p)), len(Ep), float(len(used_g)), len(Eg))

    match_ends("end", ends(pred), ends(gt))

    def in_frame(e):
        e = np.asarray(e, np.float64).reshape(-1, 2)
        return e[(e[:, 0] >= 3) & (e[:, 0] <= W - 4) & (e[:, 1] >= 3) & (e[:, 1] <= H - 4)]

    match_ends("vend", in_frame(visible_ends(pred)), in_frame(visible_ends(gt)))

    def inside(p: Prim, skip_ignored: bool = False) -> bool:
        s = prim_sample(p, 4.0)
        s = s[(s[:, 0] >= 0) & (s[:, 0] < W) & (s[:, 1] >= 0) & (s[:, 1] < H)]
        if skip_ignored and len(s):
            return bool((~ignored(s)).mean() >= 0.5)
        return bool(len(s))

    n_gt = sum(1 for p in gt if inside(p))
    n_pr = sum(1 for p in pred if inside(p, True))
    out["n_pred"] = float(n_pr)
    out["n_gt"] = float(n_gt)
    out["frag"] = n_pr / n_gt if n_gt else 0.0
    return out


# Junction types the network marks (one heatmap each): a free stroke end, a corner of
# two strokes, a T (three branches) and a crossing (four or more).
JUNC_END, JUNC_L, JUNC_T, JUNC_X = range(4)
NUM_JUNC = 4
JUNC_NAMES = ("end", "corner", "tee", "cross")


def junction_points(prims: Sequence[Prim], r: float = 1.5, ang: float = 25.0, W: int = 0, H: int = 0):
    """Visible junctions of a drawing in px: (points (n, 2), kinds (n,) of JUNC_*).

    At each stroke end the branches are counted: the end itself, one for every other
    stroke ending there, two for one passing through. 1 branch is a free end, 2 a corner
    (left out when the two run on straight), 3 a T, 4+ a crossing. Two lines crossing
    away from their ends are crossings too (any stroke kinds)."""
    from scipy.spatial import cKDTree

    E, D, own = [], [], []
    for i, p in enumerate(prims):
        for e, d in zip(prim_endpoints(p), prim_end_dirs(p)):
            E.append(np.asarray(e, np.float64))
            D.append(np.asarray(d, np.float64))
            own.append(i)
    pts, kinds = [], []
    if E:
        S, O = [], []
        for i, p in enumerate(prims):
            P = prim_sample(p, 0.5)
            if len(P) >= 2:
                S.append(P)
                O.append(np.full(len(P), i))
        S, O = np.vstack(S), np.concatenate(O)
        ts = cKDTree(S)
        Ea, owna = np.array(E), np.array(own)
        te = cKDTree(Ea)
        cos_t = math.cos(math.radians(ang))
        for e, d, i in zip(E, D, own):
            others = {int(O[k]) for k in ts.query_ball_point(e, r)} - {i}
            dirs = [d]
            for j in others:
                ends_j = [k for k in te.query_ball_point(e, r) if owna[k] == j]
                if ends_j:
                    dirs.append(D[ends_j[0]])
                else:
                    dirs += [None, None]  # passes through: two branches
            n = len(dirs)
            if n == 2 and dirs[1] is not None and float(dirs[0] @ dirs[1]) < -cos_t:
                continue  # one stroke going on straight: not visible
            pts.append(e)
            kinds.append(JUNC_END if n == 1 else JUNC_L if n == 2 else JUNC_T if n == 3 else JUNC_X)
    # strokes crossing between their ends: samples of two strokes on top of each other
    # at an angle, away from any end, clustered into one point per crossing
    S2, O2, T2 = [], [], []
    for i, p in enumerate(prims):
        P = prim_sample(p, 0.5)
        if len(P) < 2:
            continue
        t = np.gradient(P, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        S2.append(P)
        O2.append(np.full(len(P), i))
        T2.append(t)
    if len(S2) >= 2:
        S2, O2, T2 = np.vstack(S2), np.concatenate(O2), np.vstack(T2)
        pr = cKDTree(S2).query_pairs(0.5, output_type="ndarray")
        if len(pr):
            a, b = pr[:, 0], pr[:, 1]
            m = (O2[a] != O2[b]) & (np.abs(np.einsum("ij,ij->i", T2[a], T2[b])) < math.cos(math.radians(ang)))
            C = 0.5 * (S2[a[m]] + S2[b[m]])
            if len(C) and E:
                C = C[cKDTree(np.array(E)).query(C)[0] > r + 1.0]
            if len(C):
                # one point per crossing
                lab = np.full(len(C), -1)
                tc = cKDTree(C)
                for q in range(len(C)):
                    if lab[q] >= 0:
                        continue
                    stack, lab[q] = [q], q
                    while stack:
                        x = stack.pop()
                        for y in tc.query_ball_point(C[x], 1.5):
                            if lab[y] < 0:
                                lab[y] = q
                                stack.append(y)
                for q in np.unique(lab):
                    pts.append(C[lab == q].mean(0))
                    kinds.append(JUNC_X)
    if not pts:
        return np.zeros((0, 2)), np.zeros(0, int)
    P, K = np.array(pts), np.array(kinds)
    if W and H:
        m = (P[:, 0] >= 0) & (P[:, 0] < W) & (P[:, 1] >= 0) & (P[:, 1] < H)
        P, K = P[m], K[m]
    return P, K


def visible_ends(prims: Sequence[Prim], r: float = 1.5, ang: float = 25.0) -> np.ndarray:
    """Endpoints a reader of the image can see: free ends, corners and junctions. An
    end where another stroke nearby runs on within `ang` degrees of its own direction
    (a straight joint between two segments of one line, a segment lying on a longer
    one, a soft bend in a curve drawn as short segments, a line split where another
    crosses it) is left out. (n, 2) px."""
    from scipy.spatial import cKDTree

    E, D, own = [], [], []
    for i, p in enumerate(prims):
        for e, d in zip(prim_endpoints(p), prim_end_dirs(p)):
            E.append(e)
            D.append(d)
            own.append(i)
    if not E:
        return np.zeros((0, 2))
    S, T, O = [], [], []
    for i, p in enumerate(prims):
        P = prim_sample(p, 0.5)
        if len(P) < 2:
            continue
        t = np.gradient(P, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        S.append(P)
        T.append(t)
        O.append(np.full(len(P), i))
    S, T, O = np.vstack(S), np.vstack(T), np.concatenate(O)
    tree = cKDTree(S)
    cos_t = math.cos(math.radians(ang))
    keep = []
    for e, d, i in zip(E, D, own):
        near = [k for k in tree.query_ball_point(e, r) if O[k] != i]
        if not near:
            keep.append(e)  # free end
            continue
        if not any(abs(float(T[k] @ d)) >= cos_t for k in near):
            keep.append(e)  # only strokes at an angle meet it: corner or junction
        # else the line runs on straight past the end (split at a crossing, a T's bar,
        # a joint along a wall): the image cannot show where it was split
    return np.array(keep, np.float64).reshape(-1, 2)


def _unique_points(P: np.ndarray, r: float) -> np.ndarray:
    from scipy.spatial import cKDTree

    if len(P) < 2:
        return P
    t = cKDTree(P)
    keep = np.ones(len(P), bool)
    for i, j in sorted(t.query_pairs(r)):
        if keep[i] and keep[j]:
            keep[j] = False
    return P[keep]


# ----------------------------------------------------------------------------
# Export and preview
# ----------------------------------------------------------------------------

LAYERS = {
    THICK: ("LW-030", 7),
    MEDIUM: ("LW-009", 3),
    THIN: ("LW-005", 8),
}
REGION_LAYERS = {"text": ("VEC-TEXT-REGION", 1)}
TEXT_LINES_LAYER = ("VEC-TEXT-LINES", 9)
PREVIEW_BGR = {THICK: (20, 20, 20), MEDIUM: (0, 140, 0), THIN: (200, 110, 0)}
SVG_COLORS = {THICK: "#000000", MEDIUM: "#008c00", THIN: "#006ec8"}

# Stroke tones (Prim.tone): black draws ByLayer; grey and light grey keep the grey
# a drawing uses for background or beyond-the-cut lines. ACI 8 and 9 are the DXF
# greys; the SVG keeps its weight colours and fades them instead.
TONE_BLACK, TONE_GREY, TONE_LIGHT = 0, 1, 2
TONE_ACI = {TONE_BLACK: 256, TONE_GREY: 8, TONE_LIGHT: 9}
# plot greys darker than the ink they stand for: hairlines at 180 grey disappear
# when the comparison sheet is viewed or downscaled, and the plot must stay legible
TONE_BGR = {TONE_BLACK: (0, 0, 0), TONE_GREY: (110, 110, 110), TONE_LIGHT: (152, 152, 152)}
TONE_OPACITY = {TONE_GREY: 0.55, TONE_LIGHT: 0.3}


def chain_prims(prims: Sequence[Prim], tol: float = 1e-3) -> List[Tuple[List[Tuple[int, bool]], bool]]:
    """Groups primitives that continue each other into chains.

    Where exactly two ends of the same weight meet (within tol) and no other end,
    the two primitives are one chain. Returns [(chain, closed)] where chain lists
    (prim index, reversed) in drawing order; every primitive is in one chain.
    """
    from scipy.spatial import cKDTree

    refs: List[Tuple[int, int]] = []
    pts = []
    for i, p in enumerate(prims):
        for k, e in enumerate(prim_endpoints(p)):
            refs.append((i, k))
            pts.append(e)
    n = len(prims)
    if not pts:
        return [([(i, False)], False) for i in range(n)]
    uf = _UF(len(pts))
    for a, b in cKDTree(np.array(pts)).query_pairs(tol):
        uf.union(a, b)
    node = [uf.find(j) for j in range(len(pts))]
    members: Dict[int, List[int]] = {}
    for j, nd in enumerate(node):
        members.setdefault(nd, []).append(j)
    index = {ref: j for j, ref in enumerate(refs)}

    def partner(i: int, k: int) -> Optional[Tuple[int, int]]:
        m = members[node[index[(i, k)]]]
        if len(m) != 2:
            return None
        oi, ok = refs[m[0] if refs[m[1]] == (i, k) else m[1]]
        if (oi == i or prims[oi].w != prims[i].w or prims[oi].dash != prims[i].dash
                or prims[oi].tone != prims[i].tone):
            return None
        return oi, ok

    used = [False] * n
    out: List[Tuple[List[Tuple[int, bool]], bool]] = []

    def walk(i0: int, rev0: bool) -> None:
        chain, i, rev = [(i0, rev0)], i0, rev0
        used[i0] = True
        while True:
            nx = partner(i, 0 if rev else 1)
            if nx is None:
                out.append((chain, False))
                return
            j, kj = nx
            if j == i0 and kj == (1 if rev0 else 0):
                out.append((chain, True))
                return
            if used[j]:
                out.append((chain, False))
                return
            used[j] = True
            i, rev = j, kj == 1
            chain.append((i, rev))

    has_ends = [len(prim_endpoints(p)) == 2 for p in prims]
    for i in range(n):
        if not has_ends[i]:
            used[i] = True
            out.append(([(i, False)], False))
    for i in range(n):  # chains with a free end
        if used[i]:
            continue
        if partner(i, 0) is None:
            walk(i, False)
        elif partner(i, 1) is None:
            walk(i, True)
    for i in range(n):  # what is left are loops
        if not used[i]:
            walk(i, False)
    return out


def chain_vertices(prims: Sequence[Prim], chain: Sequence[Tuple[int, bool]], closed: bool):
    """Polyline vertices of a chain in pixel space: [(x, y, bulge)], where bulge
    (DXF convention, after the y flip) bends the segment to the next vertex."""
    verts = []
    end = None
    for i, rev in chain:
        p = prims[i]
        g = p.g
        if p.kind == "line":
            a, b = (g[2:4], g[0:2]) if rev else (g[0:2], g[2:4])
            verts.append((a[0], a[1], 0.0))
        elif p.kind == "arc":
            a, b = prim_endpoints(p)
            bulge = math.tan(math.radians(g[4]) / 4.0)
            # t grows clockwise on paper (y down), so start->end is clockwise in DXF
            if rev:
                a, b = b, a
            else:
                bulge = -bulge
            verts.append((a[0], a[1], bulge))
        else:
            P = g[::-1] if rev else g
            verts += [(x, y, 0.0) for x, y in P[:-1]]
            b = P[-1]
        end = b
    if not closed:
        verts.append((end[0], end[1], 0.0))
    return verts


def export_dxf(
    path: str,
    prims: Sequence[Prim],
    height_px: float,
    units_per_px: float = 1.0,
    insunits: int = 0,
    regions: Optional[Dict[str, List[np.ndarray]]] = None,
    texts: Optional[Sequence[Tuple[float, float, float, float, str]]] = None,
    text_prims: Sequence[Prim] = (),
    join: bool = True,
    fills: Sequence[Tuple[np.ndarray, List[np.ndarray], bool]] = (),
    fill_spacing_px: float = 2.5,
    entourage: Sequence[Prim] = (),
    tones: Sequence[Tuple[np.ndarray, int]] = (),
    hatches: Sequence = (),
    washes: Sequence[Tuple[np.ndarray, list, int]] = (),
    tone_rgb: Optional[Dict[int, int]] = None,
    symbols: Sequence[Tuple[str, Sequence[Prim], Sequence[Tuple[np.ndarray, int]],
                            Tuple[float, float, float, float],
                            Sequence[Tuple[float, float]]]] = (),
) -> None:
    """Writes pixel-space primitives to DXF (y flipped up, scaled by units_per_px).

    join: primitives that continue each other end to end become one polyline
    (arcs as bulge segments), as a CAD user would draw them.
    regions: {"text": [polygon (n,2) px]} written as closed polylines on a layer
    that is off.
    texts: (u, v, height_px, angle_px_deg, text) written as TEXT entities.
    text_prims: traced strokes of text, kept on their own layer.
    fills: (exterior, holes, solid) areas in px, written as HATCH on layer VEC-FILL:
    solid, or cross-hatched (ANSI37) with lines fill_spacing_px apart.
    entourage: freehand strokes of people, vehicles, chairs, trees (vec_entourage), on
    layer VEC-ENTOURAGE; tones: their grey shading, (polygon px, grey 0-255) as solid
    HATCH in that grey on VEC-ENTOURAGE-TONE, written first so the strokes lie on top.
    hatches: vec_hatch.Hatch areas, written as HATCH on VEC-HATCH with the standard
    pattern ANSI31 (ANSI37 when cross-hatched) turned to the measured angle, scaled to
    the measured spacing and shifted so its lines run where the drawn ones did.
    symbols: repeated elements (vec_symbol), (name, strokes px, tones, box px,
    placements px): each becomes a BLOCK drawn once, with an INSERT per placement
    on layer VEC-SYMBOL.
    """
    import ezdxf
    from ezdxf import const
    from ezdxf.math import Vec2

    k = float(units_per_px)
    doc = ezdxf.new("R2010", setup=True)
    doc.header["$INSUNITS"] = int(insunits)
    doc.header["$LWDISPLAY"] = 1
    for w, (name, color) in LAYERS.items():
        doc.layers.add(name, color=color, lineweight=WEIGHT_LW[w])
    for key, (name, color) in REGION_LAYERS.items():
        doc.layers.add(name, color=color, lineweight=5).off()
    doc.layers.add("TEXT", color=2, lineweight=9)
    if len(text_prims):
        doc.layers.add(TEXT_LINES_LAYER[0], color=TEXT_LINES_LAYER[1], lineweight=5)
    msp = doc.modelspace()

    def P(x, y):
        return (float(x) * k, float(height_px - y) * k)

    if len(washes):
        # pale grey tone washes (poche, slab bands), under everything else
        doc.layers.add("VEC-TONE", color=9, lineweight=5)
        for poly, holes, grey in washes:
            h = msp.add_hatch(dxfattribs={"layer": "VEC-TONE"})
            h.set_solid_fill(color=9)
            h.rgb = (int(grey), int(grey), int(grey))
            h.paths.add_polyline_path([P(x, y) for x, y in poly], is_closed=True,
                                      flags=const.BOUNDARY_PATH_EXTERNAL)
            for hl in holes:
                h.paths.add_polyline_path([P(x, y) for x, y in hl], is_closed=True,
                                          flags=const.BOUNDARY_PATH_OUTERMOST)
    if len(tones):
        doc.layers.add("VEC-ENTOURAGE-TONE", color=9, lineweight=5)
        for poly, grey in tones:
            h = msp.add_hatch(dxfattribs={"layer": "VEC-ENTOURAGE-TONE"})
            h.set_solid_fill(color=9)
            h.rgb = (int(grey), int(grey), int(grey))
            h.paths.add_polyline_path([P(x, y) for x, y in poly], is_closed=True,
                                      flags=const.BOUNDARY_PATH_EXTERNAL)
    if len(entourage):
        # neutral colour: people and chairs should read like the rest of the drawing
        doc.layers.add("VEC-ENTOURAGE", color=7, lineweight=9)

    prims = list(prims)
    # dashed lines: one linetype per style with the drawing's median dash and gap;
    # each line scales it to its own measured pattern
    lt_period: Dict[int, float] = {}
    for style, name in ((DASHED, "VEC-DASHED"), (DASHDOT, "VEC-DASHDOT")):
        dp = np.array([p.dash_px for p in prims if p.dash == style and p.dash_px[0] > 0])
        if len(dp):
            d, gp = np.median(dp, axis=0) * k
            pat = [d + gp, d, -gp] if style == DASHED else [d + 2 * gp, d, -gp, 0.0, -gp]
            doc.linetypes.add(name, pattern=pat, description="measured from the image")
            lt_period[style] = float(pat[0])

    def attribs(p: Prim, layer: str) -> dict:
        att = {"layer": layer}
        if p.tone:
            att["color"] = TONE_ACI[p.tone]
            if tone_rgb and p.tone in tone_rgb:
                # the drawing's own measured grey: ACI 8/9 misstate pale sheets
                g = int(tone_rgb[p.tone])
                att["true_color"] = (g << 16) | (g << 8) | g
        if p.dash in lt_period:
            att["linetype"] = "VEC-DASHED" if p.dash == DASHED else "VEC-DASHDOT"
            own = (p.dash_px[0] + p.dash_px[1] * (1 if p.dash == DASHED else 2)) * k
            if own > 0:
                att["ltscale"] = float(own / lt_period[p.dash])
        return att

    def emit(target, seq, att_of, Pf, join_seq):
        """Writes primitives to a layout or block, end-to-end runs as one polyline."""
        seq = list(seq)
        singles = []
        if join_seq:
            for chain, closed in chain_prims(seq):
                if len(chain) == 1:
                    singles.append(seq[chain[0][0]])
                    continue
                verts = chain_vertices(seq, chain, closed)
                att = att_of(seq[chain[0][0]])
                pl = target.add_lwpolyline([Pf(x, y) + (b,) for x, y, b in verts],
                                           format="xyb", close=closed, dxfattribs=att)
                if "linetype" in att:
                    pl.dxf.flags |= 128  # linetype generated across vertices
        else:
            singles = seq
        for p in singles:
            att = att_of(p)
            g = p.g
            if p.kind == "poly":
                closed = poly_closed(g)
                pts = g[:-1] if closed else g
                target.add_lwpolyline([Pf(x, y) for x, y in pts], close=closed, dxfattribs=att)
            elif p.kind == "line":
                target.add_line(Pf(g[0], g[1]), Pf(g[2], g[3]), dxfattribs=att)
            elif p.kind == "arc":
                target.add_arc(
                    Pf(g[0], g[1]),
                    float(g[2]) * k,
                    start_angle=float(-(g[3] + g[4])) % 360.0,
                    end_angle=float(-g[3]) % 360.0,
                    dxfattribs=att,
                )
            else:
                target.add_circle(Pf(g[0], g[1]), float(g[2]) * k, dxfattribs=att)

    emit(msp, prims, lambda p: attribs(p, LAYERS[p.w][0]), P, join)
    emit(msp, text_prims, lambda p: attribs(p, TEXT_LINES_LAYER[0]), P, False)
    # freehand entourage strokes come in many short pieces: joined end to end they
    # become polylines a CAD user can still edit
    emit(msp, entourage, lambda p: attribs(p, "VEC-ENTOURAGE"), P, join)
    if len(symbols):
        # repeated elements (vec_symbol): drawn once as a block, inserted per copy,
        # so fixing the block fixes every copy
        doc.layers.add("VEC-SYMBOL", color=7, lineweight=9)
        for name, sprims, stones, box, places in symbols:
            bx0, by1 = float(box[0]), float(box[3])
            blk = doc.blocks.new(name=name)

            def PL(x, y, _bx0=bx0, _by1=by1):
                return (float(x - _bx0) * k, float(_by1 - y) * k)

            for poly, grey in stones:
                h = blk.add_hatch(dxfattribs={"layer": "0"})
                h.set_solid_fill(color=9)
                h.rgb = (int(grey), int(grey), int(grey))
                h.paths.add_polyline_path([PL(x, y) for x, y in poly], is_closed=True,
                                          flags=const.BOUNDARY_PATH_EXTERNAL)

            def att_blk(p, _att=attribs):
                a = _att(p, "0")
                a["lineweight"] = WEIGHT_LW[p.w]
                return a

            emit(blk, sprims, att_blk, PL, join)
            for dx, dy in places:
                msp.add_blockref(name, insert=P(bx0 + dx, by1 + dy),
                                 dxfattribs={"layer": "VEC-SYMBOL"})
    for key, polys in (regions or {}).items():
        layer = REGION_LAYERS[key][0]
        for poly in polys:
            if len(poly) >= 3:
                msp.add_lwpolyline([P(x, y) for x, y in poly], close=True, dxfattribs={"layer": layer})
    for u, v, h, ang, s in texts or ():
        t = msp.add_text(s, height=float(h) * k, rotation=float(-ang) % 360.0, dxfattribs={"layer": "TEXT"})
        t.set_placement(P(u, v))
    if len(fills):
        doc.layers.add("VEC-FILL", color=8, lineweight=5)
        for ext, holes, solid in fills:
            h = msp.add_hatch(dxfattribs={"layer": "VEC-FILL"})
            if solid:
                h.set_solid_fill(color=7)
            else:
                h.dxf.color = 256  # by layer
                h.set_pattern_fill("ANSI37", color=256, scale=max(fill_spacing_px * k / 3.175, 1e-4))
            h.paths.add_polyline_path([P(x, y) for x, y in ext], is_closed=True, flags=const.BOUNDARY_PATH_EXTERNAL)
            for hl in holes:
                h.paths.add_polyline_path([P(x, y) for x, y in hl], is_closed=True,
                                          flags=const.BOUNDARY_PATH_OUTERMOST)
    if len(hatches):
        doc.layers.add("VEC-HATCH", color=8, lineweight=WEIGHT_LW[MEDIUM])
        for hh in hatches:
            ang = (-float(hh.angle)) % 180.0  # y flips up in the DXF
            h = msp.add_hatch(dxfattribs={"layer": "VEC-HATCH", "lineweight": WEIGHT_LW[hh.w]})
            col = TONE_ACI[getattr(hh, "tone", 0)] if getattr(hh, "tone", 0) else 256
            h.dxf.color = col
            if tone_rgb and getattr(hh, "tone", 0) in tone_rgb:
                h.rgb = (int(tone_rgb[hh.tone]),) * 3
            h.set_pattern_fill("ANSI37" if hh.cross else "ANSI31", color=col, angle=(ang - 45.0) % 360.0,
                               scale=max(float(hh.spacing) * k / 3.175, 1e-4))
            # the pattern's lines through a point of a drawn hatch line (each family its own)
            phases = [hh.phase, hh.phase2 if hh.cross and hh.phase2 is not None else hh.phase]
            for ln, ph in zip(h.pattern.lines, phases):
                ln.base_point = Vec2(P(*ph))
            h.paths.add_polyline_path([P(x, y) for x, y in hh.ext], is_closed=True, flags=const.BOUNDARY_PATH_EXTERNAL)
            for hl in hh.holes:
                h.paths.add_polyline_path([P(x, y) for x, y in hl], is_closed=True,
                                          flags=const.BOUNDARY_PATH_OUTERMOST)
    # extents and the opening view, so the drawing shows when the file opens
    allp = [prim_sample(p, 8.0) for p in list(prims) + list(text_prims)]
    for _name, sprims, _stones, _box, places in symbols:
        for dx, dy in places:
            allp += [prim_sample(p, 8.0) + [dx, dy] for p in sprims]
    if allp:
        A = np.vstack(allp)
        x0, y0 = P(A[:, 0].min(), A[:, 1].max())
        x1, y1 = P(A[:, 0].max(), A[:, 1].min())
        msp.dxf.extmin = (x0, y0, 0.0)  # ezdxf copies these to $EXTMIN/$EXTMAX on save
        msp.dxf.extmax = (x1, y1, 0.0)
        doc.set_modelspace_vport(height=1.05 * max(y1 - y0, (x1 - x0) * 0.6, 1e-6),
                                 center=((x0 + x1) / 2, (y0 + y1) / 2))
    doc.saveas(path)


def export_svg(path: str, prims: Sequence[Prim], W: int, H: int, fills=(), tones=(), washes=(),
               tone_rgb=None) -> None:
    widths = {THICK: 2.4, MEDIUM: 1.1, THIN: 0.7}
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
    ]
    if len(washes):
        out.append('<g id="VEC-TONE" stroke="none" fill-rule="evenodd">')
        for poly, holes, grey in washes:
            d = " ".join("M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in np.asarray(ring)) + " Z"
                         for ring in [poly] + list(holes))
            out.append(f'<path d="{d}" fill="rgb({int(grey)},{int(grey)},{int(grey)})"/>')
        out.append("</g>")
    if len(tones):
        out.append('<g id="VEC-ENTOURAGE-TONE" stroke="none">')
        for poly, grey in tones:
            d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in np.asarray(poly)) + " Z"
            out.append(f'<path d="{d}" fill="rgb({int(grey)},{int(grey)},{int(grey)})"/>')
        out.append("</g>")
    if len(fills):
        out.append('<g id="VEC-FILL" stroke="none" fill-rule="evenodd">')
        for ext, holes, solid in fills:
            d = " ".join("M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in ring) + " Z" for ring in [ext] + list(holes))
            out.append(f'<path d="{d}" fill="{"#444444" if solid else "#c8c8c8"}"/>')
        out.append("</g>")
    for w in (THIN, MEDIUM, THICK):
        out.append(
            f'<g id="{LAYERS[w][0]}" stroke="{SVG_COLORS[w]}" stroke-width="{widths[w]}" '
            'fill="none" stroke-linecap="round">'
        )
        for p in prims:
            if p.w != w:
                continue
            g = p.g
            if tone_rgb and p.tone in tone_rgb:
                gv = int(tone_rgb[p.tone])
                fade = f' stroke="rgb({gv},{gv},{gv})"'
            else:
                fade = f' stroke-opacity="{TONE_OPACITY[p.tone]}"' if p.tone in TONE_OPACITY else ""
            if p.dash and p.dash_px[0] > 0:
                d, gp = p.dash_px
                arr = f"{d:.1f} {gp:.1f}" if p.dash == DASHED else f"{d:.1f} {gp:.1f} 0.1 {gp:.1f}"
                if p.kind == "line":
                    out.append(f'<line x1="{g[0]:.2f}" y1="{g[1]:.2f}" x2="{g[2]:.2f}" y2="{g[3]:.2f}" '
                               f'stroke-dasharray="{arr}"{fade}/>')
                    continue
            if p.kind == "poly":
                pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in g)
                out.append(f'<polyline points="{pts}"{fade}/>')
            elif p.kind == "line":
                out.append(f'<line x1="{g[0]:.2f}" y1="{g[1]:.2f}" x2="{g[2]:.2f}" y2="{g[3]:.2f}"{fade}/>')
            elif p.kind == "arc":
                a = arc_point(g[0], g[1], g[2], g[3])
                b = arc_point(g[0], g[1], g[2], g[3] + g[4])
                large = 1 if g[4] > 180 else 0
                out.append(
                    f'<path d="M {a[0]:.2f} {a[1]:.2f} A {g[2]:.2f} {g[2]:.2f} 0 {large} 1 {b[0]:.2f} {b[1]:.2f}"{fade}/>'
                )
            else:
                out.append(f'<circle cx="{g[0]:.2f}" cy="{g[1]:.2f}" r="{g[2]:.2f}"{fade}/>')
        out.append("</g>")
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def draw_prims(
    canvas: np.ndarray, prims: Iterable[Prim], thickness: Optional[Dict[int, int]] = None, color=None
) -> np.ndarray:
    """Draws primitives on a BGR canvas (in place) for previews."""
    import cv2

    th = thickness or {THICK: 2, MEDIUM: 1, THIN: 1}
    sh = 4
    f = float(1 << sh)
    for p in prims:
        col = color if color is not None else PREVIEW_BGR[p.w]
        g = p.g
        if p.kind == "line" and p.dash and p.dash_px[0] > 0:
            d, gp = p.dash_px
            pat = [(d, True), (gp, False)] if p.dash == DASHED else [(d, True), (gp, False), (0.8, True), (gp, False)]
            u = g[2:4] - g[0:2]
            L = float(np.linalg.norm(u))
            u = u / max(L, 1e-9)
            t, i = 0.0, 0
            while t < L:
                ln, on = pat[i % len(pat)]
                if on:
                    a, b = g[0:2] + u * t, g[0:2] + u * min(t + max(ln, 0.8), L)
                    cv2.line(canvas, tuple(np.round(a * f).astype(int)), tuple(np.round(b * f).astype(int)),
                             col, th[p.w], cv2.LINE_AA, sh)
                t += ln
                i += 1
            continue
        if p.kind == "poly":
            cv2.polylines(canvas, [np.round(g * f).astype(np.int32)], False, col, th[p.w], cv2.LINE_AA, sh)
        elif p.kind == "line":
            cv2.line(
                canvas,
                (int(round(g[0] * f)), int(round(g[1] * f))),
                (int(round(g[2] * f)), int(round(g[3] * f))),
                col,
                th[p.w],
                cv2.LINE_AA,
                sh,
            )
        elif p.kind == "arc":
            cv2.ellipse(
                canvas,
                (int(round(g[0] * f)), int(round(g[1] * f))),
                (int(round(g[2] * f)), int(round(g[2] * f))),
                0.0,
                float(g[3]),
                float(g[3] + g[4]),
                col,
                th[p.w],
                cv2.LINE_AA,
                sh,
            )
        else:
            cv2.circle(
                canvas,
                (int(round(g[0] * f)), int(round(g[1] * f))),
                int(round(g[2] * f)),
                col,
                th[p.w],
                cv2.LINE_AA,
                sh,
            )
    return canvas
