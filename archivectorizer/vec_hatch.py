"""Hatching traced as loose lines -> CAD hatch objects.

The network traces a hatched area (concrete in section, ANSI31 lines) as dozens of
separate parallel lines. A CAD user draws it as one HATCH: a boundary plus a pattern
with an angle and a spacing. find_hatches finds such areas among the traced lines:

1. straight solid lines are grouped by direction (families from a length-weighted
   angle histogram);
2. within a family, lines that sit next to each other across the direction (their
   extents overlap) join into combs; a comb is kept when its spacing is even;
3. the area around a comb is the face the other lines enclose (the comb's own lines
   left out), found by flood fill on a raster of the remaining lines;
4. the comb must cover that face (closed outline): a face that leaks into the paper
   around it is not hatched, and its lines stay as they are.

Each accepted face gives a Hatch (boundary, angle, spacing, phase, cross for two
families at right angles); its lines and short debris inside it leave the primitives.
hatch_prims draws a Hatch back as line primitives for previews and coverage checks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from archivectorizer.vec_core import SOLID, THICK, Prim, prim_length, prim_sample


@dataclass(eq=False)
class Hatch:
    ext: np.ndarray  # boundary (n, 2), working px
    holes: List[np.ndarray]
    angle: float  # line direction in image px (y down), degrees in [0, 180)
    spacing: float  # px between lines
    phase: Tuple[float, float]  # a point (px) on one of the lines
    w: int  # weight class of the traced lines
    cross: bool = False  # a second family at angle + 90
    phase2: Optional[Tuple[float, float]] = None
    n_lines: int = 0
    tone: int = 0  # ink tone of the traced lines (vec_core TONE_*)
    removed: List[int] = field(default_factory=list)
    mask: Optional[np.ndarray] = None  # transient, while finding
    crossed: bool = False  # transient: lines at right angles run through it (cross hatching)


class _UF:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def _families(th: np.ndarray, L: np.ndarray, min_weight: float) -> List[Tuple[float, np.ndarray]]:
    """Direction families: peaks of the length-weighted angle histogram (0.5 deg bins,
    smoothed 1 deg) and the lines within tolerance of each (short lines get more)."""
    nb = 360
    hist = np.bincount(np.round(th * 2).astype(int) % nb, weights=np.minimum(L, 60.0), minlength=nb)
    k = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    sm = np.convolve(np.r_[hist[-6:], hist, hist[:6]], k / k.sum(), mode="same")[6:-6]
    peaks = [i for i in range(nb) if sm[i] >= sm[i - 1] and sm[i] > sm[(i + 1) % nb] and sm[i] >= min_weight]
    peaks.sort(key=lambda i: -sm[i])
    tol = np.clip(np.degrees(np.arctan2(4.0, np.maximum(L, 1.0))), 3.0, 8.0)
    taken = np.zeros(len(th), bool)
    out = []
    for i in peaks[:12]:
        a = i / 2.0
        d = np.abs((th - a + 90.0) % 180.0 - 90.0)
        m = (d <= tol) & ~taken
        if m.sum() >= 3:
            taken |= m
            out.append((a, np.nonzero(m)[0]))
    return out


def _combs(g: np.ndarray, a_deg: float, gmin: float, gmax: float, min_lines: int) -> List[Tuple[np.ndarray, float]]:
    """Groups of lines (indices into g) of one direction that sit side by side at an
    even spacing: (indices, spacing px)."""
    a = math.radians(a_deg)
    d, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    mid = 0.5 * (g[:, 0:2] + g[:, 2:4])
    rho = mid @ n
    t = np.sort(np.stack([g[:, 0:2] @ d, g[:, 2:4] @ d], 1), axis=1)
    order = np.argsort(rho)
    uf = _UF(len(g))
    for ii, i in enumerate(order):
        for j in order[ii + 1:]:
            dr = rho[j] - rho[i]
            if dr > gmax:
                break
            if dr < gmin:
                continue
            if t[j, 0] <= t[i, 1] + 2.0 and t[i, 0] <= t[j, 1] + 2.0:
                uf.union(i, j)
                break  # nearest overlapping neighbour across the direction
    groups = {}
    for i in range(len(g)):
        groups.setdefault(uf.find(i), []).append(i)
    out = []
    for idx in groups.values():
        idx = np.array(idx)
        r = np.sort(rho[idx])
        # pieces of one broken hatch line share a rho
        u = [r[0]]
        for v in r[1:]:
            if v - u[-1] > gmin:
                u.append(v)
        if len(u) < min_lines:
            continue
        gaps = np.diff(u)
        s = float(np.median(gaps))
        even = np.abs(gaps / s - np.round(gaps / s)) < 0.3
        if float(np.mean(even & (gaps < 2.6 * s))) < 0.7:
            continue
        out.append((idx, s))
    return out


def _gaps(g: np.ndarray, a_deg: float, gmin: float, gmax: float) -> np.ndarray:
    """Per line of one direction, the distance across to the nearest line beside it
    (extents overlapping), inf if none within gmax: the local spacing, so that a
    dense band and a sparse hatch of the same angle side by side keep their own."""
    a = math.radians(a_deg)
    d, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    rho = 0.5 * (g[:, 0:2] + g[:, 2:4]) @ n
    t = np.sort(np.stack([g[:, 0:2] @ d, g[:, 2:4] @ d], 1), axis=1)
    order = np.argsort(rho)
    out = np.full(len(g), np.inf)
    for ii, i in enumerate(order):
        for j in order[ii + 1:]:
            dr = rho[j] - rho[i]
            if dr > gmax:
                break
            if dr < gmin:
                continue
            if t[j, 0] <= t[i, 1] + 2.0 and t[i, 0] <= t[j, 1] + 2.0:
                out[i] = min(out[i], dr)
                out[j] = min(out[j], dr)
                break
    return out


def _face_polygon(face: np.ndarray, grow: int, eps: float):
    """Outline and holes (px) of a face mask grown to the middle of its walls."""
    m = cv2.dilate(face.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2))
    cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return None
    hier = hier[0]
    best = max((k for k in range(len(cs)) if hier[k][3] == -1), key=lambda k: cv2.contourArea(cs[k]), default=None)
    if best is None:
        return None
    ext = cv2.approxPolyDP(cs[best], eps, True).reshape(-1, 2).astype(np.float64)
    holes, j = [], hier[best][2]
    while j != -1:
        if cv2.contourArea(cs[j]) >= 30:
            hh = cv2.approxPolyDP(cs[j], eps, True).reshape(-1, 2).astype(np.float64)
            if len(hh) >= 3:
                holes.append(hh)
        j = hier[j][0]
    return (ext, holes) if len(ext) >= 3 else None


def _chord(p: Prim) -> Optional[np.ndarray]:
    """(x1, y1, x2, y2) of a primitive that is a straight stroke: a line, or a polyline
    or arc that strays under 2.5 px (5% of its length) from its chord, as hatch lines
    traced slightly wavy come out."""
    if p.kind == "line":
        return np.asarray(p.g, dtype=np.float64)
    if p.kind == "poly":
        P = np.asarray(p.g, dtype=np.float64)
        a, b = P[0], P[-1]
    elif p.kind == "arc":
        cx, cy, r, t0, sw = p.g
        if abs(sw) > 60.0:
            return None
        P = prim_sample(p, 2.0)
        a, b = P[0], P[-1]
    else:
        return None
    d = b - a
    L = float(np.hypot(*d))
    if L < 3.0:
        return None
    dev = np.abs((P[:, 0] - a[0]) * d[1] - (P[:, 1] - a[1]) * d[0]) / L
    return np.r_[a, b] if float(dev.max()) <= max(2.5, 0.05 * L) else None


def _even(chord, ids, a_deg: float, min_lines: int, gmin: float = 1.2) -> Optional[float]:
    """Spacing of the lines ids (direction a) if they are at least min_lines distinct
    lines at an even spacing (gaps whole multiples of it, missing lines allowed), else None."""
    if len(ids) < min_lines:
        return None
    a = math.radians(a_deg)
    n = np.array([-math.sin(a), math.cos(a)])
    r = np.sort([0.5 * float((chord[i][0] + chord[i][2]) * n[0] + (chord[i][1] + chord[i][3]) * n[1]) for i in ids])
    u = [r[0]]
    for v in r[1:]:
        if v - u[-1] > gmin:
            u.append(v)
    if len(u) < min_lines:
        return None
    gaps = np.diff(u)
    s = float(np.median(gaps))
    even = (np.abs(gaps / s - np.round(gaps / s)) < 0.3) & (gaps < 2.6 * s)
    return s if float(np.mean(even)) >= 0.7 else None


def _fit(chord, lines, a_deg: float, s: float, fix: bool = False):
    """(angle, spacing, a point on one line) of the one grid that fits all the lines
    best: taken from one line and a median gap, the pattern drifts off the far lines
    of a long area. fix: keep angle and spacing, fit the offset only (the second
    family of a cross hatch is the first turned by 90 degrees)."""
    G = np.array([chord[i] for i in lines], np.float64)
    dv = G[:, 2:4] - G[:, 0:2]
    L = np.maximum(np.hypot(dv[:, 0], dv[:, 1]), 1.0)
    if not fix:
        th = np.degrees(np.arctan2(dv[:, 1], dv[:, 0])) % 180.0
        d = (th - a_deg + 90.0) % 180.0 - 90.0
        ok = np.abs(d) < 3.0
        if ok.sum() >= 2:
            a_deg = (a_deg + float(np.average(d[ok], weights=L[ok]))) % 180.0
        # drawn hatch angles are round (45, 30, 0 ...): within 0.75 deg of a 7.5 deg
        # step the rest is tracing noise (the straightening pass snaps lines alike)
        r = round(a_deg / 7.5) * 7.5
        if abs(a_deg - r) <= 0.75:
            a_deg = r % 180.0
    a = math.radians(a_deg)
    n = np.array([-math.sin(a), math.cos(a)])
    mid = 0.5 * (G[:, 0:2] + G[:, 2:4])
    rho = mid @ n
    j = int(np.argmax(L))  # the longest line anchors the grid
    c, sp = float(rho[j]), float(s)

    def refine(c, sp, sel, rounds):
        for _ in range(rounds):
            k = np.round((rho - c) / sp)
            r = rho - c - k * sp
            ok = sel & (np.abs(r) < 0.35 * sp)
            if not ok.any():
                break
            w = np.sqrt(L[ok])
            if fix or len(np.unique(k[ok])) < 3:
                c += float(np.average(r[ok], weights=w))
            else:
                sol = np.linalg.lstsq(np.stack([np.ones(int(ok.sum())), k[ok]], 1) * w[:, None], rho[ok] * w,
                                      rcond=None)[0]
                if not 0.8 * s < sol[1] < 1.25 * s:
                    break
                c, sp = float(sol[0]), float(sol[1])
        return c, sp

    # outward from the anchor line, the window doubling: a median gap 1% off is a
    # whole spacing off 100 lines away, where rounding would put lines on the wrong
    # grid line (a large earth hatch slipped twice and was drawn between its lines)
    R = 8.0 * sp
    while not fix:
        near = np.abs(rho - c) <= R
        c, sp = refine(c, sp, near, 2)
        if near.all():
            break
        R *= 2.0
    c, sp = refine(c, sp, np.ones(len(rho), bool), 3)
    pt = mid[j] + (c - rho[j]) * n
    return float(a_deg), float(sp), (float(pt[0]), float(pt[1]))


def _clear_ahead(p: np.ndarray, u: np.ndarray, paper: np.ndarray, s: float) -> bool:
    """Only paper ahead of a line end for two spacings (or the image edge), past the
    line's own ink running on for at most half a spacing: the end of hatching that
    just stops (earth cut off at the sheet margin). A line that stops short of a frame
    meets the frame's ink within that."""
    H, W = paper.shape
    tail, seen = 0.5 * s + 1.0, False
    for t in np.arange(1.0, 2.0 * s + 1.0):
        x, y = np.round(p + t * u).astype(int)
        if not (0 <= x < W and 0 <= y < H):
            return True
        if paper[y, x]:
            seen = True
        elif seen or t > tail:
            return False
    return True


def _spanning(chord, lines, mask: np.ndarray, s: float, paper: Optional[np.ndarray] = None) -> float:
    """Share of the lines that run across the area from edge to edge: a little past
    each end is outside it (the lines lie inside it already, they voted for it).
    Hatching of a narrow band (a wall in plan, a thin slab) is short lines from one
    side to the other; short strokes that stop inside an area are not. paper (open
    areas, whose outline is the lines' own extent): an end with only paper ahead of
    it counts as reaching the edge too."""
    H, W = mask.shape
    beyond = max(4.0, 0.5 * s)
    n = 0
    for i in lines:
        x1, y1, x2, y2 = chord[i]
        d = np.array([x2 - x1, y2 - y1], dtype=np.float64)
        L = float(np.hypot(*d))
        if L < 1.0:
            continue
        u = d / L
        ok = True
        for p, sg in ((np.array([x1, y1]), -1.0), (np.array([x2, y2]), 1.0)):
            qx, qy = np.round(p + sg * beyond * u).astype(int)
            out = not (0 <= qx < W and 0 <= qy < H) or not mask[qy, qx]
            if not out and paper is not None:
                out = _clear_ahead(p, sg * u, paper, s)
            ok = ok and out
        n += int(ok)
    return n / max(len(lines), 1)


def _poly_spans(chord, lines, poly, s: float, shape, paper: Optional[np.ndarray] = None) -> float:
    """_spanning measured on a hatch boundary (outline and holes)."""
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(poly[0]).astype(np.int32)], 1)
    for hh in poly[1]:
        cv2.fillPoly(m, [np.round(hh).astype(np.int32)], 0)
    return _spanning(chord, lines, m > 0, s, paper)


# share of a hatch's lines that must run from edge to edge of its boundary: in a
# hatched area they do (0.57-0.95 measured), while a grille or louvres that stop short
# of a frame fill only part of the face around them (0.00-0.08)
MIN_SPAN = 0.4


def _open_hatches(chord, prims, lines, face, cov, a, s, min_lines, used, eps, other_dir, paper=None, verbose=False):
    """Hatches for comb lines in a face that is not closed: the strips the lines cover,
    each smoothed on its own (so it cannot reach over a drawn line into the next area)
    and kept inside the face. other_dir: midpoints and directions (n, 3) of lines of
    other diagonal hatch directions; an open area with them right beside it is a
    pattern of alternating blocks (earth) and stays lines, while lines at right angles
    running through it make it cross hatching (crossed, joined with its partner later)."""
    H, W = face.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats((cov & face).astype(np.uint8), connectivity=4)
    out = []
    for j in range(1, n):
        mine = []
        for i in lines:
            if i in used:
                continue
            x1, y1, x2, y2 = chord[i]
            mx, my = min(max(int(round(0.5 * (x1 + x2))), 0), W - 1), min(max(int(round(0.5 * (y1 + y2))), 0), H - 1)
            if lab[my, mx] == j:
                mine.append(i)
        # open areas need more evidence: at least 6 lines, each several spacings long
        # (zigzag insulation and other short-stroke patterns stay lines)
        if len(mine) < max(min_lines, 6):
            continue
        sj = _even(chord, mine, a, max(min_lines, 6))
        if sj is None:
            if verbose:
                print(f"   open {a:5.1f} deg, {len(mine)} lines, box {tuple(int(v) for v in st[j, :4])}: spacing uneven")
            continue
        why = f"   open {a:5.1f} deg, {len(mine)} lines, spacing {sj:.1f}, box {tuple(int(v) for v in st[j, :4])}" 
        if st[j, cv2.CC_STAT_AREA] < (min_lines * sj) ** 2 * 0.5:
            if verbose:
                print(why, "small")
            continue
        k = 2 * int(math.ceil(sj)) + 1
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        x, y, w, h = st[j, :4]
        x0, y0, x1, y1 = max(x - k, 0), max(y - k, 0), min(x + w + k, W), min(y + h + k, H)
        sub = (lab[y0:y1, x0:x1] == j).astype(np.uint8)
        sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, ker).astype(bool) & face[y0:y1, x0:x1]
        comp = np.zeros((H, W), bool)
        comp[y0:y1, x0:x1] = sub
        # lines several spacings long, or shorter lines that cross a narrow band
        lens = [float(np.hypot(chord[i][2] - chord[i][0], chord[i][3] - chord[i][1])) for i in mine]
        ml = float(np.median(lens))
        if ml < 3.0 * sj and not (ml >= 1.4 * sj and _spanning(chord, mine, comp, sj) >= 0.7):
            if verbose:
                print(why, f"too short (median {ml:.0f} px)")
            continue
        if len(other_dir):
            # grown by about a spacing without crossing drawn lines: blocks of another
            # direction right beside it (no line between) make it an alternating pattern
            fb = face[y0:y1, x0:x1]
            grown = sub.copy()
            for _ in range(int(math.ceil(sj))):
                grown = cv2.dilate(grown.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & fb
            ox = np.round(other_dir[:, 0]).astype(int) - x0
            oy = np.round(other_dir[:, 1]).astype(int) - y0
            m = (ox >= 0) & (oy >= 0) & (ox < x1 - x0) & (oy < y1 - y0)
            perp = np.abs(np.abs((other_dir[m, 2] - a + 90.0) % 180.0 - 90.0) - 90.0) < 8.0
            inside = sub[oy[m], ox[m]]
            beside = grown[oy[m], ox[m]] & ~inside
            n_through, n_beside = int((inside & perp).sum()), int(beside.sum())
            crossed = n_through >= max(4, 0.3 * len(mine)) and n_beside < max(3, 0.5 * n_through)
            # blocks of another direction in numbers comparable to this one make an
            # alternating pattern (earth); a few stray lines in a big field do not
            if not crossed and int(grown[oy[m], ox[m]].sum()) >= max(3, 0.15 * len(mine)):
                if verbose:
                    print(why, f"other directions beside it ({int(grown[oy[m], ox[m]].sum())} lines)")
                continue
        else:
            crossed = False
        poly = _face_polygon(comp, 1, max(eps, 0.4 * sj))
        if poly is None:
            continue
        sp = _poly_spans(chord, mine, poly, sj, (H, W), paper)
        if sp < MIN_SPAN:
            if verbose:
                print(why, f"lines stop short of the area's edges ({sp:.2f} run across)")
            continue
        ws = [prims[i].w for i in mine]
        tn = [prims[i].tone for i in mine]
        af, sf, ph = _fit(chord, mine, a, sj)
        out.append(Hatch(poly[0], poly[1], af, sf, ph,
                         int(max(set(ws), key=ws.count)), n_lines=len(mine), removed=mine, mask=comp, crossed=crossed,
                         tone=int(max(set(tn), key=tn.count))))
    return out


def find_hatches(prims: Sequence[Prim], shape: Tuple[int, int], f: float = 1.0, min_lines: int = 4,
                 min_cover: float = 0.8, max_face_share: float = 0.25, image: Optional[np.ndarray] = None,
                 min_paper: float = 0.25, verbose: bool = False) -> Tuple[List[Prim], List[Hatch]]:
    """(primitives left, hatches) for traced primitives in working px; f is the
    enlargement of the input (spacings scale with it). image (gray, same size): an
    area is hatching only where paper shows between its lines (min_paper of it), so a
    solid grey band traced as stacked lines stays what it is."""
    H, W = shape
    prims = list(prims)
    # any dash style (hatch lines broken where other lines cross them read as dashed),
    # and wavy traces of straight strokes by their chord
    chord = {}
    for i, p in enumerate(prims):
        c = _chord(p)
        if c is not None and math.hypot(c[2] - c[0], c[3] - c[1]) >= 3.0:
            chord[i] = c
    cand = sorted(chord)
    if len(cand) < min_lines:
        return prims, []
    g = np.array([chord[i] for i in cand], dtype=np.float64)
    dv = g[:, 2:4] - g[:, 0:2]
    L = np.hypot(dv[:, 0], dv[:, 1])
    th = np.degrees(np.arctan2(dv[:, 1], dv[:, 0])) % 180.0
    gmin = 1.2
    diag_combs, axis_combs = [], []  # (family id, family angle, candidate positions, spacing)
    diag_lines = set()  # every line of a diagonal direction that has hatching
    diag_dir = {}  # those lines' direction family angle
    gap = {}  # local spacing of each line of a hatched direction
    for fid, (a, fam) in enumerate(_families(th, L, min_weight=6.0 * min_lines)):
        axis = min(abs((a + 45.0) % 90.0 - 45.0), 90.0 - abs((a + 45.0) % 90.0 - 45.0)) < 3.0
        # axis-parallel combs (stair treads, louvres, seat rows) only when dense
        gmax = (7.0 if axis else 24.0) * max(f, 1.0)
        found = _combs(g[fam], a, gmin, gmax, min_lines)
        if found:
            gap.update(zip((int(cand[k]) for k in fam), _gaps(g[fam], a, gmin, gmax)))
        if axis:
            axis_combs += [(fid, a, fam[idx], sp) for idx, sp in found]
        elif found:
            # every line of the direction votes; evenness is judged per area
            diag_combs.append((fid, a, fam, float(np.median([sp for _, sp in found]))))
        if found and not axis:
            # a diagonal direction with hatching is hatching all over: its other lines
            # (broken, off the comb's spacing) must not cut hatched areas apart either
            diag_lines.update(int(cand[k]) for k in fam)
            diag_dir.update((int(cand[k]), a) for k in fam)
    if not diag_combs and not axis_combs:
        return prims, []

    kc = 2 * int(round(1.5 * max(f, 1.0))) + 1
    short = 2.5 * max(f, 1.0)
    paper = None
    if image is not None and image.shape[:2] == (H, W):
        level = float(np.percentile(image, 90))
        paper = image > level - 40.0
    paper_near = cv2.blur(paper.astype(np.float32), (7, 7)) if paper is not None else None

    def accept(mask, lines, s, a, tol=1.0):
        """Common tests of a hatch area: lines several spacings long, paper between them.
        tol: outline tolerance of the raggedness test (open areas: their free edges are
        the lines' rounded ends, a pixel of jag every spacing)."""
        lens = [float(np.hypot(chord[i][2] - chord[i][0], chord[i][3] - chord[i][1])) for i in lines]
        ml = float(np.median(lens))
        if ml < 2.5 * s:
            sp = _spanning(chord, lines, mask, s) if ml >= 1.4 * s else 0.0
            if sp < 0.7:
                if verbose:
                    print(f"   area {a:5.1f} deg, {len(lines)} lines: lines short (median {ml:.0f} px, spacing {s:.1f}, "
                          f"{sp:.2f} across)")
                return False
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cs:
            c = max(cs, key=cv2.contourArea)
            per = cv2.arcLength(c, True)
            nv = len(cv2.approxPolyDP(c, tol, True))
            (_, _), (rw, rh), ra = cv2.minAreaRect(c)
            longa = (ra if rw >= rh else ra + 90.0) % 180.0
            elong = max(rw, rh) / max(min(rw, rh), 1.0)
            # a ragged outline (100 px of it turning more than 6 times) is a gap in
            # clutter (traced texture, honeycomb), not an area someone hatched
            if per > 0 and 100.0 * nv / per > 6.0:
                if verbose:
                    print(f"   area {a:5.1f} deg, {len(lines)} lines: ragged outline ({100.0 * nv / per:.1f} turns per 100 px)")
                return False
            # lines along a long band are its layers or a grey band traced as strokes;
            # hatching crosses the band
            if elong >= 3.0 and abs((longa - a + 90.0) % 180.0 - 90.0) < 10.0:
                if verbose:
                    print(f"   area {a:5.1f} deg, {len(lines)} lines: lines run along the band")
                return False
        if paper is not None:
            inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            ps = float(paper[inner].mean()) if inner.any() else 0.0
            if ps < min_paper:
                if verbose:
                    print(f"   area {a:5.1f} deg, {len(lines)} lines: no paper between the lines ({ps:.2f})")
                return False
        return True

    def faces(exclude):
        """Labels of the plane cut by every primitive not excluded (gaps between line
        ends closed) and the area of each label."""
        walls = np.zeros((H, W), np.uint8)
        for i, p in enumerate(prims):
            if i in exclude or prim_length(p) < short:
                continue
            pts = np.round(prim_sample(p, 1.0)).astype(np.int32)
            if len(pts) >= 2:
                cv2.polylines(walls, [pts.reshape(-1, 1, 2)], False, 1, 2)
        walls = cv2.morphologyEx(walls, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
        n, lab = cv2.connectedComponents((walls == 0).astype(np.uint8), connectivity=4)
        return lab, np.bincount(lab.ravel(), minlength=n)

    # diagonal hatching shares one map; each axis-parallel comb gets its own, without
    # its lines only (other stacked lines stay outlines)
    maps = [(diag_lines, diag_combs)] if diag_combs else []
    maps += [(diag_lines | set(int(cand[k]) for k in c[2]), [c]) for c in axis_combs]

    hatches: List[Hatch] = []
    used = set()
    hmask = np.zeros((H, W), bool)
    for mi, (exclude, combs) in enumerate(maps):
        lab, area = faces(exclude)
        # each comb line votes for the face under its quarter points; votes pool per
        # (face, direction family) over the map's combs
        votes = {}
        for fid, a, pos, sp in combs:
            for k in pos:
                i = int(cand[k])
                x1, y1, x2, y2 = chord[i]
                labs = [lab[min(max(int(round(y1 + q * (y2 - y1))), 0), H - 1),
                            min(max(int(round(x1 + q * (x2 - x1))), 0), W - 1)] for q in (0.25, 0.5, 0.75)]
                labs = [l for l in labs if l > 0]
                if labs:
                    v = votes.setdefault((max(set(labs), key=labs.count), fid), {"a": a, "lines": [], "s": []})
                    v["lines"].append(i)
                    v["s"].append(sp)
        face_hatch = {}
        open_cands = []
        for (F, fid), v in sorted(votes.items(), key=lambda kv: -len(kv[1]["lines"])):
            lines, a, s = [i for i in v["lines"] if i not in used], v["a"], float(np.median(v["s"]))
            if len(lines) < min_lines:
                continue
            se = _even(chord, lines, a, min_lines) if mi == 0 and diag_combs else s
            if se is not None:
                s = se  # the area's own spacing (one direction can be hatched densely here, sparsely there)
            face = lab == F
            if (face & hmask).sum() > 0.2 * area[F]:
                continue  # hatched from another map already
            cov = np.zeros((H, W), np.uint8)
            for i in lines:
                x1, y1, x2, y2 = chord[i]
                # the area's spacing, but where that is a grey tone (lines packed tight) a
                # sparser hatch of the same angle beside it keeps its own spacing
                gi = gap.get(i, np.inf)
                wi = gi if s < 2.5 * max(f, 1.0) and np.isfinite(gi) and gi > 2.0 * s else s
                cv2.line(cov, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 1,
                         max(2, int(math.ceil(wi)) + 1))
            cov = cov.astype(bool)
            c = float((cov & face).sum()) / max(float(area[F]), 1.0)
            big = area[F] > max_face_share * H * W
            if verbose:
                print(f"   family {a:5.1f} deg, spacing {s:5.1f} px, {len(lines)} lines, face {area[F]} px "
                      f"({area[F] / (H * W):.2f} of the image), cover {c:.2f}")
            if big or c < min_cover or se is None:
                # an area left open (the section cut off, an outline not drawn): diagonal
                # hatching ends where its lines end, so its lines' extent closes it
                if mi == 0 and diag_combs:
                    od = np.array([[0.5 * (chord[i][0] + chord[i][2]), 0.5 * (chord[i][1] + chord[i][3]), da]
                                   for i, da in diag_dir.items() if abs((da - a + 90.0) % 180.0 - 90.0) > 8.0]).reshape(-1, 3)
                    if paper_near is not None and len(od):
                        # lines packed into a grey tone (no paper between them) are a fill, not blocks of hatching
                        qx = np.clip(np.round(od[:, 0]).astype(int), 0, W - 1)
                        qy = np.clip(np.round(od[:, 1]).astype(int), 0, H - 1)
                        od = od[paper_near[qy, qx] >= 0.25]
                    open_cands += _open_hatches(chord, prims, lines, face, cov, a, s, min_lines, used,
                                                eps=max(1.0, 0.4 * s), other_dir=od, paper=paper, verbose=verbose)
                continue
            if not accept(face, lines, s, a):
                continue
            ws = [prims[i].w for i in lines]
            w = max(set(ws), key=ws.count)
            if F in face_hatch:
                h0 = face_hatch[F]
                da = abs((a - h0.angle + 90.0) % 180.0 - 90.0)
                if not h0.cross and abs(da - 90.0) < 8.0 and 0.7 < s / h0.spacing < 1.4:
                    h0.cross, h0.phase2 = True, _fit(chord, lines, (h0.angle + 90.0) % 180.0, h0.spacing, fix=True)[2]
                    h0.n_lines += len(lines)
                    h0.removed += lines
                    used.update(lines)
                continue
            poly = _face_polygon(face, 2, 1.0)
            if poly is None:
                continue
            sp = _poly_spans(chord, lines, poly, s, (H, W))
            if sp < MIN_SPAN:
                if verbose:
                    print(f"   area {a:5.1f} deg, {len(lines)} lines: lines stop short of the area's edges ({sp:.2f} run across)")
                continue
            af, sf, ph = _fit(chord, lines, a, s)
            tn = [prims[i].tone for i in lines]
            h = Hatch(poly[0], poly[1], af, sf, ph, int(w), n_lines=len(lines), removed=list(lines),
                      tone=int(max(set(tn), key=tn.count)))
            face_hatch[F] = h
            hatches.append(h)
            used.update(lines)
            hmask |= face
        # open areas of different directions that overlap are a pattern of alternating
        # blocks (earth): left as lines
        open_cands = [h for h in open_cands if accept(h.mask, h.removed, h.spacing, h.angle, tol=max(1.0, 0.2 * h.spacing))]
        # crossed open areas at right angles over the same ground, at about the same
        # spacing, are one cross hatch
        gone = set()
        for h in open_cands:
            if not h.crossed or id(h) in gone or h.cross:
                continue
            for o in open_cands:
                if o is h or not o.crossed or id(o) in gone:
                    continue
                da = abs((o.angle - h.angle + 90.0) % 180.0 - 90.0)
                if abs(da - 90.0) >= 8.0 or not 0.7 < o.spacing / h.spacing < 1.4:
                    continue
                inter, uni = int((h.mask & o.mask).sum()), int((h.mask | o.mask).sum())
                if inter < 0.6 * uni:
                    continue
                u = h.mask | o.mask
                poly = _face_polygon(u, 1, max(1.0, 0.4 * h.spacing))
                if poly is None:
                    continue
                h.ext, h.holes, h.mask = poly[0], poly[1], u
                h.cross = True
                h.phase2 = _fit(chord, o.removed, (h.angle + 90.0) % 180.0, h.spacing, fix=True)[2]
                h.removed = h.removed + o.removed
                h.n_lines += o.n_lines
                gone.add(id(o))
                if verbose:
                    print(f"   open areas {h.angle:5.1f} and {o.angle:5.1f} deg cross: one cross hatch")
                break
        if verbose:
            for h in open_cands:
                if id(h) not in gone and h.crossed and not h.cross:
                    print(f"   open area {h.angle:5.1f} deg, {h.n_lines} lines: crossed by other lines, no partner")
        open_cands = [h for h in open_cands if id(h) not in gone and (h.cross or not h.crossed)]
        for h in open_cands:
            others = [o for o in open_cands if o is not h and abs((o.angle - h.angle + 90.0) % 180.0 - 90.0) > 8.0]
            om = np.zeros((H, W), bool)
            for o in others:
                om |= o.mask
            k = 2 * int(math.ceil(h.spacing)) + 1
            om = cv2.dilate(om.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
            if (h.mask & om).sum() > 0.15 * h.mask.sum() or (h.mask & hmask).sum() > 0.2 * h.mask.sum():
                if verbose:
                    print(f"   open area {h.angle:5.1f} deg, {h.n_lines} lines: overlaps another direction")
                continue
            hatches.append(h)
            used.update(h.removed)
        taken = set(id(h) for h in hatches)
        for h in open_cands:
            if id(h) in taken:
                hmask |= h.mask
        for h in open_cands:
            h.mask = None
    if not hatches:
        return prims, []
    # short debris inside a hatched face (broken hatch bits at odd angles) goes too
    for i, p in enumerate(prims):
        if i in used or prim_length(p) > 3.0 * max(h.spacing for h in hatches):
            continue
        pts = np.round(prim_sample(p, 1.0)).astype(int)
        pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
        if hmask[pts[:, 1], pts[:, 0]].mean() >= 0.9:
            used.add(i)
    return [p for i, p in enumerate(prims) if i not in used], hatches


def hatch_lines(h: Hatch) -> List[np.ndarray]:
    """The hatch's pattern lines inside its boundary, as segments (x1, y1, x2, y2) px."""
    from shapely.geometry import LineString, Polygon

    poly = Polygon(h.ext, [hh for hh in h.holes]).buffer(0)
    if poly.is_empty:
        return []
    out = []
    fams = [(h.angle, h.phase)] + ([(h.angle + 90.0, h.phase2)] if h.cross and h.phase2 is not None else [])
    x0, y0, x1, y1 = poly.bounds
    R = math.hypot(x1 - x0, y1 - y0)
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    for a_deg, ph in fams:
        a = math.radians(a_deg)
        d, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        r0 = float(np.dot(ph, n))
        rc = float(np.dot(c, n))
        k0, k1 = int(math.floor((rc - R / 2 - r0) / h.spacing)), int(math.ceil((rc + R / 2 - r0) / h.spacing))
        tc = float(np.dot(c, d))
        for k in range(k0, k1 + 1):
            r = r0 + k * h.spacing
            p0 = n * r + d * (tc - R)
            p1 = n * r + d * (tc + R)
            seg = poly.intersection(LineString([p0, p1]))
            for s in getattr(seg, "geoms", [seg]):
                if s.geom_type == "LineString" and s.length > 0.5:
                    (ax, ay), (bx, by) = s.coords[0], s.coords[-1]
                    out.append(np.array([ax, ay, bx, by]))
    return out


def hatch_prims(hatches: Sequence[Hatch]) -> List[Prim]:
    """Hatches drawn back as line primitives (previews, coverage checks)."""
    return [Prim("line", h.w, s, tone=h.tone) for h in hatches for s in hatch_lines(h)]
