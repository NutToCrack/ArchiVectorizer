"""Stage 2 and 3: predicted maps -> clean CAD primitives.

1. Threshold the centerline map and skeletonize it to 1 px.
2. Trace the skeleton into a graph: nodes at line ends, junctions and predicted
   endpoints; edges are pixel chains between them.
3. Fit each chain with lines and arcs (split where neither fits), closed chains
   with circles.
4. Give each primitive the line weight the ink map votes for along it.
5. Clean up: merge collinear pieces, snap to the drawing's dominant direction,
   weld ends that were one vertex of the graph (ids carried through fitting),
   close small gaps at corners and snap T-junctions onto lines.

Text is traced like any stroke and removed afterwards (vec_text).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from archivectorizer.vec_core import (
    DASHDOT,
    DASHED,
    INK_FILL,
    INK_THICK,
    INK_THIN,
    THIN,
    Prim,
    _UF,
    _fit_merged,
    poly_closed,
    ink_to_weight,
    merge_collinear,
    prim_end_dirs,
    prim_endpoints,
    prim_length,
    prim_sample,
    set_prim_end,
)


@dataclass
class ExtractConfig:
    center_thresh: float = 0.35
    end_thresh: float = 0.30
    min_component: int = 6
    spur_len: float = 3.0
    line_tol: float = 1.2
    arc_tol: float = 1.4
    min_line_len: float = 3.0
    min_arc_len: float = 6.0
    min_score: float = 0.15
    merge_angle: float = 2.0
    merge_perp: float = 1.5
    merge_gap: float = 5.0
    merge_gap_thin: float = 10.0
    ortho_tol: float = 1.5
    ortho_tol_max: float = 5.0
    snap_radius: float = 3.5
    # Smooth and freehand strokes become one polyline (simplified to poly_simplify px)
    # instead of many short lines/arcs. Fitted pieces of a stroke join into a run where
    # they turn <= poly_turn degrees, or <= poly_turn_short next to a piece shorter than
    # poly_short px (wobbly outlines). A run of >= poly_min_pieces is a polyline when its
    # pieces are mostly short (median < poly_piece_len px) or it bends at >= 2 line-line
    # joints by poly_kink..poly_turn degrees (a curve approximated by straight pieces).
    poly_turn: float = 40.0
    poly_turn_short: float = 110.0
    poly_short: float = 8.0
    poly_kink: float = 4.0
    poly_min_pieces: int = 3
    poly_piece_len: float = 16.0
    poly_simplify: float = 0.35
    # A whole stroke of >= poly_edge_pieces short pieces is one polyline unless most of
    # its turns are right angles (small rectangles, columns stay lines).
    poly_edge_pieces: int = 4
    # ... and also when they are right angles but the pieces fit the traced points
    # loosely (RMS > poly_rms px): small freehand blobs, not drawn rectangles.
    poly_rms: float = 0.35
    # Polylines follow the traced skeleton points (smoothed over 3 px) instead of the
    # fitted pieces, so wobbly outlines keep their detail.
    poly_raw: bool = True
    # Centerline pixels: center > center_thresh. Where that band is wider than a line
    # (more than ridge_wide px from its edge: close parallel lines merged, e.g. deck
    # boards, dense hatch), only the crest of the map across the line direction is
    # kept, so the lines stay apart instead of thinning into a spider.
    ridge: bool = True
    ridge_wide: float = 2.5
    # Dashed lines: >= dash_min_count short free strokes (<= dash_max_len px) on one
    # straight line with gaps <= dash_gap_max px become one line with a dashed
    # linetype (dash-dot when the gaps hold dots).
    dash_max_len: float = 40.0
    dash_gap_max: float = 20.0
    dash_min_count: int = 3
    # Strokes shorter than speck_len px touching nothing (scan dirt, hatching debris)
    # are dropped.
    speck_len: float = 6.0
    # Free ends move onto the end map's peak, up to end_reach px on, end_back px back.
    end_refine: bool = True
    end_reach: float = 6.0
    end_back: float = 3.0
    # Junction maps (when the network has them): free ends within junc_reach px of a T or
    # corner peak join there; ends that meet move onto a peak within junc_move px (0 = off).
    # Off: on 1000 held-out FloorPlanCAD tiles and 256 procedural ones it changed no
    # metric by more than 0.002 (2026-12-15).
    junc_snap: bool = False
    junc_thresh: float = 0.3
    junc_reach: float = 6.0
    junc_move: float = 0.0
    # Pieces of one straight line split by tracing (staircases and dotted diagonals of
    # enlarged small images) join into one line where a straight line fits all their
    # points within chain_tol px and gaps are <= chain_gap px (straighten_chains). For
    # an image enlarged f times: chain_tol 0.5 f + 0.5, chain_gap 2 f + 2 (chain_for).
    # The drawing's main direction is taken as exactly horizontal/vertical when it is
    # within axis_snap degrees of it (straighten: parallel and axis snapping, see
    # straighten_lines).
    axis_snap: float = 0.75
    square_up: bool = True
    # Diagonals within par_tol degrees of each other become parallel, and of 45 degrees
    # 45 (align_diagonals; 0 = off).
    par_tol: float = 0.4
    par_group: bool = True
    chain_merge: bool = True
    chain_tol: float = 1.0
    chain_gap: float = 4.0
    chain_overlap: float = -1.0  # how far a joining piece may lie back along the chain (< 0: chain_gap)

    def scale_lengths(self, s: float) -> "ExtractConfig":
        """Clean-up lengths (spurs, short pieces, snapping and end reach, specks, gaps)
        multiplied by s: in an image enlarged f times a small detail or a gap of one
        source pixel is f px long."""
        if s != 1.0:
            for name in ("spur_len", "min_line_len", "min_arc_len", "snap_radius", "speck_len",
                         "end_reach", "end_back", "junc_reach", "merge_gap", "merge_gap_thin"):
                setattr(self, name, getattr(self, name) * s)
        return self

    def chain_for(self, f: float) -> "ExtractConfig":
        """Chain merge limits for an image enlarged f times (f <= 1: the defaults)."""
        if f > 1.0:
            self.chain_tol = 0.5 * f + 0.5
            self.chain_gap = 2.0 * f + 2.0
        return self


# ----------------------------------------------------------------------------
# Skeleton
# ----------------------------------------------------------------------------

# 8-neighbourhood (dy, dx) clockwise from north; bit i of a pixel code = neighbour i.
_NB = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]


def _removable_table() -> np.ndarray:
    tab = np.zeros(256, bool)
    for code in range(256):
        on = [i for i in range(8) if code >> i & 1]
        if len(on) == 2:
            a, b = _NB[on[0]], _NB[on[1]]
            tab[code] = max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1
        elif len(on) == 3:
            for s in range(8):
                if sorted(on) == sorted({s, (s + 1) % 8, (s + 2) % 8}):
                    tab[code] = True
    return tab


_REMOVABLE = _removable_table()


def _codes(sk: np.ndarray) -> np.ndarray:
    H, W = sk.shape
    p = np.pad(sk, 1).astype(np.uint16)
    code = np.zeros((H, W), np.uint16)
    for i, (dy, dx) in enumerate(_NB):
        code |= p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] << i
    return code


def clean_skeleton(sk: np.ndarray) -> np.ndarray:
    """Removes staircase and bump pixels so line pixels have exactly two neighbours."""
    sk = sk.astype(np.uint8).copy()
    H, W = sk.shape
    for _ in range(3):
        code = _codes(sk)
        cand = np.argwhere((sk > 0) & _REMOVABLE[code])
        if len(cand) == 0:
            break
        removed = 0
        for y, x in cand:
            c = 0
            for i, (dy, dx) in enumerate(_NB):
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and sk[yy, xx]:
                    c |= 1 << i
            if _REMOVABLE[c]:
                sk[y, x] = 0
                removed += 1
        if removed == 0:
            break
    return sk.astype(bool)


@dataclass
class Edge:
    a: int  # node label at start (0 = none)
    b: int  # node label at end (0 = none / dead end)
    pts: np.ndarray  # (n, 2) x, y
    closed: bool
    node: Optional[np.ndarray] = None  # (n,) True at node centroids (left out of fit residuals)

    def __post_init__(self) -> None:
        if self.node is None:
            self.node = np.zeros(len(self.pts), bool)


NODE_RADIUS = 3.0  # px; junction pixel clusters wider than this are chains, not one junction


def trace_skeleton(sk: np.ndarray, extra_nodes: Sequence[Tuple[int, int]] = ()):
    """Skeleton -> (edges, node centroids, labels of nodes made from extra_nodes,
    labels of compact nodes: those where edge ends were moved to the centroid)."""
    H, W = sk.shape
    Wp = W + 2
    p = np.zeros((H + 2, W + 2), np.uint8)
    p[1:-1, 1:-1] = sk
    deg = cv2.filter2D(p, cv2.CV_16S, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - p
    node = (p > 0) & (deg != 2)
    for x, y in extra_nodes:
        if p[y + 1, x + 1]:
            node[y + 1, x + 1] = True
    n_lab, lab = cv2.connectedComponents(node.astype(np.uint8), connectivity=8)
    ys, xs = np.nonzero(lab)
    ids = lab[ys, xs]
    cnt = np.maximum(np.bincount(ids, minlength=n_lab), 1)
    node_xy = np.stack([np.bincount(ids, xs, n_lab) / cnt - 1, np.bincount(ids, ys, n_lab) / cnt - 1], 1)
    # spread of each node's pixels: in dense combs (deck boards on a frame) junction
    # pixels chain into one long node whose centroid is far from where edges touch it
    rad = np.zeros(n_lab)
    np.maximum.at(rad, ids, np.hypot(xs - 1 - node_xy[ids, 0], ys - 1 - node_xy[ids, 1]))
    nodes = {i: node_xy[i] for i in range(1, n_lab)}
    compact = {i for i in range(1, n_lab) if rad[i] <= NODE_RADIUS}
    forced = {int(lab[y + 1, x + 1]) for x, y in extra_nodes if lab[y + 1, x + 1] > 0}

    skf = p.ravel() > 0
    labf = lab.ravel()
    visited = np.zeros(skf.size, bool)
    offs = (-Wp - 1, -Wp, -Wp + 1, -1, 1, Wp - 1, Wp, Wp + 1)

    def xy(idx_list):
        a = np.asarray(idx_list)
        return np.stack([a % Wp - 1, a // Wp - 1], 1).astype(np.float64)

    raw: List[Tuple[int, int, List[int], bool]] = []
    direct = set()
    for pix in np.flatnonzero(labf):
        a = int(labf[pix])
        for o in offs:
            q = pix + o
            if not skf[q] or visited[q]:
                continue
            lq = int(labf[q])
            if lq == a:
                continue
            if lq > 0:
                key = (min(a, lq), max(a, lq))
                if key not in direct:
                    direct.add(key)
                    raw.append((a, lq, [pix, q], False))
                continue
            chain = [pix, q]
            visited[q] = True
            prev, cur, end = pix, q, 0
            while True:
                nxt, hit = -1, -1
                for o2 in offs:
                    r = cur + o2
                    if r == prev or not skf[r]:
                        continue
                    lr = labf[r]
                    if lr > 0:
                        if lr == a and len(chain) <= 2:
                            continue
                        hit = r
                        break
                    if not visited[r]:
                        nxt = r
                if hit >= 0:
                    chain.append(hit)
                    end = int(labf[hit])
                    break
                if nxt < 0:
                    break
                visited[nxt] = True
                chain.append(nxt)
                prev, cur = cur, nxt
            raw.append((a, end, chain, end == a and len(chain) > 4))

    for pix in np.flatnonzero(skf & ~visited & (labf == 0)):
        if visited[pix]:
            continue
        chain = [pix]
        visited[pix] = True
        prev, cur = -1, pix
        while True:
            nxt = -1
            for o2 in offs:
                r = cur + o2
                if r != prev and skf[r] and not visited[r]:
                    nxt = r
                    break
            if nxt < 0:
                break
            visited[nxt] = True
            chain.append(nxt)
            prev, cur = cur, nxt
        raw.append((0, 0, chain, len(chain) > 4))

    edges = []
    for a, b, chain, closed in raw:
        pts = xy(chain)
        nm = np.zeros(len(pts), bool)
        if a > 0:
            if a in compact:
                pts[0] = nodes[a]
            nm[0] = True
        if b > 0:
            if b in compact:
                pts[-1] = nodes[b]
            nm[-1] = True
        edges.append(Edge(a, b, pts, closed, nm))
    return edges, nodes, forced, compact


def _out_dir(pts: np.ndarray, at_start: bool, dist: float = 5.0) -> np.ndarray:
    """Unit direction leaving a node along a chain, from the node to a point ~dist away."""
    P = pts if at_start else pts[::-1]
    d = np.linalg.norm(P - P[0], axis=1)
    k = int(np.searchsorted(d, dist)) if d[-1] >= dist else len(P) - 1
    v = P[max(k, 1)] - P[0]
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros(2)


def join_strokes(edges: List[Edge], forced: set, edge_cls: Optional[Sequence[int]] = None,
                 straight_deg: float = 165.0, smooth_deg: float = 140.0) -> List[Edge]:
    """Joins edges that continue smoothly through a node into one stroke.

    Lines crossing at an X, the through line of a T and a circle touched by
    another shape then stay single strokes. At nodes made from predicted
    endpoints only nearly straight continuations join.
    """
    ends: Dict[int, List[Tuple[int, int]]] = {}
    for i, e in enumerate(edges):
        if e.closed:
            continue
        if e.a > 0:
            ends.setdefault(e.a, []).append((i, 0))
        if e.b > 0:
            ends.setdefault(e.b, []).append((i, 1))
    pair: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for node, lst in ends.items():
        if len(lst) < 2:
            continue
        thr = straight_deg if node in forced else smooth_deg
        cos_thr = math.cos(math.radians(thr))
        dirs = [_out_dir(edges[i].pts, k == 0) for i, k in lst]
        cands = []
        for x in range(len(lst)):
            for y in range(x + 1, len(lst)):
                if lst[x][0] == lst[y][0]:
                    continue
                if edge_cls is not None and edge_cls[lst[x][0]] != edge_cls[lst[y][0]]:
                    continue  # e.g. a thin sill line continuing a thick wall face
                c = float(dirs[x] @ dirs[y])  # -1 = straight through
                if c <= cos_thr:
                    cands.append((c, x, y))
        used = set()
        for c, x, y in sorted(cands):
            if x in used or y in used:
                continue
            used |= {x, y}
            pair[lst[x]] = lst[y]
            pair[lst[y]] = lst[x]

    out: List[Edge] = []
    done = [False] * len(edges)

    def walk(i0: int, k0: int) -> Tuple[np.ndarray, np.ndarray, bool, int]:
        """Follows edge i0 entering at end k0, through pairings. Returns the points,
        node mask, whether it closed and the node label at the far end."""
        parts, masks, i, k = [], [], i0, k0
        while True:
            done[i] = True
            pts = edges[i].pts if k == 0 else edges[i].pts[::-1]
            nm = edges[i].node if k == 0 else edges[i].node[::-1]
            parts.append(pts if not parts else pts[1:])
            masks.append(nm if not masks else nm[1:])
            nxt = pair.get((i, 1 - k))
            closed = False
            if nxt is not None:
                j, kj = nxt
                closed = j == i0 and kj == k0
            if nxt is None or closed or done[nxt[0]]:
                far = edges[i].b if k == 0 else edges[i].a
                return np.vstack(parts), np.concatenate(masks), closed, far
            i, k = nxt

    for i, e in enumerate(edges):
        if done[i] or e.closed:
            continue
        if (i, 0) in pair and (i, 1) not in pair:
            continue  # start from a free end
        if (i, 0) in pair and (i, 1) in pair:
            continue  # inside a run or cycle, handled below
        P, M, closed, far = walk(i, 0)
        out.append(Edge(e.a, far, P, closed, M))
    for i, e in enumerate(edges):  # runs starting at end 1, then cycles
        if done[i] or e.closed:
            continue
        if (i, 1) not in pair:
            P, M, closed, far = walk(i, 1)
            out.append(Edge(e.b, far, P, closed, M))
    for i, e in enumerate(edges):
        if done[i] or e.closed:
            continue
        P, M, closed, far = walk(i, 0)
        out.append(Edge(e.a, far, P, closed, M))
    out += [e for e in edges if e.closed]
    return out


def prune_spurs(edges: List[Edge], spur_len: float) -> List[Edge]:
    deg: Dict[int, int] = {}
    for e in edges:
        for n in (e.a, e.b):
            if n > 0:
                deg[n] = deg.get(n, 0) + 1
    out = []
    for e in edges:
        if not e.closed and len(e.pts) >= 2:
            L = float(np.linalg.norm(e.pts[-1] - e.pts[0]))
            da, db = deg.get(e.a, 1), deg.get(e.b, 1)
            if L < spur_len and ((da == 1 and db >= 3) or (db == 1 and da >= 3)):
                continue
        out.append(e)
    return out


# ----------------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------------


def _tls(P: np.ndarray):
    c = P.mean(0)
    U = P - c
    w, v = np.linalg.eigh(U.T @ U)
    d, n = v[:, 1], v[:, 0]
    return c, d, np.abs(U @ n)


def _circle_fit(P: np.ndarray):
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    rhs = -(P[:, 0] ** 2 + P[:, 1] ** 2)
    try:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx * cx + cy * cy - sol[2]
    if not np.isfinite(r2) or r2 <= 0:
        return None
    r = math.sqrt(r2)
    for _ in range(3):  # geometric refinement (Gauss-Newton)
        dx, dy = P[:, 0] - cx, P[:, 1] - cy
        dist = np.maximum(np.hypot(dx, dy), 1e-9)
        J = np.c_[-dx / dist, -dy / dist, -np.ones(len(P))]
        res = dist - r
        try:
            step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        except np.linalg.LinAlgError:
            break
        cx, cy, r = cx + step[0], cy + step[1], r + step[2]
    res = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r)
    return cx, cy, abs(r), float(res.max())


def _split_index(P: np.ndarray) -> int:
    a, b = P[0], P[-1]
    v = b - a
    L = float(np.linalg.norm(v))
    if L < 1e-6:
        d = np.linalg.norm(P - a, axis=1)
    else:
        d = np.abs((P[:, 0] - a[0]) * v[1] - (P[:, 1] - a[1]) * v[0]) / L
    k = int(np.argmax(d))
    return min(max(k, 1), len(P) - 2)


def _arc_params(P: np.ndarray, cx: float, cy: float, r: float):
    ang = np.unwrap(np.arctan2(P[:, 1] - cy, P[:, 0] - cx))
    sweep = ang[-1] - ang[0]
    steps = np.diff(ang) * (1.0 if sweep >= 0 else -1.0)
    if (steps < -0.15).any():
        return None
    sw = math.degrees(abs(sweep))
    t0 = math.degrees(ang[0] if sweep >= 0 else ang[-1]) % 360.0
    return (cx, cy, r, t0, sw)


def _core(P: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Points without node centroids (junction centroids sit off the true curve)."""
    return P[~M] if (~M).sum() >= max(2, len(P) // 2) else P


def fit_open(P: np.ndarray, M: np.ndarray, cfg: ExtractConfig, depth: int = 0) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    n = len(P)
    if n < 2:
        return []
    chord = float(np.linalg.norm(P[-1] - P[0]))
    if n <= 3 or depth > 14:
        return [("line", np.r_[P[0], P[-1]], P)] if chord >= cfg.min_line_len else [("skip", None, P)]
    Q = _core(P, M)
    c, d, dev = _tls(Q)
    if dev.max() <= cfg.line_tol:
        g = np.r_[c + d * ((P[0] - c) @ d), c + d * ((P[-1] - c) @ d)]
        return [("line", g, P)] if np.hypot(g[2] - g[0], g[3] - g[1]) >= cfg.min_line_len else [("skip", None, P)]
    k = _split_index(P)
    if n >= 8:
        fit = _circle_fit(Q)
        if fit is not None and fit[3] <= cfg.arc_tol and 2.5 <= fit[2] <= 20000:
            arc = _arc_params(P, fit[0], fit[1], fit[2])
            if arc is not None and 12.0 <= arc[4] <= 350.0 and fit[2] * math.radians(arc[4]) >= cfg.min_arc_len:
                two_lines = max(_tls(_core(P[: k + 1], M[: k + 1]))[2].max(), _tls(_core(P[k:], M[k:]))[2].max())
                if two_lines > fit[3]:
                    return [("arc", np.array(arc), P)]
    return fit_open(P[: k + 1], M[: k + 1], cfg, depth + 1) + fit_open(P[k:], M[k:], cfg, depth + 1)


def fit_closed(P: np.ndarray, M: np.ndarray, cfg: ExtractConfig) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    if len(P) >= 8:
        fit = _circle_fit(_core(P, M))
        if fit is not None and fit[3] <= cfg.arc_tol * 1.2 and fit[2] >= 2.0:
            ang = np.degrees(np.arctan2(P[:, 1] - fit[1], P[:, 0] - fit[0])) % 360.0
            covered = len(np.unique((ang // 15).astype(int)))
            if covered >= 20:
                return [("circle", np.array([fit[0], fit[1], fit[2]]), P)]
    k = int(np.argmax(np.linalg.norm(P - P[0], axis=1)))
    if k < 2 or k > len(P) - 2:
        return fit_open(P, M, cfg)
    return fit_open(P[: k + 1], M[: k + 1], cfg) + fit_open(np.vstack([P[k:], P[:1]]), np.r_[M[k:], M[:1]], cfg)


def _piece_samples(kind: str, g: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Points along a fitted piece, ~1 px apart, in the order the stroke was traced."""
    S = prim_sample(Prim(kind, 0, np.asarray(g, np.float64)), 1.0)
    if np.linalg.norm(S[0] - P[0]) > np.linalg.norm(S[-1] - P[0]):
        S = S[::-1]
    return S


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _turn(S1: np.ndarray, S2: np.ndarray) -> float:
    """Turning angle in degrees where piece S1 ends and S2 starts."""
    k1, k2 = min(3, len(S1) - 1), min(3, len(S2) - 1)
    a, b = _unit(S1[-1] - S1[-1 - k1]), _unit(S2[k2] - S2[0])
    return math.degrees(math.acos(float(np.clip(a @ b, -1.0, 1.0))))


def _fit_rms(fits, S=None) -> float:
    """RMS distance of the traced points to the fitted pieces."""
    from scipy.spatial import cKDTree

    tree = cKDTree(np.vstack([prim_sample(Prim(k, 0, np.asarray(g, np.float64)), 0.2) for k, g, _ in fits]))
    d, _ = tree.query(np.vstack([P for _, _, P in fits]))
    return float(np.sqrt((d ** 2).mean()))


def smooth_runs(fits, closed: bool, cfg: ExtractConfig):
    """Groups the fitted pieces of one stroke into runs. Returns a list of
    (indices, poly_points or None): a smooth run of short pieces gets one polyline."""
    n = len(fits)
    if n < cfg.poly_min_pieces:
        return [([i], None) for i in range(n)]
    S = [_piece_samples(k, g, P) for k, g, P in fits]
    L = [len(x) - 1 for x in S]

    def as_poly(idx, loop):
        if cfg.poly_raw:
            pts = np.vstack([fits[idx[0]][2]] + [fits[i][2][1:] for i in idx[1:]]).astype(np.float64)
            if len(pts) >= 5:
                k = np.ones(3) / 3.0
                if loop:
                    ext = np.vstack([pts[-2:-1], pts, pts[1:2]]) if np.allclose(pts[0], pts[-1]) else np.vstack([pts[-1:], pts, pts[:1]])
                    sm = np.stack([np.convolve(ext[:, j], k, "valid") for j in (0, 1)], 1)
                    pts = sm
                else:
                    sm = np.stack([np.convolve(pts[:, j], k, "valid") for j in (0, 1)], 1)
                    pts = np.vstack([pts[:1], sm, pts[-1:]])
        else:
            pts = np.vstack([S[idx[0]]] + [S[i][1:] for i in idx[1:]])
        q = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), cfg.poly_simplify, False)
        pts = q.reshape(-1, 2).astype(np.float64)
        return np.vstack([pts, pts[:1]]) if loop else pts

    if n >= cfg.poly_edge_pieces and float(np.median(L)) < cfg.poly_piece_len:
        turns = [_turn(S[i], S[i + 1]) for i in range(n - 1)] + ([_turn(S[-1], S[0])] if closed else [])
        if np.mean([abs(t - 90.0) < 12.0 for t in turns]) < 0.5 or _fit_rms(fits, S) > cfg.poly_rms:
            return [(list(range(n)), as_poly(list(range(n)), closed))]

    def joins(i: int, j: int) -> Tuple[bool, bool]:
        t = _turn(S[i], S[j])
        ok = t <= cfg.poly_turn or (t <= cfg.poly_turn_short and min(L[i], L[j]) < cfg.poly_short)
        kink = fits[i][0] == "line" and fits[j][0] == "line" and cfg.poly_kink <= t <= cfg.poly_turn
        return ok, kink

    runs, kinks = [[0]], [0]
    for i in range(n - 1):
        ok, kink = joins(i, i + 1)
        if ok:
            runs[-1].append(i + 1)
            kinks[-1] += kink
        else:
            runs.append([i + 1])
            kinks.append(0)
    loop = False
    if closed:
        ok, kink = joins(n - 1, 0)
        if ok and len(runs) > 1:
            runs[0] = runs.pop() + runs[0]
            kinks[0] += kinks.pop() + kink
        elif ok:
            loop = True
            kinks[0] += kink
    out = []
    for run, nk in zip(runs, kinks):
        lens = [L[i] for i in run]
        if len(run) >= cfg.poly_min_pieces and (float(np.median(lens)) < cfg.poly_piece_len or nk >= 2):
            out.append((run, as_poly(run, loop)))
        else:
            out += [([i], None) for i in run]
    return out


# ----------------------------------------------------------------------------
# Clean-up
# ----------------------------------------------------------------------------


def find_dashes(prims: List[Prim], center: np.ndarray, cfg: ExtractConfig) -> List[Prim]:
    """Rows of short free strokes on one straight line, evenly spaced, become one
    dashed line. Dots in the gaps (left out by tracing as too small) make it dash-dot."""
    count: Dict[int, int] = {}
    for p in prims:
        for t in p.tag:
            if t >= 0:
                count[t] = count.get(t, 0) + 1
    cand = [i for i, p in enumerate(prims)
            if p.kind == "line" and prim_length(p) <= cfg.dash_max_len and all(count.get(t, 0) <= 1 for t in p.tag)]
    if len(cand) < cfg.dash_min_count:
        return prims
    arr = np.array([prims[i].g for i in cand])
    _, _, groups = merge_collinear(arr, np.zeros(len(cand), np.int64), 4.0, 1.5, cfg.dash_gap_max)
    H, W = center.shape
    drop, out = set(), []
    for idx in groups:
        if len(idx) < cfg.dash_min_count:
            continue
        seg = arr[idx]
        g = _fit_merged(seg, np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]))
        u = g[2:4] - g[0:2]
        L = float(np.linalg.norm(u))
        if L < 1e-6:
            continue
        u /= L
        iv = sorted(tuple(sorted(((seg[j, 0:2] - g[0:2]) @ u, (seg[j, 2:4] - g[0:2]) @ u))) for j in range(len(seg)))
        dashes = np.array([b - a for a, b in iv])
        gaps = np.array([iv[j + 1][0] - iv[j][1] for j in range(len(iv) - 1)])
        if (gaps < 1.0).any() or float(np.median(gaps)) > 2.5 * float(np.median(dashes)):
            continue  # overlapping or far apart: not one dashed line
        if float(dashes.std()) > 0.6 * float(dashes.mean()) or not 0.3 <= dashes.sum() / L <= 0.92:
            continue
        mids = [g[0:2] + u * (iv[j][1] + gaps[j] / 2) for j in range(len(gaps))]
        dots = 0
        for m in mids:
            x, y = int(round(m[0])), int(round(m[1]))
            if 0 <= x < W and 0 <= y < H and float(center[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].max()) > 0.25:
                dots += 1
        style = DASHDOT if dots >= 0.5 * len(mids) else DASHED
        dg = float(np.median(gaps))
        members = [prims[cand[j]] for j in idx]
        lens = np.array([prim_length(p) for p in members])
        wts = np.bincount([p.w for p in members], weights=lens, minlength=3)
        p = Prim("line", int(np.argmax(wts)), g, float(np.average([q.score for q in members], weights=lens)))
        p.dash, p.dash_px = style, (float(np.median(dashes)), dg if style == DASHED else dg / 2)
        out.append(p)
        drop |= {cand[j] for j in idx}
    return [p for i, p in enumerate(prims) if i not in drop] + out


def _runs(on: np.ndarray) -> List[Tuple[bool, int, int]]:
    """(value, start, length) of runs in a boolean sequence."""
    out, i, n = [], 0, len(on)
    while i < n:
        j = i
        while j < n and on[j] == on[i]:
            j += 1
        out.append((bool(on[i]), i, j - i))
        i = j
    return out


def dash_from_image(prims: List[Prim], gray: np.ndarray, paper: float, min_len: float = 24.0) -> None:
    """Marks lines and polylines whose ink, read from the image along them, comes and
    goes in a regular pattern as dashed (the network traces dashed lines solid).
    A dashed polyline that is nearly straight becomes a line."""
    step = 0.5
    img = gray.astype(np.float32)
    for p in prims:
        if p.kind not in ("line", "poly") or p.dash or prim_length(p) < min_len:
            continue
        if p.kind == "poly" and poly_closed(p.g):
            continue
        S = prim_sample(p, step)
        t = np.gradient(S, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        nrm = np.stack([-t[:, 1], t[:, 0]], 1)
        vals = []
        for o in (-1.0, -0.5, 0.0, 0.5, 1.0):
            Q = (S + nrm * o).astype(np.float32)
            vals.append(cv2.remap(img, Q[:, 0].reshape(1, -1), Q[:, 1].reshape(1, -1), cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)[0])
        v = np.min(vals, axis=0)
        ink = float(np.percentile(v, 10))
        if paper - ink < 25:
            continue
        on = v < (ink + paper) / 2
        runs = _runs(on)[1:-1]  # the end runs are cut by the line's ends
        gaps = np.array([n for val, _, n in runs if not val]) * step
        dashes = np.array([n for val, _, n in runs if val]) * step
        if len(gaps) < 3 or len(dashes) < 2 or (gaps < 1.5).mean() > 0.2:
            continue
        L = len(on) * step
        if not 0.08 <= gaps.sum() / L <= 0.6 or gaps.std() > 0.6 * gaps.mean():
            continue
        long_d = dashes[dashes > 0.5 * np.median(dashes)]
        short_d = dashes[dashes <= 0.35 * max(float(np.median(long_d)), 1e-9)]
        style = DASHDOT if len(short_d) >= 0.3 * len(gaps) else DASHED
        if len(long_d) < 2 or long_d.std() > 0.6 * long_d.mean():
            continue
        d, gp = float(np.median(long_d)), float(np.median(gaps))
        p.dash, p.dash_px = style, (d, gp)
        if p.kind == "poly":
            c, u, dev = _tls(p.g)
            if dev.max() <= 2.0:
                p.kind, p.g = "line", np.r_[p.g[0], p.g[-1]].astype(np.float64)


def merge_lines(prims: List[Prim], cfg: ExtractConfig) -> List[Prim]:
    lines = [p for p in prims if p.kind == "line" and not p.dash]
    others = [p for p in prims if p.kind != "line" or p.dash]
    out = list(others)
    for thin in (False, True):
        sel = [p for p in lines if (p.w == THIN) == thin]
        if not sel:
            continue
        arr = np.array([p.g for p in sel])
        keys = np.array([p.w for p in sel])
        sc = np.array([p.score for p in sel])
        merged, k, groups = merge_collinear(arr, keys, cfg.merge_angle, cfg.merge_perp,
                                            cfg.merge_gap_thin if thin else cfg.merge_gap, weights=sc)
        for g, kk, idx in zip(merged, k, groups):
            if len(idx) == 1:
                out.append(sel[idx[0]])
                continue
            L = np.array([prim_length(sel[i]) for i in idx])
            s = float((sc[idx] * L).sum() / max(L.sum(), 1e-9))
            # the merged line's ends take the ids of the member ends they replace
            E = np.array([sel[i].g[2 * e: 2 * e + 2] for i in idx for e in (0, 1)])
            T = [sel[i].tag[e] for i in idx for e in (0, 1)]
            tag = tuple(T[int(np.argmin(np.linalg.norm(E - g[2 * e: 2 * e + 2], axis=1)))] for e in (0, 1))
            out.append(Prim("line", int(kk), g, s, tag))
    return out


def straighten_chains(prims: List[Prim], cfg: ExtractConfig, weight_of=None) -> List[Prim]:
    """Joins pieces of one straight line that tracing split apart.

    Small images enlarged for tracing break lines in three ways: a gently sloped
    line is a staircase of flat runs one source pixel apart, a faint diagonal is a
    chain of grey dots with gaps, and pieces of one line get different weight votes.
    A chain grows from the longest piece onto pieces that start within cfg.chain_gap
    px beyond either end, as long as one straight line fits all its points within
    cfg.chain_tol px (about half a source pixel plus noise: 0.5 f + 0.5 at f times
    enlargement). Pieces beside the chain (parallel lines) do not extend it. The
    chain becomes one line; its weight is voted along the whole line (weight_of)."""
    from scipy.spatial import cKDTree

    tol, gap = cfg.chain_tol, cfg.chain_gap
    ovl = gap if cfg.chain_overlap < 0 else cfg.chain_overlap
    S: Dict[int, np.ndarray] = {}
    for i, p in enumerate(prims):
        if p.dash or p.kind not in ("line", "poly") or prim_length(p) < 0.5:
            continue
        P = prim_sample(p, 1.0)
        if p.kind == "poly" and (poly_closed(p.g) or _tls(P)[2].max() > tol):
            continue
        S[i] = P
    if len(S) < 2:
        return prims
    cand = list(S)
    E = np.array([S[i][e] for i in cand for e in (0, -1)])
    owner = np.repeat(np.array(cand), 2)
    tree = cKDTree(E)
    used: set = set()
    out: List[Prim] = []
    for s in sorted(cand, key=lambda i: -prim_length(prims[i])):
        if s in used:
            continue
        used.add(s)
        members, pts = [s], S[s]
        c, d, _ = _tls(pts)
        t = (pts - c) @ d
        lo, hi = float(t.min()), float(t.max())
        grew = True
        while grew:
            grew = False
            for side in (0, 1):
                tip = c + d * (lo if side == 0 else hi)
                hits = tree.query_ball_point(tip, gap)
                hits.sort(key=lambda h: float(np.linalg.norm(E[h] - tip)))
                for h in hits:
                    q = int(owner[h])
                    if q in used:
                        continue
                    tq = (S[q] - c) @ d
                    # it must reach past the tip; it may overlap the chain by up to the gap
                    # (the runs of a thick staircase overlap), lines beside the chain
                    # overlap more and lie off the fitted line anyway
                    if side == 1 and not (tq.max() > hi + 0.5 and tq.min() >= hi - ovl):
                        continue
                    if side == 0 and not (tq.min() < lo - 0.5 and tq.max() <= lo + ovl):
                        continue
                    P2 = np.vstack([pts, S[q]])
                    c2, d2, r2 = _tls(P2)
                    if r2.max() > tol or float(np.sqrt((r2 ** 2).mean())) > 0.6 * tol:
                        continue
                    members.append(q)
                    used.add(q)
                    pts, c, d = P2, c2, d2
                    t = (pts - c) @ d
                    lo, hi = float(t.min()), float(t.max())
                    grew = True
                    break
                if grew:
                    break
        if len(members) == 1:
            out.append(prims[s])
            continue
        g = np.r_[c + d * lo, c + d * hi]
        L = np.array([prim_length(prims[i]) for i in members])
        if weight_of is not None:
            w = int(weight_of(np.linspace(g[0:2], g[2:4], max(2, int(hi - lo) + 1))))
        else:
            w = int(max(set(prims[i].w for i in members),
                        key=lambda k: sum(L[j] for j, i in enumerate(members) if prims[i].w == k)))
        score = float(sum(prims[i].score * L[j] for j, i in enumerate(members)) / max(L.sum(), 1e-9))
        ends, tags = [], []
        for i in members:
            for e, pt in enumerate(prim_endpoints(prims[i])):
                ends.append(pt)
                tags.append(prims[i].tag[e])
        ends = np.array(ends)
        tag = tuple(tags[int(np.argmin(np.linalg.norm(ends - g[2 * e: 2 * e + 2], axis=1)))] for e in (0, 1))
        out.append(Prim("line", w, g, score, tag))
    out += [p for i, p in enumerate(prims) if i not in S]
    return out


def dedupe_lines(prims: List[Prim], perp: float = 1.2, angle: float = 3.0, overlap: float = 0.7) -> List[Prim]:
    """Drops lines lying on a longer line (any weight) for most of their length."""
    lines = [i for i, p in enumerate(prims) if p.kind == "line"]
    if len(lines) < 2:
        return prims
    arr = np.array([prims[i].g for i in lines])
    keys = np.zeros(len(lines), np.int64)
    _, _, groups = merge_collinear(arr, keys, angle, perp, 0.0)
    drop = set()
    for idx in groups:
        if len(idx) < 2:
            continue
        idx = sorted(idx, key=lambda i: -prim_length(prims[lines[i]]))
        kept: List[int] = []
        for i in idx:
            gi = arr[i]
            Li = max(np.hypot(gi[2] - gi[0], gi[3] - gi[1]), 1e-9)
            dup = False
            for j in kept:
                gj = arr[j]
                u = gj[2:4] - gj[0:2]
                Lj = max(np.linalg.norm(u), 1e-9)
                u = u / Lj
                t1, t2 = sorted(((gi[0:2] - gj[0:2]) @ u, (gi[2:4] - gj[0:2]) @ u))
                if (min(t2, Lj) - max(t1, 0.0)) / Li >= overlap:
                    dup = True
                    break
            if dup:
                drop.add(lines[i])
            else:
                kept.append(i)
    return [p for i, p in enumerate(prims) if i not in drop]


def dominant_angle(prims: Sequence[Prim], axis_snap: float = 0.0) -> Optional[float]:
    g = np.array([p.g for p in prims if p.kind == "line"])
    if len(g) < 3:
        return None
    d = g[:, 2:4] - g[:, 0:2]
    L = np.hypot(d[:, 0], d[:, 1])
    th = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90.0
    hist = np.bincount((th * 4).astype(int) % 360, weights=L, minlength=360)
    k = np.array([1, 2, 3, 2, 1], np.float64)
    sm = np.convolve(np.r_[hist[-2:], hist, hist[:2]], k, mode="valid")
    peak = int(np.argmax(sm))
    t0 = (peak + 0.5) / 4.0
    diff = (th - t0 + 45.0) % 90.0 - 45.0
    m = np.abs(diff) <= 1.0
    if L[m].sum() < 0.25 * L.sum():  # no dominant direction (e.g. a site plan)
        return None
    if m.any():
        t0 = t0 + float((diff[m] * L[m]).sum() / L[m].sum())
    t0 %= 90.0
    # drawings are nearly always square to the image: a direction within axis_snap of
    # it is the axes themselves (the estimate drifts a few tenths of a degree)
    if min(t0, 90.0 - t0) <= axis_snap:
        return 0.0
    return t0


def snap_orientation(prims: List[Prim], theta0: float, cfg: ExtractConfig) -> None:
    for p in prims:
        if p.kind != "line":
            continue
        g = p.g
        dx, dy = g[2] - g[0], g[3] - g[1]
        L = math.hypot(dx, dy)
        if L < 3.0:
            continue
        a = math.degrees(math.atan2(dy, dx))
        diff = (a - theta0 + 45.0) % 90.0 - 45.0
        tol = min(cfg.ortho_tol_max, max(cfg.ortho_tol, math.degrees(math.atan(1.5 / L))))
        if abs(diff) <= tol:
            t = math.radians(a - diff)
            m = 0.5 * (g[0:2] + g[2:4])
            u = np.array([math.cos(t), math.sin(t)]) * (L / 2)
            p.g = np.r_[m - u, m + u]


def _set_end(p: Prim, which: int, pt: np.ndarray) -> None:
    if p.kind == "line":
        p.g[2 * which: 2 * which + 2] = pt


class TagUF:
    """Union-find over end ids: ids in one set are one vertex of the drawing."""

    def __init__(self, start: int = 1) -> None:
        self.p: Dict[int, int] = {}
        self.next = start

    def new(self) -> int:
        t = self.next
        self.next += 1
        return t

    def find(self, a: int) -> int:
        p = self.p
        root = a
        while p.get(root, root) != root:
            root = p[root]
        while p.get(a, a) != root:
            p[a], a = root, p[a]
        return root

    def union(self, a: int, b: int) -> None:
        if a < 0 or b < 0:
            return
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def _end_groups(prims: Sequence[Prim], uf: TagUF) -> Dict[int, List[Tuple[int, int]]]:
    groups: Dict[int, List[Tuple[int, int]]] = {}
    for i, p in enumerate(prims):
        if not prim_endpoints(p):
            continue
        for k, t in enumerate(p.tag):
            if t >= 0:
                groups.setdefault(uf.find(t), []).append((i, k))
    return groups


# How far (in snap radii) weld may move ends onto the intersection of their lines.
JUNC_MOVE = 1.0


def _junction_point(prims: Sequence[Prim], members, pts: np.ndarray, r: float) -> np.ndarray:
    """Where ends that are one vertex meet: the intersection of the lines among them
    when they cross, otherwise their centroid."""
    cen = pts.mean(0)
    dirs, base = [], []
    for (i, k), q in zip(members, pts):
        p = prims[i]
        if p.kind == "line" and prim_length(p) > 1.0:
            dirs.append(prim_end_dirs(p)[k])
            base.append(q)
    if len(dirs) >= 2 and any(abs(float(dirs[a] @ dirs[b])) < math.cos(math.radians(15))
                              for a in range(len(dirs)) for b in range(a + 1, len(dirs))):
        A, bv = np.zeros((2, 2)), np.zeros(2)
        for u, q in zip(dirs, base):
            n = np.array([-u[1], u[0]])
            A += np.outer(n, n)
            bv += np.outer(n, n) @ q
        try:
            x = np.linalg.solve(A, bv)
            if np.linalg.norm(pts - x, axis=1).max() <= JUNC_MOVE * r:
                return x
        except np.linalg.LinAlgError:
            pass
    return cen


def weld(prims: List[Prim], uf: TagUF, r: float) -> None:
    """Moves ends with ids in one set onto one shared point."""
    for root, members in _end_groups(prims, uf).items():
        # a polyline closed by an earlier weld has no ends left
        members = [(i, k) for i, k in members if k < len(prim_endpoints(prims[i]))]
        if len(members) < 2 or len({i for i, _ in members}) < len(members):
            continue  # one primitive with both ends in the set: leave it
        pts = np.array([prim_endpoints(prims[i])[k] for i, k in members])
        if np.linalg.norm(pts - pts.mean(0), axis=1).max() < 1e-9:
            continue
        x = _junction_point(prims, members, pts, r)
        for i, _ in members:
            p = prims[i]
            k = 0 if uf.find(p.tag[0]) == root else 1  # set_prim_end may swap an arc's ends
            set_prim_end(p, k, x)


def _compatible(pa, da, pb, db, r: float) -> bool:
    """Whether a free end at pa (leaving along da) and one at pb are one vertex
    drawn with a small gap or overshoot: a corner, or a stroke continuing.
    Ends side by side (parallel boards, hatch) are not."""
    v = pb - pa
    dist = float(np.linalg.norm(v))
    if dist < 1.0:
        return True
    c = float(da @ db)
    if abs(c) < math.cos(math.radians(15)):  # crossing directions: meet at the intersection
        n = np.array([-db[1], db[0]])
        den = float(da @ n)
        if abs(den) < 1e-9:
            return False
        x = pa + da * float((pb - pa) @ n) / den
        return float(np.linalg.norm(x - pa)) <= r and float(np.linalg.norm(x - pb)) <= r
    if c < -math.cos(math.radians(30)) and float(v @ da) > 0:  # facing each other
        return abs(float(v @ np.array([-da[1], da[0]]))) <= 1.5
    return False


def snap_ends(prims: List[Prim], uf: TagUF, r: float) -> None:
    """Joins vertices within r of each other that are one vertex drawn with a gap,
    then welds them."""
    from scipy.spatial import cKDTree

    for i, p in enumerate(prims):  # every end gets an id
        if prim_endpoints(p) and min(p.tag) < 0:
            p.tag = tuple(t if t >= 0 else uf.new() for t in p.tag)
    groups = _end_groups(prims, uf)
    roots = list(groups)
    if len(roots) < 2:
        return
    pos = np.array([prim_endpoints(prims[groups[t][0][0]])[groups[t][0][1]] for t in roots])
    ends = {t: [(prim_endpoints(prims[i])[k], prim_end_dirs(prims[i])[k]) for i, k in groups[t]] for t in roots}
    pts_of = {t: [pos[j]] for j, t in enumerate(roots)}
    pairs = sorted(cKDTree(pos).query_pairs(r), key=lambda ab: float(np.linalg.norm(pos[ab[0]] - pos[ab[1]])))
    for a, b in pairs:
        ta, tb = uf.find(roots[a]), uf.find(roots[b])
        if ta == tb:
            continue
        if not any(_compatible(pa, da, pb, db, r) for pa, da in ends[roots[a]] for pb, db in ends[roots[b]]):
            continue
        merged = pts_of[ta] + pts_of[tb]
        M = np.array(merged)
        if np.linalg.norm(M - M.mean(0), axis=1).max() > r:
            continue  # a chain of nearby vertices, not one vertex
        uf.union(ta, tb)
        pts_of[uf.find(ta)] = merged
    weld(prims, uf, r)


def square_up(prims: List[Prim], cfg: ExtractConfig, max_shift: float = 2.0) -> None:
    """Makes lines that run within the snapping tolerance of horizontal or vertical
    exactly so after the junction clean-up tilted them again, by moving shared
    vertices instead of rotating lines apart: vertices joined by near-horizontal lines
    take one y (their length-weighted mean), those joined by near-vertical lines one x.
    Junctions stay closed, and a vertical line at the end of a horizontal one only
    slides along itself. A group whose vertices would move more than max_shift px is
    left alone (a slope, not a level drawn unsteadily)."""
    from scipy.spatial import cKDTree

    E, own = [], []
    for i, p in enumerate(prims):
        for k, e in enumerate(prim_endpoints(p)):
            E.append(e)
            own.append((i, k))
    if len(E) < 2:
        return
    E = np.array(E)
    nv = len(E)
    vu = _UF(nv)  # coincident ends are one vertex
    for a_, b_ in cKDTree(E).query_pairs(0.5):
        vu.union(a_, b_)
    vid = np.array([vu.find(i) for i in range(nv)])
    ends_of = {}
    for j, (i, k) in enumerate(own):
        ends_of.setdefault(i, {})[k] = vid[j]
    groups = {0: _UF(nv), 1: _UF(nv)}  # 0: same x (vertical lines), 1: same y (horizontal)
    wt = {0: np.zeros(nv), 1: np.zeros(nv)}
    for i, p in enumerate(prims):
        if p.kind != "line" or i not in ends_of or len(ends_of[i]) < 2:
            continue
        g = p.g
        dx, dy = g[2] - g[0], g[3] - g[1]
        L = math.hypot(dx, dy)
        if L < 3.0:
            continue
        tol = math.radians(min(cfg.ortho_tol_max, max(cfg.ortho_tol, math.degrees(math.atan(1.5 / L)))))
        a = math.atan2(abs(dy), abs(dx))
        axis = 1 if a <= tol else (0 if a >= math.pi / 2 - tol else None)
        if axis is None:
            continue
        va, vb = ends_of[i][0], ends_of[i][1]
        groups[axis].union(va, vb)
        wt[axis][va] += L
        wt[axis][vb] += L
    newpos = E.copy()
    for axis, c in ((0, 0), (1, 1)):  # vertical lines fix x (coord 0), horizontal fix y (coord 1)
        uf = groups[axis]
        root = np.array([uf.find(v) for v in range(nv)])
        members: Dict[int, List[int]] = {}
        for v in set(vid.tolist()):
            if wt[axis][v] > 0:
                members.setdefault(int(root[v]), []).append(v)
        for vs in members.values():
            if len(vs) < 2:
                continue
            w = wt[axis][vs]
            val = float((E[vs, c] * w).sum() / w.sum())
            if np.abs(E[vs, c] - val).max() > max_shift:
                continue
            for v in vs:
                newpos[vid == v, c] = val
    for j, (i, k) in enumerate(own):
        if np.linalg.norm(newpos[j] - E[j]) > 1e-9:
            set_prim_end(prims[i], k, newpos[j])


def align_diagonals(prims: List[Prim], cfg: ExtractConfig, axes: bool, min_len: float = 10.0) -> None:
    """Diagonal lines (not snapped to the axes) whose directions agree within
    cfg.par_tol degrees are made exactly parallel (their length-weighted mean
    direction); with the drawing square to the image, a direction within cfg.par_tol
    of 45 degrees becomes 45. A line turns about its end that touches other strokes,
    so junctions stay closed; one touching at both ends only turns if neither end moves
    more than 0.5 px."""
    from scipy.spatial import cKDTree

    idx, ang, L = [], [], []
    for i, p in enumerate(prims):
        if p.kind != "line":
            continue
        g = p.g
        dx, dy = g[2] - g[0], g[3] - g[1]
        Li = math.hypot(dx, dy)
        if Li < min_len:
            continue
        a = math.degrees(math.atan2(dy, dx)) % 180.0
        if min(a % 90.0, 90.0 - a % 90.0) < 0.05:
            continue  # on an axis already
        idx.append(i)
        ang.append(a)
        L.append(Li)
    if not idx:
        return
    ang, L = np.array(ang), np.array(L)
    order = np.argsort(ang)
    clusters, cur = [], [order[0]]
    for j in order[1:]:
        if ang[j] - ang[cur[-1]] <= cfg.par_tol and ang[j] - ang[cur[0]] <= 2 * cfg.par_tol:
            cur.append(j)
        else:
            clusters.append(cur)
            cur = [j]
    clusters.append(cur)
    if len(clusters) > 1 and ang[clusters[0][0]] + 180.0 - ang[clusters[-1][-1]] <= cfg.par_tol:
        clusters[0] = clusters[-1] + clusters[0]  # wrap around 0/180
        clusters.pop()
    target: Dict[int, float] = {}
    for cl in clusters:
        a = ang[cl].copy()
        ref = a[np.argmax(L[cl])]
        a = ref + (a - ref + 90.0) % 180.0 - 90.0
        t = float((a * L[cl]).sum() / L[cl].sum())
        if axes:
            for nice in (45.0, 135.0):
                if abs((t - nice + 90.0) % 180.0 - 90.0) <= cfg.par_tol:
                    t = nice
        if (len(cl) < 2 or not cfg.par_group) and t not in (45.0, 135.0):
            continue
        for j in cl:
            target[idx[j]] = t
    if not target:
        return
    S, O = [], []
    for i, p in enumerate(prims):
        P = prim_sample(p, 0.5)
        S.append(P)
        O.append(np.full(len(P), i))
    S, O = np.vstack(S), np.concatenate(O)
    tree = cKDTree(S)

    def touches(i: int, e: np.ndarray) -> bool:
        return any(O[k] != i for k in tree.query_ball_point(e, 0.75))

    for i, t in target.items():
        g = prims[i].g
        a0, b0 = g[0:2].copy(), g[2:4].copy()
        Li = float(np.linalg.norm(b0 - a0))
        u = np.array([math.cos(math.radians(t)), math.sin(math.radians(t))])
        if float(u @ (b0 - a0)) < 0:
            u = -u
        ta, tb = touches(i, a0), touches(i, b0)
        if ta and not tb:
            prims[i].g = np.r_[a0, a0 + u * Li]
        elif tb and not ta:
            prims[i].g = np.r_[b0 - u * Li, b0]
        else:
            m = 0.5 * (a0 + b0)
            na, nb = m - u * Li / 2, m + u * Li / 2
            if ta and tb and max(np.linalg.norm(na - a0), np.linalg.norm(nb - b0)) > 0.5:
                continue
            prims[i].g = np.r_[na, nb]


def drop_short(prims: List[Prim], cfg: ExtractConfig, uf: TagUF) -> List[Prim]:
    """Drops pieces too short to keep; their two ends become one vertex, so the
    neighbours meet across the gap."""
    out = []
    for p in prims:
        L = prim_length(p)
        if (p.kind == "line" and L < cfg.min_line_len) or (p.kind in ("arc", "poly") and L < cfg.min_arc_len):
            if p.tag[0] >= 0 and p.tag[1] >= 0 and L <= 2 * cfg.snap_radius:
                uf.union(*p.tag)
            continue
        out.append(p)
    return out


def snap_t_junctions(prims: List[Prim], r: float) -> None:
    """Free line ends near another line's side are extended or trimmed onto it."""
    from scipy.spatial import cKDTree

    li = [i for i, p in enumerate(prims) if p.kind == "line"]
    if len(li) < 2:
        return
    ends = []
    for i in li:
        g = prims[i].g
        ends += [g[0:2], g[2:4]]
    E = np.array(ends)
    tree = cKDTree(E)
    cell = 16.0
    grid: Dict[Tuple[int, int], List[int]] = {}
    for i in li:
        g = prims[i].g
        L = math.hypot(g[2] - g[0], g[3] - g[1])
        n = max(2, int(L / (cell / 2)) + 1)
        cells = set()
        for t in np.linspace(0, 1, n):
            x, y = g[0] + t * (g[2] - g[0]), g[1] + t * (g[3] - g[1])
            cells.add((int(x // cell), int(y // cell)))
        for c in cells:
            grid.setdefault(c, []).append(i)
    for idx, i in enumerate(li):
        for k in (0, 1):
            e = prims[i].g[2 * k: 2 * k + 2].copy()
            if len(tree.query_ball_point(e, r)) > 1:
                continue  # meets another endpoint already
            gi = prims[i].g
            ui = gi[2:4] - gi[0:2]
            ui = ui / max(np.linalg.norm(ui), 1e-9)
            cx, cy = int(e[0] // cell), int(e[1] // cell)
            best, best_d = None, 2 * r
            seen = set()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in grid.get((cx + dx, cy + dy), ()):
                        if j == i or j in seen:
                            continue
                        seen.add(j)
                        gj = prims[j].g
                        vj = gj[2:4] - gj[0:2]
                        Lj = np.linalg.norm(vj)
                        if Lj < 1e-9:
                            continue
                        uj = vj / Lj
                        if abs(float(ui @ uj)) > math.cos(math.radians(15)):
                            continue
                        nj = np.array([-uj[1], uj[0]])
                        if abs(float((e - gj[0:2]) @ nj)) > r:
                            continue
                        den = float(ui @ nj)
                        if abs(den) < 1e-9:
                            continue
                        x = e + ui * float((gj[0:2] - e) @ nj) / den
                        t = float((x - gj[0:2]) @ uj)
                        dist = float(np.linalg.norm(x - e))
                        if -r <= t <= Lj + r and dist < best_d:
                            best, best_d = x, dist
            if best is not None:
                _set_end(prims[i], k, best)


# ----------------------------------------------------------------------------
# Main entry
# ----------------------------------------------------------------------------


def ridge_mask(center: np.ndarray, thresh: float) -> np.ndarray:
    """Pixels on the crest of the centerline map: local maxima across the line (the
    direction of strongest negative curvature of the Hessian), above thresh."""
    from scipy.ndimage import gaussian_filter

    c = center.astype(np.float32)
    cs = gaussian_filter(c, 0.7)
    gy, gx = np.gradient(cs)
    gyy, gyx = np.gradient(gy)
    gxy, gxx = np.gradient(gx)
    hxy = 0.5 * (gxy + gyx)
    disc = np.sqrt(np.maximum(0.25 * (gxx - gyy) ** 2 + hxy ** 2, 0.0))
    l1 = 0.5 * (gxx + gyy) - disc  # most negative curvature
    vx, vy = hxy, l1 - gxx
    alt = np.abs(vx) + np.abs(vy) < 1e-12
    vx, vy = np.where(alt, l1 - gyy, vx), np.where(alt, hxy, vy)
    n = np.sqrt(vx * vx + vy * vy)
    flat = n < 1e-12
    vx = np.where(flat, 1.0, vx / np.maximum(n, 1e-12)).astype(np.float32)
    vy = np.where(flat, 0.0, vy / np.maximum(n, 1e-12)).astype(np.float32)
    H, W = c.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    a = cv2.remap(cs, xx + vx, yy + vy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    b = cv2.remap(cs, xx - vx, yy - vy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return (cs >= a) & (cs >= b) & (c > thresh) & (l1 < 0)


def extract_primitives(center: np.ndarray, ends: np.ndarray, ink_prob: np.ndarray,
                       cfg: Optional[ExtractConfig] = None, cleanup: bool = True,
                       image: Optional[np.ndarray] = None, paper: Optional[float] = None,
                       junc: Optional[np.ndarray] = None):
    """center, ends: (H, W) probabilities; ink_prob: (6, H, W) class probabilities.

    Returns primitives in pixel coordinates. Every stroke is traced, text included;
    text is removed afterwards with a text detector (vec_text).
    """
    from skimage.morphology import remove_small_objects, skeletonize

    cfg = cfg or ExtractConfig()
    band = center > cfg.center_thresh
    if ink_prob.shape[0] > INK_FILL:  # nothing is traced inside fill areas
        band &= ink_prob.argmax(0) != INK_FILL
    if cfg.ridge:
        dt = cv2.distanceTransform(band.astype(np.uint8), cv2.DIST_L2, 3)
        wide = cv2.dilate((dt > cfg.ridge_wide).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if wide.any():
            band &= ~wide | ridge_mask(center, cfg.center_thresh)
    band = remove_small_objects(band, cfg.min_component)
    sk = clean_skeleton(skeletonize(band))

    peaks = []
    if ends is not None:
        from scipy.ndimage import distance_transform_edt, maximum_filter

        pk = (ends > cfg.end_thresh) & (ends >= maximum_filter(ends, size=5))
        if pk.any() and sk.any():
            dist, (iy, ix) = distance_transform_edt(~sk, return_indices=True)
            for y, x in np.argwhere(pk):
                if dist[y, x] <= 2.5:
                    peaks.append((int(ix[y, x]), int(iy[y, x])))

    edges, _, forced, compact = trace_skeleton(sk, peaks)
    edges = prune_spurs(edges, cfg.spur_len)
    H, W = center.shape
    line_probs = ink_prob[INK_THIN:INK_THICK + 1]  # thin, medium, thick

    def votes_at(P):
        xi = np.clip(np.round(P[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(P[:, 1]).astype(int), 0, H - 1)
        return xi, yi, line_probs[:, yi, xi].mean(axis=1)

    edge_cls = [int(np.argmax(votes_at(e.pts)[2])) for e in edges]
    edges = join_strokes(edges, forced, edge_cls)

    # Every joint gets an id: stroke ends at a compact skeleton node share the node's
    # label, joints between fitted pieces of a stroke get new ids. The clean-up welds
    # ends with one id back together after fitting moved them apart.
    uf = TagUF(int(max([max(e.a, e.b) for e in edges] + [0])) + 1)

    def node_id(n: int) -> int:
        return n if n > 0 and n in compact else uf.new()

    def oriented(prim: Prim, p0: np.ndarray, p1: np.ndarray, ta: int, tb: int) -> Tuple[int, int]:
        e = prim_endpoints(prim)
        if not e:
            return (-1, -1)
        same = np.linalg.norm(e[0] - p0) + np.linalg.norm(e[1] - p1)
        swap = np.linalg.norm(e[0] - p1) + np.linalg.norm(e[1] - p0)
        return (ta, tb) if same <= swap else (tb, ta)

    prims: List[Prim] = []
    for e in edges:
        pieces = fit_closed(e.pts, e.node, cfg) if e.closed else fit_open(e.pts, e.node, cfg)
        if not pieces:
            continue
        ta = node_id(e.a)
        J = [ta] + [uf.new() for _ in range(len(pieces) - 1)] + [ta if e.closed else node_id(e.b)]
        for i, (kind, _, _) in enumerate(pieces):
            if kind == "skip":  # too short to keep: its neighbours meet across it
                uf.union(J[i], J[i + 1])
        keep = [i for i, f in enumerate(pieces) if f[0] != "skip"]
        fits = [pieces[i] for i in keep]
        tags = [(J[i], J[i + 1]) for i in keep]
        # one weight per stroke: strokes only join through nodes where the weight
        # stays the same, so votes over the whole stroke beat noisy votes per piece
        w = ink_to_weight(INK_THIN + int(np.argmax(votes_at(e.pts)[2])))
        for run, poly in smooth_runs(fits, e.closed, cfg):
            P = np.vstack([fits[i][2] for i in run])
            xi = np.clip(np.round(P[:, 0]).astype(int), 0, W - 1)
            yi = np.clip(np.round(P[:, 1]).astype(int), 0, H - 1)
            score = float(center[yi, xi].mean())
            p0, p1 = fits[run[0]][2][0], fits[run[-1]][2][-1]
            ta_r, tb_r = tags[run[0]][0], tags[run[-1]][1]
            if score < cfg.min_score:
                if float(np.linalg.norm(p1 - p0)) <= 2 * cfg.snap_radius:
                    uf.union(ta_r, tb_r)
                continue
            if poly is not None:
                prim = Prim("poly", w, poly, score)
            else:
                kind, g, _ = fits[run[0]]
                prim = Prim(kind, w, np.asarray(g, np.float64), score)
            prim.tag = oriented(prim, p0, p1, ta_r, tb_r)
            prims.append(prim)

    if cleanup:
        prims = find_dashes(prims, center, cfg)
        if cfg.chain_merge:
            prims = straighten_chains(prims, cfg, lambda P: ink_to_weight(INK_THIN + int(np.argmax(votes_at(P)[2]))))
        prims = postprocess(prims, cfg, uf)
        if junc is not None and cfg.junc_snap:
            junction_snap(prims, junc, cfg)
        if ends is not None and cfg.end_refine:
            refine_free_ends(prims, center, ends, cfg)
        if image is not None:
            dash_from_image(prims, image, float(np.percentile(image, 90)) if paper is None else paper)
    return prims


def _bilinear(M: np.ndarray, P: np.ndarray) -> np.ndarray:
    H, W = M.shape
    x = np.clip(P[:, 0], 0, W - 1.001)
    y = np.clip(P[:, 1], 0, H - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    return ((1 - fx) * (1 - fy) * M[y0, x0] + fx * (1 - fy) * M[y0, x0 + 1]
            + (1 - fx) * fy * M[y0 + 1, x0] + fx * fy * M[y0 + 1, x0 + 1])


def _junc_peaks(M: np.ndarray, thr: float) -> np.ndarray:
    """Sub-pixel peaks of one junction heatmap: (n, 3) x, y, value."""
    from scipy.ndimage import maximum_filter

    pk = (M > thr) & (M >= maximum_filter(M, size=5))
    H, W = M.shape
    out = []
    for y, x in np.argwhere(pk):
        y0, y1, x0, x1 = max(y - 1, 0), min(y + 2, H), max(x - 1, 0), min(x + 2, W)
        w = M[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        out.append((float((w * xx).sum() / w.sum()), float((w * yy).sum() / w.sum()), float(M[y, x])))
    return np.array(out, np.float64).reshape(-1, 3)


def _closest_on(p: Prim, q: np.ndarray) -> Tuple[np.ndarray, float]:
    """Closest point of a primitive to q and its distance."""
    if p.kind == "line":
        a, b = p.g[0:2], p.g[2:4]
        v = b - a
        t = float(np.clip((q - a) @ v / max(float(v @ v), 1e-12), 0.0, 1.0))
        x = a + t * v
        return x, float(np.linalg.norm(q - x))
    S = prim_sample(p, 0.5)
    k = int(np.argmin(np.linalg.norm(S - q, axis=1)))
    return S[k], float(np.linalg.norm(S[k] - q))


def _move_end(p: Prim, e: np.ndarray, x: np.ndarray) -> None:
    """Moves the end of p that is at e (set_prim_end may have swapped an arc's ends)."""
    E = prim_endpoints(p)
    if E:
        set_prim_end(p, int(np.argmin([np.linalg.norm(q - e) for q in E])), x)


def junction_snap(prims: List[Prim], junc: np.ndarray, cfg: ExtractConfig) -> None:
    """Uses the network's junction maps (vec_core.JUNC_*) where geometry alone cannot
    tell: a free end short of a T peak on another stroke is extended onto that stroke,
    two free ends at one corner peak meet there, and ends that already meet move onto
    the peak (cfg.junc_move)."""
    from scipy.spatial import cKDTree

    from archivectorizer.vec_core import JUNC_L, JUNC_T, JUNC_X

    if len(prims) < 2:
        return
    R = cfg.junc_reach
    S = [prim_sample(p, 1.0) for p in prims]
    owner = np.concatenate([np.full(len(x), i) for i, x in enumerate(S)])
    tree = cKDTree(np.vstack(S))
    free = []  # (prim, end index, point, outward direction)
    for i, p in enumerate(prims):
        if p.kind == "circle" or (p.kind == "poly" and poly_closed(p.g)):
            continue
        for k, (e, d) in enumerate(zip(prim_endpoints(p), prim_end_dirs(p))):
            e = np.asarray(e, np.float64)
            if not any(owner[j] != i for j in tree.query_ball_point(e, 1.5)):
                free.append((i, k, e, np.asarray(d, np.float64)))
    used = set()
    # corners: two free ends of different strokes at one corner peak
    PL = _junc_peaks(junc[JUNC_L], cfg.junc_thresh)
    if len(PL) and len(free) >= 2:
        F = np.array([f[2] for f in free])
        tf = cKDTree(F)
        for q in PL[np.argsort(-PL[:, 2])]:
            near = [a for a in tf.query_ball_point(q[:2], R) if a not in used]
            near = [a for a in near if float((q[:2] - free[a][2]) @ free[a][3]) > -1.5]
            if len(near) < 2:
                continue
            near.sort(key=lambda a: float(np.linalg.norm(free[a][2] - q[:2])))
            a, b = near[0], next((c for c in near[1:] if free[c][0] != free[near[0]][0]), None)
            if b is None:
                continue
            (ia, ka, ea, da), (ib, kb, eb, db) = free[a], free[b]
            if abs(float(da @ db)) > math.cos(math.radians(20)):
                continue  # parallel ends: not a corner
            # meeting point: the two ends' lines crossed, if that is near the peak
            den = da[0] * db[1] - da[1] * db[0]
            x = q[:2]
            if abs(den) > 1e-6:
                t = ((eb - ea)[0] * db[1] - (eb - ea)[1] * db[0]) / den
                xi = ea + t * da
                if np.linalg.norm(xi - q[:2]) <= 2.5:
                    x = xi
            _move_end(prims[ia], ea, x)
            _move_end(prims[ib], eb, x)
            used |= {a, b}
    # T: a free end short of a T peak that lies on another stroke goes onto that stroke
    PT = _junc_peaks(junc[JUNC_T], cfg.junc_thresh)
    if len(PT):
        tp = cKDTree(PT[:, :2])
        for a, (i, k, e, d) in enumerate(free):
            if a in used:
                continue
            best = None
            for c in tp.query_ball_point(e, R):
                q = PT[c, :2]
                ahead = float((q - e) @ d)
                side = abs(float((q - e)[0] * d[1] - (q - e)[1] * d[0]))
                if ahead < -1.5 or side > 2.5:
                    continue
                for j in {int(owner[t]) for t in tree.query_ball_point(q, 2.0)} - {i}:
                    x, dist = _closest_on(prims[j], q)
                    if dist > 2.0:
                        continue
                    if prims[j].kind == "line":  # where the end's own line meets it
                        g = prims[j].g
                        u = g[2:4] - g[0:2]
                        den = float(d[0] * u[1] - d[1] * u[0])
                        if abs(den) > 0.25 * float(np.linalg.norm(u)):
                            t = float(((g[0:2] - e)[0] * u[1] - (g[0:2] - e)[1] * u[0]) / den)
                            xi = e + t * d
                            if np.linalg.norm(xi - q) <= 2.5:
                                x = xi
                    if best is None or np.linalg.norm(x - e) < best[1]:
                        best = (x, float(np.linalg.norm(x - e)))
            if best is not None and best[1] > 0.5:
                _move_end(prims[i], e, best[0])
                used.add(a)
    if not cfg.junc_move:
        return
    # ends already meeting: onto the junction peak nearby
    P = np.vstack([_junc_peaks(junc[c], cfg.junc_thresh) for c in (JUNC_L, JUNC_T, JUNC_X)])
    if not len(P):
        return
    tq = cKDTree(P[:, :2])
    E, who = [], []
    for i, p in enumerate(prims):
        for k, e in enumerate(prim_endpoints(p)):
            E.append(np.asarray(e, np.float64))
            who.append((i, k))
    if not E:
        return
    te = cKDTree(np.array(E))
    done = set()
    for g in te.query_ball_tree(te, 0.5):
        g = [m for m in g if m not in done]
        if len(g) < 2:
            continue
        done |= set(g)
        x0 = np.mean([E[m] for m in g], axis=0)
        d, c = tq.query(x0)
        if d <= cfg.junc_move:
            for m in g:
                _move_end(prims[who[m][0]], E[m], P[c, :2])


def refine_free_ends(prims: List[Prim], center: np.ndarray, ends: np.ndarray, cfg: ExtractConfig,
                     near: float = 2.5) -> None:
    """Free stroke ends (touching no other stroke) move along their direction onto the
    network's end peak: skeletons and fits stop short of a drawn line's end (by ~3 px
    on CAD plans). The end goes forward only over centerline, and back only to a
    clear peak."""
    from scipy.spatial import cKDTree

    if len(prims) < 1:
        return
    S = [prim_sample(p, 1.0) for p in prims]
    owner = np.concatenate([np.full(len(x), i) for i, x in enumerate(S)])
    tree = cKDTree(np.vstack(S))
    ts = np.arange(-cfg.end_back, cfg.end_reach + 1e-6, 0.5)
    for i, p in enumerate(prims):
        if p.kind == "circle" or (p.kind == "poly" and poly_closed(p.g)) or prim_length(p) < 4:
            continue
        for k, (e, d) in enumerate(zip(prim_endpoints(p), prim_end_dirs(p))):
            e = np.asarray(e, np.float64)
            if any(owner[j] != i for j in tree.query_ball_point(e, near)):
                continue
            Q = e + ts[:, None] * d
            ev = _bilinear(ends, Q)
            j = int(np.argmax(ev))
            t = float(ts[j])
            if ev[j] < cfg.end_thresh or abs(t) < 0.75:
                continue
            if t > 0 and float(_bilinear(center, Q[(ts > 0) & (ts <= t)]).min()) < cfg.center_thresh * 0.7:
                continue  # the peak is past a gap: another stroke's end
            set_prim_end(p, k, e + t * d)


def drop_specks(prims: List[Prim], cfg: ExtractConfig, near: float = 2.0) -> List[Prim]:
    """Drops short strokes that touch no other stroke."""
    from scipy.spatial import cKDTree

    if len(prims) < 2:
        return prims
    S = [prim_sample(p, 1.0) for p in prims]
    owner = np.concatenate([np.full(len(x), i) for i, x in enumerate(S)])
    tree = cKDTree(np.vstack(S))
    out = []
    for i, p in enumerate(prims):
        if p.kind == "circle" or p.dash or prim_length(p) >= cfg.speck_len:
            out.append(p)
            continue
        hits = tree.query_ball_point(S[i], near)
        if any(owner[j] != i for h in hits for j in h):
            out.append(p)
    return out


def postprocess(prims: List[Prim], cfg: ExtractConfig, uf: Optional[TagUF] = None) -> List[Prim]:
    """Merges and straightens lines, then makes the drawing connected: pieces that
    were one vertex when traced meet exactly again, small gaps and overshoots at
    corners close, and free line ends near a line's side land on it."""
    if uf is None:
        uf = TagUF(1 + max([t for p in prims for t in p.tag] + [0]))
    prims = merge_lines(prims, cfg)
    th = dominant_angle(prims, cfg.axis_snap)
    if th is not None:
        snap_orientation(prims, th, cfg)
        prims = merge_lines(prims, cfg)
    prims = dedupe_lines(prims)
    prims = drop_short(prims, cfg, uf)
    weld(prims, uf, cfg.snap_radius)
    snap_ends(prims, uf, cfg.snap_radius)
    snap_t_junctions(prims, cfg.snap_radius)
    if cfg.square_up and th == 0.0:
        square_up(prims, cfg)
    if cfg.par_tol > 0:
        align_diagonals(prims, cfg, axes=th == 0.0)
    out = drop_specks([p for p in prims if prim_length(p) >= 0.5], cfg)
    return out


def oracle_maps(tile: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perfect network outputs from a rendered tile's targets (for testing stage 2)."""
    from archivectorizer.vec_core import NUM_INK

    ink = tile["ink"]
    prob = np.zeros((NUM_INK,) + ink.shape, np.float32)
    for c in range(NUM_INK):
        prob[c] = ink == c
    return tile["center"], tile["ends"], prob
