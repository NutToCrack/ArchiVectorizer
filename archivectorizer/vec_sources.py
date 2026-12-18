"""Vector drawings to train on: procedural floor plans and DXF, PDF and SVG files.

Every source returns vec_core.Drawing objects in millimetres (y up). The renderer
turns them into tiles with exact targets, so any drawing you have as vectors
(Archicad/AutoCAD DXF exports, PDFs plotted from CAD, FloorPlanCAD SVGs) is
perfectly labelled training data.
"""

from __future__ import annotations

import glob
import hashlib
import math
import os
import pickle
import re
from typing import List, Optional, Sequence, Tuple

import numpy as np

from archivectorizer.vec_core import (
    DASHDOT,
    DASHED,
    MEDIUM,
    SOLID,
    THICK,
    THIN,
    Drawing,
    DrawingBuilder,
    arc_from_3pts,
    merge_collinear,
)

SOURCE_EXTS = (".dxf", ".pdf", ".svg")


def lw_mm_to_weight(lw_mm: float) -> int:
    """Pen width in paper mm -> weight class (0.30 / 0.09 / 0.05 pens)."""
    if lw_mm >= 0.195:
        return THICK
    if lw_mm >= 0.07:
        return MEDIUM
    return THIN


# ============================================================================
# Procedural floor plans
# ============================================================================

ROOMS_WET = ["LAZIENKA", "WC", "PRALNIA"]
ROOMS_DRY = ["POKOJ", "SYPIALNIA", "SALON", "GABINET", "BIURO", "HOL", "KUCHNIA", "GARDEROBA", "MAGAZYN",
             "KOMUNIKACJA", "PRZEDSIONEK", "JADALNIA", "SALA"]
NOISE_TEXT = ["+0.00", "-0.45", "EI 30", "EI 60", "h=2.70", "h=3.00", "D1", "D2", "O1", "O2", "W3", "S1",
              "1:100", "1:50", "RZUT PARTERU", "RZUT PIETRA", "PODLOGA", "STROP", "B-B", "A-A", "N", "Rys. 3",
              "wylaz", "kanal went.", "fi 160", "PCV", "GK 12.5", "Pom. 1.04", "drzwi EI30"]


def _snap(v: float, g: float = 50.0) -> float:
    return round(v / g) * g


class _Plan:
    """Builds one random floor plan with shapely for clean wall outlines."""

    def __init__(self, rng: np.random.Generator) -> None:
        from shapely.geometry import box
        from shapely.geometry.polygon import orient

        self.rng = rng
        self.b = DrawingBuilder()
        r = rng
        W = _snap(r.uniform(7000, 26000))
        H = _snap(r.uniform(6000, 18000))
        fp = box(0, 0, W, H)
        if r.random() < 0.35:
            cw, ch = _snap(W * r.uniform(0.25, 0.5)), _snap(H * r.uniform(0.25, 0.5))
            k = int(r.integers(4))
            cx = 0 if k in (0, 3) else W - cw
            cy = 0 if k in (0, 1) else H - ch
            fp = fp.difference(box(cx, cy, cx + cw, cy + ch))
        self.fp = orient(fp, 1.0)
        self.W, self.H = W, H
        self.t_ext = float(r.choice([250, 300, 365, 400, 450]))
        self.t_int = float(r.choice([100, 120, 150, 180, 240]))
        self.inner = self.fp.buffer(-self.t_ext, join_style=2)
        self.wall_style = r.choice(["outline", "hatch", "solid"], p=[0.45, 0.35, 0.20])
        self.openings = []  # shapely boxes
        self.doors = []  # (cx, cy, ux, uy, width, thickness)
        self.windows = []
        self.partitions = []  # shapely LineStrings (interior wall centerlines)
        self.rooms = []  # (x0, y0, x1, y1, name)

    # ------------------------------------------------------------------ layout
    def layout(self) -> None:
        from shapely.geometry import LineString, MultiLineString, box

        r = self.rng
        ix0, iy0, ix1, iy1 = self.inner.bounds
        segs, cells = [], []

        def split(x0, y0, x1, y1, depth):
            w, h = x1 - x0, y1 - y0
            min_room = 2200.0
            if depth < 6 and max(w, h) > r.uniform(3500, 6500):
                vert = (w >= h) if r.random() < 0.8 else (w < h)
                if vert and w > 2 * min_room:
                    x = _snap(r.uniform(x0 + min_room, x1 - min_room))
                    segs.append((x, y0, x, y1))
                    split(x0, y0, x, y1, depth + 1)
                    split(x, y0, x1, y1, depth + 1)
                    return
                if not vert and h > 2 * min_room:
                    y = _snap(r.uniform(y0 + min_room, y1 - min_room))
                    segs.append((x0, y, x1, y))
                    split(x0, y0, x1, y, depth + 1)
                    split(x0, y, x1, y1, depth + 1)
                    return
            cells.append((x0, y0, x1, y1))

        split(ix0, iy0, ix1, iy1, 0)
        for s in segs:
            g = LineString([(s[0], s[1]), (s[2], s[3])]).intersection(self.inner)
            parts = list(g.geoms) if isinstance(g, MultiLineString) else ([g] if isinstance(g, LineString) else [])
            self.partitions += [p for p in parts if p.length > 600]
        wet_left = int(r.integers(1, 3))
        for c in cells:
            cell = box(*c).intersection(self.inner)
            if cell.area < 2.5e6:
                continue
            x0, y0, x1, y1 = cell.bounds
            area = (x1 - x0) * (y1 - y0)
            if wet_left > 0 and area < 12e6 and r.random() < 0.6:
                name = str(r.choice(ROOMS_WET))
                wet_left -= 1
            else:
                name = str(r.choice(ROOMS_DRY))
            self.rooms.append((x0 + self.t_int / 2, y0 + self.t_int / 2, x1 - self.t_int / 2, y1 - self.t_int / 2, name))

    # ---------------------------------------------------------------- openings
    def _junctions_on(self, line) -> List[float]:
        out = []
        for other in self.partitions:
            if other is line:
                continue
            g = line.intersection(other.buffer(self.t_int))
            if not g.is_empty:
                for geom in getattr(g, "geoms", [g]):
                    if geom.length > 0:
                        a, b = line.project(geom.interpolate(0)), line.project(geom.interpolate(geom.length))
                        out.append((min(a, b), max(a, b)))
        return out

    def place_openings(self) -> None:
        from shapely.geometry import box
        from shapely.affinity import rotate, translate

        r = self.rng

        def opening_box(cx, cy, ux, uy, length, depth):
            bx = box(-length / 2, -depth / 2, length / 2, depth / 2)
            bx = rotate(bx, math.degrees(math.atan2(uy, ux)), origin=(0, 0))
            return translate(bx, cx, cy)

        # interior doors
        for line in self.partitions:
            L = line.length
            if L < 1600 or r.random() > 0.8:
                continue
            dw = float(r.choice([700, 800, 900, 1000]))
            blocked = self._junctions_on(line)
            for _ in range(6):
                pos = r.uniform(300 + dw / 2, L - 300 - dw / 2)
                if all(pos + dw / 2 + 150 < a or pos - dw / 2 - 150 > b for a, b in blocked):
                    break
            else:
                continue
            p = line.interpolate(pos)
            (x0, y0), (x1, y1) = line.coords[0], line.coords[-1]
            ux, uy = (x1 - x0) / L, (y1 - y0) / L
            self.openings.append(opening_box(p.x, p.y, ux, uy, dw, self.t_int + 20))
            self.doors.append((p.x, p.y, ux, uy, dw, self.t_int))

        # exterior windows and entrance
        coords = list(self.fp.exterior.coords)
        edges = [(coords[i], coords[i + 1]) for i in range(len(coords) - 1)]
        door_edge = int(r.integers(len(edges)))
        part_ends = []
        for line in self.partitions:
            part_ends += [line.coords[0], line.coords[-1]]
        for ei, ((x0, y0), (x1, y1)) in enumerate(edges):
            L = math.hypot(x1 - x0, y1 - y0)
            if L < 1500:
                continue
            ux, uy = (x1 - x0) / L, (y1 - y0) / L
            nx, ny = -uy, ux  # inward for a CCW ring
            margin = self.t_ext + 350
            blocked = []
            for px, py in part_ends:
                along = (px - x0) * ux + (py - y0) * uy
                across = (px - x0) * nx + (py - y0) * ny
                if -10 < across < self.t_ext + self.t_int and 0 <= along <= L:
                    blocked.append((along - self.t_int / 2 - 250, along + self.t_int / 2 + 250))
            pos = margin + r.uniform(0, 1500)
            placed_door = ei != door_edge
            while True:
                if not placed_door and r.random() < 0.5:
                    ww, kind = float(r.choice([1000, 1100, 1200, 1500])), "door"
                else:
                    ww, kind = _snap(r.uniform(900, 2400)), "window"
                if pos + ww > L - margin:
                    break
                if all(pos + ww < a or pos > b for a, b in blocked):
                    cx = x0 + ux * (pos + ww / 2) + nx * self.t_ext / 2
                    cy = y0 + uy * (pos + ww / 2) + ny * self.t_ext / 2
                    self.openings.append(opening_box(cx, cy, ux, uy, ww, self.t_ext + 20))
                    spec = (cx, cy, ux, uy, ww, self.t_ext)
                    if kind == "door":
                        self.doors.append(spec)
                        placed_door = True
                    else:
                        self.windows.append(spec)
                pos += ww + r.uniform(600, 2800)

    # ------------------------------------------------------------------- walls
    def draw_walls(self) -> None:
        from shapely.ops import unary_union

        walls = [self.fp.difference(self.inner)]
        walls += [p.buffer(self.t_int / 2, cap_style="square", join_style="mitre") for p in self.partitions]
        walls = unary_union(walls)
        if self.openings:
            walls = walls.difference(unary_union(self.openings))
        walls = walls.simplify(1.0)
        self.walls = walls
        self._outline(walls, THICK)
        self._poche(walls)

    def _outline(self, geom, w) -> None:
        for poly in getattr(geom, "geoms", [geom]):
            if poly.is_empty or poly.geom_type != "Polygon":
                continue
            for ring in [poly.exterior] + list(poly.interiors):
                self.b.polyline(list(ring.coords)[:-1], w, closed=True)

    def _poche(self, geom) -> None:
        if self.wall_style == "solid":
            for poly in getattr(geom, "geoms", [geom]):
                if poly.geom_type == "Polygon" and not poly.is_empty:
                    self.b.fill(np.array(poly.exterior.coords), [np.array(h.coords) for h in poly.interiors])
        elif self.wall_style == "hatch":
            self._pattern(geom, "cross" if self.rng.random() < 0.35 else "single", self.rng.uniform(30, 180))

    def _pattern(self, geom, kind: str, spacing: float) -> None:
        """Hatch pattern: one diagonal direction or cross-hatching (insulation, sections).
        Spacing in mm; at small scales it is too dense to trace and renders as fill."""
        a = float(self.rng.choice([45.0, 135.0]))
        self.hatch(geom, a, spacing)
        if kind == "cross":
            self.hatch(geom, a + 90.0, spacing)

    def draw_insulation(self) -> None:
        """A thin band along the outside of the exterior walls (thermal insulation),
        outlined thin and cross-hatched, hatched or filled, like layers in sections."""
        r = self.rng
        if r.random() > 0.45:
            return
        t = r.uniform(60, 220)
        band = self.fp.buffer(t, join_style=2).difference(self.fp)
        if band.is_empty:
            return
        for poly in getattr(band, "geoms", [band]):
            if poly.geom_type == "Polygon" and not poly.is_empty:
                self.b.polyline(list(poly.exterior.coords)[:-1], THIN, closed=True)
        k = r.choice(["cross", "single", "solid"], p=[0.55, 0.25, 0.2])
        if k == "solid":
            for poly in getattr(band, "geoms", [band]):
                if poly.geom_type == "Polygon" and not poly.is_empty:
                    self.b.fill(np.array(poly.exterior.coords), [np.array(h.coords) for h in poly.interiors])
        else:
            self._pattern(band, k, r.uniform(20, 90))

    def hatch(self, geom, angle_deg: float, spacing: float) -> None:
        from shapely.geometry import LineString, MultiLineString

        x0, y0, x1, y1 = geom.bounds
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        R = math.hypot(x1 - x0, y1 - y0) / 2 + spacing
        u = np.array([math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))])
        n = np.array([-u[1], u[0]])
        lines = []
        for k in np.arange(-R, R, spacing):
            c = np.array([cx, cy]) + n * k
            lines.append(LineString([tuple(c - u * R), tuple(c + u * R)]))
        g = MultiLineString(lines).intersection(geom)
        for seg in getattr(g, "geoms", [g]):
            if seg.geom_type == "LineString" and seg.length > 0:
                cs = list(seg.coords)
                for a, b in zip(cs[:-1], cs[1:]):
                    self.b.hatch_line(a[0], a[1], b[0], b[1])

    # ---------------------------------------------------------- door / window
    def draw_doors(self) -> None:
        r = self.rng
        for cx, cy, ux, uy, dw, t in self.doors:
            side = 1.0 if r.random() < 0.5 else -1.0
            nx, ny = -uy * side, ux * side
            leaves = [(dw, 1.0)] if dw < 1400 else [(dw / 2, 1.0), (dw / 2, -1.0)]
            for lw, hs in leaves:
                hs = hs if dw >= 1400 else (1.0 if r.random() < 0.5 else -1.0)
                hx = cx + hs * ux * dw / 2 + nx * t / 2
                hy = cy + hs * uy * dw / 2 + ny * t / 2
                ex, ey = hx + nx * lw, hy + ny * lw
                self.b.line(hx, hy, ex, ey, MEDIUM)
                a_leaf = math.degrees(math.atan2(ny, nx))
                a_jamb = math.degrees(math.atan2(-hs * uy, -hs * ux))
                if (a_jamb - a_leaf) % 360.0 < 180.0:
                    self.b.arc(hx, hy, lw, a_leaf, 90.0, THIN)
                else:
                    self.b.arc(hx, hy, lw, a_jamb, 90.0, THIN)

    def draw_windows(self) -> None:
        r = self.rng
        for cx, cy, ux, uy, ww, t in self.windows:
            nx, ny = -uy, ux
            offs = [-t / 2, t / 2]
            glass = r.choice([1, 2, 3])
            if glass == 1:
                offs.append(0.0)
            else:
                g = r.uniform(15, 50)
                offs += [-g, g] if glass == 2 else [-g, 0.0, g]
            for i, o in enumerate(offs):
                w = THIN if i < 2 else (MEDIUM if r.random() < 0.5 else THIN)
                ax, ay = cx - ux * ww / 2 + nx * o, cy - uy * ww / 2 + ny * o
                bx, by = cx + ux * ww / 2 + nx * o, cy + uy * ww / 2 + ny * o
                self.b.line(ax, ay, bx, by, w)

    # --------------------------------------------------------------- extras
    def draw_columns(self) -> None:
        from shapely.geometry import box

        r = self.rng
        if r.random() > 0.35:
            return
        sp = r.uniform(4000, 7000)
        x0, y0, x1, y1 = self.inner.bounds
        size = float(r.choice([250, 300, 400, 500]))
        round_col = r.random() < 0.3
        cols = []
        for x in np.arange(x0 + sp / 2, x1, sp):
            for y in np.arange(y0 + sp / 2, y1, sp):
                if not self.inner.contains(box(x - size, y - size, x + size, y + size)):
                    continue
                if round_col:
                    self.b.circle(x, y, size / 2, THICK)
                else:
                    cols.append(box(x - size / 2, y - size / 2, x + size / 2, y + size / 2))
        if cols:
            from shapely.ops import unary_union

            g = unary_union(cols)
            self._outline(g, THICK)
            self._poche(g)

    def draw_axes(self) -> None:
        r = self.rng
        if r.random() > 0.6:
            return
        ext = r.uniform(1500, 3000)
        rad = r.uniform(250, 450)
        xs = sorted({round(self.t_ext / 2), round(self.W - self.t_ext / 2)}
                    | {round(p.coords[0][0]) for p in self.partitions if abs(p.coords[0][0] - p.coords[-1][0]) < 1})
        ys = sorted({round(self.t_ext / 2), round(self.H - self.t_ext / 2)}
                    | {round(p.coords[0][1]) for p in self.partitions if abs(p.coords[0][1] - p.coords[-1][1]) < 1})

        def thin_out(vals):
            out = []
            for v in vals:
                if not out or v - out[-1] > 1500:
                    out.append(v)
            return out

        both = r.random() < 0.4
        for i, x in enumerate(thin_out(xs)):
            self.b.line(x, -ext, x, self.H + ext, THIN, DASHDOT)
            for yb in ([-ext - rad, self.H + ext + rad] if both else [-ext - rad]):
                self.b.circle(x, yb, rad, THIN)
                lab = chr(ord("A") + i % 26)
                self._centered_text(x, yb, rad * 0.9, lab)
        for i, y in enumerate(thin_out(ys)):
            self.b.line(-ext, y, self.W + ext, y, THIN, DASHDOT)
            for xb in ([-ext - rad, self.W + ext + rad] if both else [-ext - rad]):
                self.b.circle(xb, y, rad, THIN)
                self._centered_text(xb, y, rad * 0.9, str(i + 1))

    def _centered_text(self, x, y, h, s, angle=0.0) -> None:
        wlen = 0.75 * h * len(s)
        if angle == 0.0:
            self.b.text(x - wlen / 2, y - h / 2, h, s)
        else:
            self.b.text(x + h / 2, y - wlen / 2, h, s, angle)

    def draw_dimensions(self) -> None:
        r = self.rng
        tick = r.uniform(90, 160)
        th = r.uniform(170, 280)
        units = r.choice(["mm", "cm", "m"])

        def label(v):
            if units == "mm":
                return f"{v:.0f}"
            if units == "cm":
                return f"{v / 10:.0f}"
            return f"{v / 1000:.2f}"

        jambs_x, jambs_y = [0.0, self.W], [0.0, self.H]
        for cx, cy, ux, uy, ww, t in self.windows + self.doors:
            if abs(uy) < 0.01:
                jambs_x += [cx - ww / 2, cx + ww / 2]
            elif abs(ux) < 0.01:
                jambs_y += [cy - ww / 2, cy + ww / 2]

        def chain(vals, off, vertical):
            vals = sorted(set(round(v) for v in vals))
            if len(vals) < 2:
                return
            lo, hi = vals[0], vals[-1]
            if vertical:
                self.b.line(-off, lo - 200, -off, hi + 200, THIN)
            else:
                self.b.line(lo - 200, -off, hi + 200, -off, THIN)
            for v in vals:
                if vertical:
                    self.b.line(-r.uniform(150, 350), v, -off - 200, v, THIN)
                    self.b.line(-off - tick, v - tick, -off + tick, v + tick, MEDIUM)
                else:
                    self.b.line(v, -r.uniform(150, 350), v, -off - 200, THIN)
                    self.b.line(v - tick, -off - tick, v + tick, -off + tick, MEDIUM)
            for a, b in zip(vals[:-1], vals[1:]):
                s = label(b - a)
                if (b - a) < 0.8 * th * len(s):
                    continue
                m = (a + b) / 2
                wlen = 0.75 * th * len(s)
                if vertical:
                    self.b.text(-off - 60, m - wlen / 2, th, s, 90.0)
                else:
                    self.b.text(m - wlen / 2, -off + 60, th, s)

        if r.random() < 0.8:
            off = r.uniform(700, 1300)
            chain(jambs_x, off, False)
            if r.random() < 0.5:
                chain([0.0, self.W], off + r.uniform(500, 800), False)
        if r.random() < 0.6:
            off = r.uniform(700, 1300)
            chain(jambs_y, off, True)

    def draw_rooms(self) -> None:
        r = self.rng
        for x0, y0, x1, y1, name in self.rooms:
            w, h = x1 - x0, y1 - y0
            if r.random() < 0.85:
                th = r.uniform(220, 380)
                cx, cy = (x0 + x1) / 2 + r.uniform(-w, w) * 0.15, (y0 + y1) / 2 + r.uniform(-h, h) * 0.15
                self._centered_text(cx, cy + th * 0.7, th, name)
                if r.random() < 0.7:
                    self._centered_text(cx, cy - th * 0.9, th * 0.8, f"{w * h / 1e6:.2f} m2")
            if r.random() < 0.65:
                self.furnish(x0, y0, x1, y1, name)
            if name in ROOMS_WET and r.random() < 0.3:
                from shapely.geometry import box

                self.hatch(box(x0, y0, x1, y1), 0.0, r.uniform(200, 300))
                self.hatch(box(x0, y0, x1, y1), 90.0, r.uniform(200, 300))

    def furnish(self, x0, y0, x1, y1, name) -> None:
        r = self.rng
        b = self.b
        w, h = x1 - x0, y1 - y0
        side = int(r.integers(4))
        # local frame: x along the wall, y into the room
        frames = [(x0, y0, 0.0, w, h), (x1, y0, 90.0, h, w), (x1, y1, 180.0, w, h), (x0, y1, 270.0, h, w)]
        ox, oy, rot, L, D = frames[side]
        b.push(ox, oy, rot)
        try:
            pos = r.uniform(100, max(150, L * 0.3))
            if name in ROOMS_WET:
                if L > 1900 and D > 1200 and r.random() < 0.6:
                    b.rect(pos, 0, pos + 1700, 750, MEDIUM)
                    b.rounded_rect(pos + 70, 70, pos + 1630, 680, 180, THIN)
                    b.circle(pos + 250, 375, 30, THIN)
                    pos += 1800
                if pos + 450 < L:
                    b.rect(pos, 0, pos + 420, 180, MEDIUM)
                    b.rounded_rect(pos + 40, 180, pos + 380, 650, 160, MEDIUM)
                    pos += 650
                if pos + 600 < L:
                    b.rect(pos, 0, pos + 550, 420, MEDIUM)
                    b.circle(pos + 275, 220, 130, THIN)
            elif name == "KUCHNIA":
                ln = min(L - pos - 100, r.uniform(1800, 3600))
                if ln > 1200:
                    b.rect(pos, 0, pos + ln, 600, MEDIUM)
                    b.rounded_rect(pos + 200, 120, pos + 700, 480, 60, THIN)
                    for i in range(4):
                        b.circle(pos + 1000 + (i % 2) * 280, 160 + (i // 2) * 280, r.uniform(70, 110), THIN)
                if D > 2500 and r.random() < 0.6:
                    self._table(L / 2, D * 0.6)
            elif name in ("POKOJ", "SYPIALNIA"):
                bw = float(r.choice([900, 1400, 1600, 1800]))
                if pos + bw < L and D > 2300:
                    b.rect(pos, 0, pos + bw, 2000, MEDIUM)
                    for k in range(1 if bw < 1200 else 2):
                        px = pos + 80 + k * bw / 2
                        b.rect(px, 80, px + bw / (1 if bw < 1200 else 2) - 160, 450, THIN)
                    b.line(pos, 650, pos + bw, 650, THIN)
                    pos += bw + 300
                if pos + 1000 < L:
                    ln = min(L - pos - 100, 2400)
                    b.rect(pos, 0, pos + ln, 600, MEDIUM)
                    b.line(pos, 0, pos + ln, 600, THIN)
                    b.line(pos, 600, pos + ln, 0, THIN)
            elif name in ("SALON", "SALA", "JADALNIA"):
                sw = min(L - pos - 100, r.uniform(1800, 2800))
                if sw > 1500 and D > 2000:
                    b.rect(pos, 0, pos + sw, 250, MEDIUM)
                    b.rect(pos, 250, pos + 250, 900, MEDIUM)
                    b.rect(pos + sw - 250, 250, pos + sw, 900, MEDIUM)
                    b.line(pos + 250, 900, pos + sw - 250, 900, MEDIUM)
                if D > 3000:
                    self._table(L / 2, D * 0.6)
            elif name in ("GABINET", "BIURO"):
                if pos + 1400 < L:
                    b.rect(pos, 0, pos + 1400, 700, MEDIUM)
                    b.circle(pos + 700, 1000, 250, THIN)
            else:
                if pos + 800 < L and r.random() < 0.5:
                    ln = min(L - pos - 100, 2000)
                    b.rect(pos, 0, pos + ln, 600, MEDIUM)
                    b.line(pos, 0, pos + ln, 600, THIN)
            if name in ("HOL", "KOMUNIKACJA", "SALA") and r.random() < 0.35 and L > 3000 and D > 1300:
                self._stairs(pos, 100, min(L - pos - 200, r.uniform(2500, 3600)), min(D - 200, r.uniform(1000, 1250)))
        finally:
            b.pop()

    def _table(self, cx, cy) -> None:
        r, b = self.rng, self.b
        if r.random() < 0.5:
            rad = r.uniform(400, 650)
            b.circle(cx, cy, rad, MEDIUM)
            n = int(r.integers(3, 7))
            for i in range(n):
                a = 2 * math.pi * i / n
                b.circle(cx + (rad + 250) * math.cos(a), cy + (rad + 250) * math.sin(a), 200, THIN)
        else:
            tw, td = r.uniform(1200, 2000), r.uniform(750, 1000)
            b.rect(cx - tw / 2, cy - td / 2, cx + tw / 2, cy + td / 2, MEDIUM)
            n = max(1, int(tw // 600))
            for i in range(n):
                x = cx - tw / 2 + (i + 0.5) * tw / n
                b.rect(x - 220, cy + td / 2 + 80, x + 220, cy + td / 2 + 500, THIN)
                b.rect(x - 220, cy - td / 2 - 500, x + 220, cy - td / 2 - 80, THIN)

    def _stairs(self, x, y, ln, wd) -> None:
        r, b = self.rng, self.b
        if ln < 1500 or wd < 700:
            return
        b.rect(x, y, x + ln, y + wd, MEDIUM)
        step = r.uniform(250, 300)
        for k in np.arange(x + step, x + ln - 1, step):
            b.line(k, y, k, y + wd, THIN if r.random() < 0.5 else MEDIUM)
        b.line(x + step / 2, y + wd / 2, x + ln - step / 2, y + wd / 2, THIN)
        ax = x + ln - step / 2
        b.line(ax, y + wd / 2, ax - 180, y + wd / 2 + 120, THIN)
        b.line(ax, y + wd / 2, ax - 180, y + wd / 2 - 120, THIN)
        if r.random() < 0.5:
            bx = x + ln * r.uniform(0.4, 0.7)
            b.polyline([(bx - 150, y), (bx, y + wd * 0.45), (bx - 120, y + wd * 0.55), (bx + 30, y + wd)], THIN)

    def draw_noise_text(self) -> None:
        r = self.rng
        if r.random() < 0.6:
            for _ in range(int(r.integers(2, 8))):
                s = str(r.choice(NOISE_TEXT))
                x, y = r.uniform(-1500, self.W + 1500), r.uniform(-1500, self.H + 1500)
                self.b.text(x, y, r.uniform(150, 400), s, 90.0 if r.random() < 0.2 else 0.0)
        if r.random() < 0.3:
            self.b.text(self.W * 0.3, -r.uniform(3500, 5000), r.uniform(450, 700), str(r.choice(["RZUT PARTERU", "RZUT PIETRA", "RZUT PIWNICY", "PLAN"])))
        if r.random() < 0.3:  # leader with tag
            for x0, y0, x1, y1, _ in self.rooms[: int(r.integers(1, 4))]:
                px, py = r.uniform(x0, x1), r.uniform(y0, y1)
                qx, qy = px + r.uniform(400, 1200), py + r.uniform(400, 1200)
                self.b.line(px, py, qx, qy, THIN)
                self.b.line(qx, qy, qx + 900, qy, THIN)
                self.b.text(qx + 50, qy + 60, r.uniform(150, 250), str(r.choice(NOISE_TEXT)))

    def build(self) -> Drawing:
        self.layout()
        self.place_openings()
        self.draw_walls()
        self.draw_insulation()
        self.draw_doors()
        self.draw_windows()
        self.draw_columns()
        self.draw_axes()
        self.draw_dimensions()
        self.draw_rooms()
        self.draw_noise_text()
        s_min = max(0.025, 3.6 / self.t_int)
        return self.b.build(name="procedural", scale_range=(s_min, max(s_min * 1.5, 0.12)), min_gap=self.t_int)


def procedural_plan(rng: np.random.Generator) -> Drawing:
    """A random floor plan in mm (walls with openings, doors, windows, axes, dimensions,
    room labels, furniture, stairs, hatching)."""
    for _ in range(5):
        try:
            d = _Plan(rng).build()
            if d.n_primitives() > 10:
                return d
        except Exception:  # shapely corner cases on odd layouts: just draw another plan
            continue
    return _Plan(rng).build()


def procedural_drawing(rng: np.random.Generator, site_p: float = 0.35) -> Drawing:
    """A procedural floor plan, or with probability site_p a site plan with freehand symbols."""
    if rng.random() < site_p:
        from archivectorizer.vec_site import procedural_site

        return procedural_site(rng)
    return procedural_plan(rng)


# ============================================================================
# DXF
# ============================================================================

INSUNITS_MM = {0: 1.0, 1: 25.4, 2: 304.8, 3: 1609344.0, 4: 1.0, 5: 10.0, 6: 1000.0, 14: 100.0}


def _dash_from_name(name: str) -> int:
    n = (name or "").upper()
    if n in ("", "CONTINUOUS", "BYBLOCK", "BYLAYER"):
        return SOLID
    if any(k in n for k in ("CENTER", "DASHDOT", "AXIS", "OSI", "DOT", "PHANTOM", "DIVIDE")):
        return DASHDOT
    return DASHED


def load_dxf(path: str, default_lw_mm: float = 0.18, max_hatch_lines: int = 20000) -> Drawing:
    import ezdxf
    from ezdxf import disassemble, recover
    from ezdxf.render import hatching

    try:
        doc = ezdxf.readfile(path)
    except Exception:
        doc, _ = recover.readfile(path)
    k = INSUNITS_MM.get(int(doc.header.get("$INSUNITS", 0)), 1.0)
    layers = {l.dxf.name.lower(): l for l in doc.layers}

    def layer_of(e):
        return layers.get(e.dxf.get("layer", "0").lower())

    def visible(e) -> bool:
        lay = layer_of(e)
        return lay is None or (lay.is_on() and not lay.is_frozen())

    def weight(e) -> int:
        lw = e.dxf.get("lineweight", -1)
        if lw == -1:
            lay = layer_of(e)
            lw = lay.dxf.get("lineweight", -3) if lay is not None else -3
        return lw_mm_to_weight(default_lw_mm if lw is None or lw < 0 else lw / 100.0)

    def dash(e) -> int:
        lt = e.dxf.get("linetype", "BYLAYER")
        if lt.upper() == "BYLAYER":
            lay = layer_of(e)
            lt = lay.dxf.get("linetype", "CONTINUOUS") if lay is not None else "CONTINUOUS"
        return _dash_from_name(lt)

    b = DrawingBuilder()
    flat = 0.5 / k  # 0.5 mm flattening tolerance in drawing units

    def P(v):
        return (float(v[0]) * k, float(v[1]) * k)

    def add_arc_3(a, m, c, w, d):
        arc = arc_from_3pts(a, m, c)
        if arc is not None:
            b.arc(arc[0], arc[1], arc[2], arc[3], arc[4], w, d)

    def handle(e, depth=0):
        t = e.dxftype()
        if t == "LINE":
            b.line(*P(e.dxf.start), *P(e.dxf.end), weight(e), dash(e))
        elif t == "ARC":
            sa, ea = e.dxf.start_angle, e.dxf.end_angle
            sweep = (ea - sa) % 360.0 or 360.0
            pts = [P(v) for v in e.vertices([sa, sa + sweep / 2, sa + sweep])]
            add_arc_3(pts[0], pts[1], pts[2], weight(e), dash(e))
        elif t == "CIRCLE":
            c = e.ocs().to_wcs(e.dxf.center)
            b.circle(*P(c), float(e.dxf.radius) * k, weight(e), dash(e))
        elif t in ("LWPOLYLINE", "POLYLINE") and depth < 3:
            for v in e.virtual_entities():
                v.dxf.layer = e.dxf.layer
                if not v.dxf.hasattr("lineweight"):
                    v.dxf.lineweight = e.dxf.get("lineweight", -1)
                if not v.dxf.hasattr("linetype"):
                    v.dxf.linetype = e.dxf.get("linetype", "BYLAYER")
                handle(v, depth + 1)
        elif t in ("SPLINE", "ELLIPSE"):
            try:
                pts = [P(v) for v in e.flattening(flat)]
            except Exception:
                return
            b.curve(pts, weight(e), dash=dash(e))
        elif t in ("TEXT", "ATTRIB"):
            s = e.plain_text().strip()
            if s:
                b.text(*P(e.dxf.insert), float(e.dxf.get("height", 2.5)) * k, s, float(e.dxf.get("rotation", 0.0)))
        elif t == "MTEXT":
            h = float(e.dxf.get("char_height", 2.5)) * k
            rot = float(e.get_rotation())
            x, y = P(e.dxf.insert)
            nx, ny = math.sin(math.radians(rot)), -math.cos(math.radians(rot))
            for i, s in enumerate(e.plain_text(split=True)):
                if s.strip():
                    b.text(x + nx * h * (1 + 1.6 * i), y + ny * h * (1 + 1.6 * i), h, s.strip(), rot)
        elif t == "HATCH" or t == "MPOLYGON":
            if e.dxf.get("solid_fill", 0):
                from ezdxf import path as epath

                for pth in epath.from_hatch(e):
                    pts = np.array([P(v) for v in pth.flattening(flat)])
                    if len(pts) >= 3:
                        b.fill(pts)
            else:
                try:
                    n = 0
                    for s0, s1 in hatching.hatch_entity(e):
                        b.hatch_line(*P(s0), *P(s1))
                        n += 1
                        if n >= max_hatch_lines:
                            break
                except Exception:
                    pass
        elif t in ("SOLID", "TRACE"):
            v = [P(e.dxf.get(f"vtx{i}")) for i in range(4)]
            b.fill(np.array([v[0], v[1], v[3], v[2]]))
        elif t in ("DIMENSION", "LEADER", "MLEADER", "MULTILEADER") and depth < 3:
            try:
                for v in e.virtual_entities():
                    handle(v, depth + 1)
            except Exception:
                pass

    for e in disassemble.recursive_decompose(doc.modelspace()):
        try:
            if visible(e):
                handle(e)
        except Exception:
            continue
    d = b.build(name=os.path.basename(path))
    return clean_drawing(d)


def clean_drawing(d: Drawing, tol: float = 0.5) -> Drawing:
    """Merges collinear touching lines of equal weight and dash so a straight edge is
    one primitive (otherwise the endpoint targets would mark invisible splits)."""
    if len(d.lines) == 0:
        return d
    keys = d.line_w.astype(np.int64) * 10 + d.line_dash.astype(np.int64)
    L, K, _ = merge_collinear(d.lines, keys, angle_tol=0.3, perp_tol=tol, gap_tol=tol)
    d.lines = L
    d.line_w = (K // 10).astype(np.int8)
    d.line_dash = (K % 10).astype(np.int8)
    return d


# ============================================================================
# PDF (vector drawings, e.g. plotted from Archicad or AutoCAD)
# ============================================================================


def _bezier(p0, c1, c2, p3, n):
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * c1 + 3 * (1 - t) * t * t * c2 + (t ** 3) * p3


def _fit_circle(P: np.ndarray):
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    rhs = -(P[:, 0] ** 2 + P[:, 1] ** 2)
    sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx * cx + cy * cy - sol[2]
    if r2 <= 0:
        return None
    r = math.sqrt(r2)
    res = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r).max()
    return cx, cy, r, res


def _curves_to_arcs(curves, b: DrawingBuilder, w, dash, tol_mm=0.02):
    """Cubic Beziers (PDF arcs and circles are written as runs of them) -> arcs, circles or lines."""
    runs = []  # list of [pts...]
    for p0, c1, c2, p3 in curves:
        ch = p3 - p0
        chord = float(np.linalg.norm(ch))
        if chord > 1e-6:
            # straight segments written as Beziers (common in exported artwork) are lines
            nrm = np.array([-ch[1], ch[0]]) / chord
            off = max(abs(float((c1 - p0) @ nrm)), abs(float((c2 - p0) @ nrm)))
            t1, t2 = float((c1 - p0) @ ch) / chord ** 2, float((c2 - p0) @ ch) / chord ** 2
            if off <= max(tol_mm * 0.5, 0.002 * chord) and -0.01 <= t1 <= 1.01 and -0.01 <= t2 <= 1.01:
                b.line(p0[0], p0[1], p3[0], p3[1], w, dash)
                runs.append(["break", []])
                continue
        pts = _bezier(p0, c1, c2, p3, 9)
        fit = _fit_circle(pts)
        chord = np.linalg.norm(p3 - p0)
        is_arc = fit is not None and fit[2] < 1e5 and fit[3] <= max(tol_mm, 0.01 * fit[2]) and chord > 1e-6
        if is_arc and runs and isinstance(runs[-1][0], tuple):
            cx, cy, r, _ = runs[-1][0]
            if (math.hypot(cx - fit[0], cy - fit[1]) <= max(tol_mm, 0.02 * r) and abs(r - fit[2]) <= max(tol_mm, 0.02 * r)
                    and np.linalg.norm(runs[-1][1][-1] - pts[0]) < 1e-3 + 0.01 * r):
                runs[-1][1].extend(pts[1:])
                continue
        if not is_arc and runs and runs[-1][0] is None and np.linalg.norm(runs[-1][1][-1] - pts[0]) < 1e-3:
            runs[-1][1].extend(pts[1:])  # one free-form curve, not a polyline per Bezier
            continue
        runs.append([tuple(fit) if is_arc else None, list(pts)])
    for fit, pts in runs:
        if isinstance(fit, str):
            continue
        P = np.array(pts)
        if fit is None:
            b.curve([tuple(p) for p in P], w, dash=dash)
            continue
        if np.linalg.norm(P[0] - P[-1]) < 1e-3 + 0.01 * fit[2] and len(P) > 20:
            b.circle(fit[0], fit[1], fit[2], w, dash)
        else:
            arc = arc_from_3pts(P[0], P[len(P) // 2], P[-1])
            if arc is not None:
                b.arc(arc[0], arc[1], arc[2], arc[3], arc[4], w, dash)


def _even_odd(S, clip=None):
    """Subpath rings (n, 2) combined by the even-odd rule, cut to clip (x0, y0, x1, y1)."""
    from shapely.geometry import Polygon, box

    g = None
    for a in S:
        p = Polygon(a)
        if not p.is_valid:
            p = p.buffer(0)
        if p.is_empty:
            continue
        g = p if g is None else g.symmetric_difference(p)
    if g is not None and clip is not None:
        g = g.intersection(box(*clip))
    return g


def _add_pdf_fill(b: DrawingBuilder, subs, ring, thin_out: list, max_thick: float = 0.6, clip=None) -> None:
    """A filled PDF path (mm). Thick shapes are poche (fill). Thin ones are lines drawn
    as filled outlines, common in exported artwork: a thin bar (4 corners) becomes the
    line along its middle; other thin shapes (curved outlines, glyphs) go to thin_out.

    Subpaths combine even-odd, as the page shows them: a ring inside another is a hole
    (a sheet border drawn as an outer and an inner rectangle is a thin frame, a wall
    poche keeps its openings), not one solid area over everything. clip (x0, y0, x1, y1,
    mm) cuts the shape to its clip region."""
    S = []
    for s in subs:
        a = np.asarray(s, dtype=np.float64)
        if len(a) >= 2 and np.linalg.norm(a[0] - a[-1]) < 1e-4:
            a = a[:-1]
        if len(a) >= 2:
            keep = np.r_[True, np.hypot(*np.diff(a, axis=0).T) > 1e-4]
            a = a[keep]
        if len(a) >= 3:
            S.append(a)
    area = perim = 0.0
    for a in S:
        x, y = a[:, 0], a[:, 1]
        area += abs(0.5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1)))
        perim += float(np.hypot(*(np.roll(a, -1, axis=0) - a).T).sum())
    if len(S) > 1 or clip is not None:
        g = _even_odd(S, clip)
        if g is None or g.is_empty:
            return
        polys = [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and not q.is_empty]
        area, perim = float(g.area), float(g.length)
        if perim <= 0:
            return
        if 2.0 * area / perim >= max_thick:
            for q in polys:
                b.fill(np.array(q.exterior.coords)[:-1], [np.array(h.coords)[:-1] for h in q.interiors])
            return
        if clip is not None:
            S = [np.array(q.exterior.coords)[:-1] for q in polys]
    else:
        if perim <= 0:
            return
        if 2.0 * area / perim >= max_thick:
            b.fill(ring if ring is not None else S[0])
            return
    for a in S:
        if len(a) == 4:
            e = [float(np.linalg.norm(a[(i + 1) % 4] - a[i])) for i in range(4)]
            if e[0] + e[2] <= e[1] + e[3]:
                m0, m1, th = (a[0] + a[1]) / 2, (a[2] + a[3]) / 2, (e[0] + e[2]) / 2
            else:
                m0, m1, th = (a[1] + a[2]) / 2, (a[3] + a[0]) / 2, (e[1] + e[3]) / 2
            if np.linalg.norm(m1 - m0) > 2.0 * th:
                b.line(m0[0], m0[1], m1[0], m1[1], lw_mm_to_weight(th), SOLID)
                continue
        thin_out.append(a)


def _clip_seg(a, b, R):
    """Part of segment a-b inside the rectangle R = (x0, y0, x1, y1), or None (Liang-Barsky)."""
    x0, y0, x1, y1 = R
    dx, dy = b[0] - a[0], b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, a[0] - x0), (dx, x1 - a[0]), (-dy, a[1] - y0), (dy, y1 - a[1])):
        if abs(p) < 1e-12:
            if q < 0:
                return None
            continue
        t = q / p
        if p < 0:
            if t > t1:
                return None
            t0 = max(t0, t)
        else:
            if t < t0:
                return None
            t1 = min(t1, t)
    if t1 - t0 < 1e-9:
        return None
    return (a[0] + t0 * dx, a[1] + t0 * dy), (a[0] + t1 * dx, a[1] + t1 * dy)


def _clip_ring(ring, R):
    """Polygon clipped to the rectangle R (Sutherland-Hodgman)."""
    x0, y0, x1, y1 = R
    pts = [tuple(p) for p in ring]
    for k, lim, lo in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        if not pts:
            break

        def inside(p):
            return p[k] >= lim if lo else p[k] <= lim

        def cut(p, q):
            t = (lim - p[k]) / (q[k] - p[k])
            return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))

        res = []
        for i, q in enumerate(pts):
            p = pts[i - 1]
            if inside(q):
                if not inside(p):
                    res.append(cut(p, q))
                res.append(q)
            elif inside(p):
                res.append(cut(p, q))
        pts = res
    return pts


# PDF optional-content layers that hold hatching or poche (CAD exports keep layer
# names): their strokes become hatch lines, i.e. fill targets, not line targets
HATCH_LAYER = re.compile(r"HATCH|PATT|POCHE|INSUL|GRAVEL|EARTH", re.I)
HATCH_LAYER_SKIP = re.compile(r"TITLE|LOGO|Fill & Sign|LTG|LIGHTING|letter", re.I)


def is_hatch_layer(name: str) -> bool:
    return bool(name) and bool(HATCH_LAYER.search(name)) and not HATCH_LAYER_SKIP.search(name)


class _HatchSink:
    """Stands in for the DrawingBuilder while load_pdf reads a path on a hatch layer:
    strokes go to hatch lines (arcs and curves as short chords), fills stay fills."""

    def __init__(self, b: DrawingBuilder) -> None:
        self.b, self.n = b, 0

    def line(self, x1, y1, x2, y2, w=None, dash=None) -> None:
        self.b.hatch_line(x1, y1, x2, y2)
        self.n += 1

    def polyline(self, pts, w=None, closed=False, dash=None) -> None:
        P = [tuple(q) for q in pts]
        if closed and len(P) > 2:
            P.append(P[0])
        for a, c in zip(P[:-1], P[1:]):
            self.line(a[0], a[1], c[0], c[1])

    def curve(self, pts, w=None, closed=False, dash=None) -> None:
        self.polyline(pts, closed=closed)

    def arc(self, cx, cy, r, start_deg, sweep_deg, w=None, dash=None) -> None:
        n = max(4, int(abs(sweep_deg) / 15.0))
        t = np.radians(start_deg + np.linspace(0.0, sweep_deg, n + 1))
        self.polyline(list(zip(cx + r * np.cos(t), cy + r * np.sin(t))))

    def circle(self, cx, cy, r, w=None, dash=None) -> None:
        self.arc(cx, cy, r, 0.0, 360.0)

    def fill(self, exterior, holes=None) -> None:
        self.b.fill(exterior, holes)


def load_pdf(path: str, pages: Optional[Sequence[int]] = None, min_paths: int = 1) -> List[Drawing]:
    """Vector content of PDF pages as drawings in paper mm. Pages without vector paths are skipped.
    Only what the page shows: paths are cut to their clip regions, and transparent or
    white strokes, pale fills and very wide strokes (shading bands) are left out."""
    import fitz

    out = []
    doc = fitz.open(path)
    kpt = 25.4 / 72.0
    for pno in pages if pages is not None else range(len(doc)):
        page = doc[pno]
        Hpt = page.rect.height
        # paths and text come in the unrotated page's frame; a page with /Rotate is shown
        # (and rendered) turned, so points go through its rotation matrix to the page as
        # seen, and clipping uses the unrotated page rectangle
        rm = page.rotation_matrix if page.rotation % 360 else None
        paths = page.get_drawings(extended=True)
        if sum(1 for p in paths if p.get("type") not in ("clip", "group")) < min_paths:
            continue
        B = DrawingBuilder()
        b = B
        sink = _HatchSink(B)  # paths on hatch layers (see HATCH_LAYER)
        layered = False

        def P(p):
            if rm is not None:
                p = p * rm
            return np.array([p.x * kpt, (Hpt - p.y) * kpt])

        def Pxy(x, y):
            if rm is not None:
                q = fitz.Point(x, y) * rm
                x, y = q.x, q.y
            return np.array([x * kpt, (Hpt - y) * kpt])

        def lum(c):
            c = tuple(c or (0.0, 0.0, 0.0))
            return c[0] if len(c) == 1 else 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]

        pr = page.rect * page.derotation_matrix if rm is not None else page.rect
        thin_polys = []  # thin filled shapes that are no straight bar: outlined strokes, glyphs
        stack = []  # (level, clip rectangle in points) of the clips and groups in force
        for pth in paths:
            typ = pth.get("type") or ""
            lev = int(pth.get("level") or 0)
            while stack and stack[-1][0] >= lev:
                stack.pop()
            cur = stack[-1][1] if stack else (pr.x0, pr.y0, pr.x1, pr.y1)
            if typ in ("clip", "group"):
                sc = pth.get("scissor") if typ == "clip" else None
                if sc is not None:
                    cur = (max(cur[0], sc.x0), max(cur[1], sc.y0), min(cur[2], sc.x1), min(cur[3], sc.y1))
                stack.append((lev, cur))
                continue
            R = cur
            if R[2] <= R[0] or R[3] <= R[1]:
                continue
            rect = pth.get("rect")
            if rect is not None and (rect.x1 < R[0] or rect.x0 > R[2] or rect.y1 < R[1] or rect.y0 > R[3]):
                continue
            tol = 0.01
            clipped = rect is None or not (rect.x0 >= R[0] - tol and rect.y0 >= R[1] - tol
                                           and rect.x1 <= R[2] + tol and rect.y1 <= R[3] + tol)
            # white strokes are invisible on paper (or highlights on dark shapes), and
            # white or pale fills are masks over earlier lines or background panels,
            # not ink: neither is a line or a poche to trace
            sop, fop = pth.get("stroke_opacity"), pth.get("fill_opacity")
            stroke = ("s" in typ and pth.get("color") is not None and lum(pth.get("color")) < 0.92
                      and (sop is None or sop >= 0.3) and (pth.get("width") or 0.0) * kpt <= 1.5)
            fill = ("f" in typ and pth.get("fill") is not None and lum(pth.get("fill")) < 0.85
                    and (fop is None or fop >= 0.3))
            if not stroke and not fill:
                continue
            lay = pth.get("layer") or ""
            layered = layered or bool(lay)
            b = sink if is_hatch_layer(lay) else B
            w = lw_mm_to_weight((pth.get("width") or 0.0) * kpt)
            dashes = (pth.get("dashes") or "").strip()
            dash = SOLID if dashes in ("", "[] 0", "[] 0.0") else DASHED
            if clipped:
                # partly outside its clip region: straight pieces cut exactly, curves
                # as polylines of their inside runs, the fill ring cut to the region
                ring_pt = []
                subs_pt = []  # the fill's subpaths (page points), combined even-odd

                def sp_add(pts, new=False):
                    if new or not subs_pt or math.hypot(subs_pt[-1][-1][0] - pts[0][0], subs_pt[-1][-1][1] - pts[0][1]) > 1e-4:
                        subs_pt.append([pts[0]])
                    subs_pt[-1].extend(pts[1:])

                run = []

                def end_run():
                    if len(run) >= 2:
                        b.curve([tuple(Pxy(*q)) for q in run], w, dash=dash)
                    run.clear()

                def seg(a, c):
                    s = _clip_seg(a, c, R)
                    if s is not None:
                        q0, q1 = Pxy(*s[0]), Pxy(*s[1])
                        b.line(q0[0], q0[1], q1[0], q1[1], w, dash)

                for it in pth["items"]:
                    op = it[0]
                    if op == "l":
                        a, c = (it[1].x, it[1].y), (it[2].x, it[2].y)
                        ring_pt += [a, c]
                        sp_add([a, c])
                        if stroke:
                            end_run()
                            seg(a, c)
                    elif op == "c":
                        Q = _bezier(*(np.array([q.x, q.y]) for q in it[1:5]), 9)
                        ring_pt += [tuple(q) for q in Q]
                        sp_add([tuple(q) for q in Q])
                        if stroke:
                            for a, c in zip(Q[:-1], Q[1:]):
                                s = _clip_seg(tuple(a), tuple(c), R)
                                if s is None:
                                    end_run()
                                    continue
                                if run and math.hypot(run[-1][0] - s[0][0], run[-1][1] - s[0][1]) > 1e-6:
                                    end_run()
                                if not run:
                                    run.append(s[0])
                                run.append(s[1])
                    elif op in ("re", "qu"):
                        if op == "re":
                            rc = it[1]
                            q = [rc.tl, rc.tr, rc.br, rc.bl]
                        else:
                            qd = it[1]
                            q = [qd.ul, qd.ur, qd.lr, qd.ll]
                        q = [(v.x, v.y) for v in q]
                        ring_pt += q
                        sp_add(q, new=True)
                        if stroke:
                            end_run()
                            for i in range(4):
                                seg(q[i], q[(i + 1) % 4])
                if stroke:
                    end_run()
                if fill and len(ring_pt) >= 3:
                    c0, c1 = Pxy(R[0], R[1]), Pxy(R[2], R[3])
                    clip = (min(c0[0], c1[0]), min(c0[1], c1[1]), max(c0[0], c1[0]), max(c0[1], c1[1]))
                    _add_pdf_fill(b, [np.array([Pxy(*q) for q in sp]) for sp in subs_pt], None, thin_polys, clip=clip)
                continue
            ring = []
            subs = []  # the fill's subpaths, for telling thin shapes (outlined strokes) from poche
            curves = []

            def sub_add(pts, new=False):
                if new or not subs or np.linalg.norm(subs[-1][-1] - pts[0]) > 1e-4:
                    subs.append([pts[0]])
                subs[-1].extend(pts[1:])

            def flush():
                if curves:
                    _curves_to_arcs(list(curves), b, w, dash)
                    curves.clear()

            for it in pth["items"]:
                op = it[0]
                if op == "l":
                    a, c = P(it[1]), P(it[2])
                    ring += [a, c]
                    sub_add([a, c])
                    if stroke:
                        flush()
                        b.line(a[0], a[1], c[0], c[1], w, dash)
                elif op == "c":
                    p0, c1, c2, p3 = (P(q) for q in it[1:5])
                    bz = list(_bezier(p0, c1, c2, p3, 6))
                    ring += bz
                    sub_add(bz)
                    if stroke:
                        curves.append((p0, c1, c2, p3))
                elif op in ("re", "qu"):
                    if op == "re":
                        rc = it[1]
                        q = [P(rc.tl), P(rc.tr), P(rc.br), P(rc.bl)]
                    else:
                        qd = it[1]
                        q = [P(qd.ul), P(qd.ur), P(qd.lr), P(qd.ll)]
                    ring += q
                    sub_add(q, new=True)
                    if stroke:
                        flush()
                        b.polyline([tuple(v) for v in q], w, closed=True, dash=dash)
            if stroke:
                flush()
            if fill and len(ring) >= 3:
                _add_pdf_fill(b, subs, np.array(ring), thin_polys)

        b = B
        for block in page.get_text("dict").get("blocks", []):
            for line in block.get("lines", []):
                cx, cy = line.get("dir", (1.0, 0.0))
                if rm is not None:
                    cx, cy = rm.a * cx + rm.c * cy, rm.b * cx + rm.d * cy
                ang = math.degrees(math.atan2(-cy, cx))
                for span in line.get("spans", []):
                    s = span.get("text", "").strip()
                    if not s:
                        continue
                    ox, oy = span["origin"]
                    if rm is not None:
                        q = fitz.Point(ox, oy) * rm
                        ox, oy = q.x, q.y
                    h = span.get("size", 8.0) * 0.7 * kpt
                    b.text(ox * kpt, (Hpt - oy) * kpt, h, s, ang)
        d = b.build(name=f"{os.path.basename(path)}#p{pno + 1}")
        d.ink_polys = thin_polys  # ink without exact vectors: left out of the metrics (vec_pdfreal)
        # the page keeps CAD layers: hatching is known from them (hatch_layers), so dense
        # line art elsewhere is not hatching (vec_render.render_scene)
        d.layered, d.hatch_layers = layered, sink.n > 0
        out.append(clean_drawing(d, tol=0.05))
    return out


def pdf_page_is_vector(path: str, page: int = 0, min_paths: int = 50) -> bool:
    import fitz

    with fitz.open(path) as doc:
        return len(doc[page].get_drawings()) >= min_paths


# ============================================================================
# SVG (e.g. the original FloorPlanCAD release)
# ============================================================================


def load_svg(path: str, thick_semantic_ids: Sequence[int] = ()) -> Drawing:
    """SVG paths -> drawing. Weights from relative stroke widths; elements whose
    semantic-id is in thick_semantic_ids are THICK (e.g. FloorPlanCAD wall ids)."""
    from svgpathtools import Arc, Line, svg2paths2

    paths, attrs, svg_attr = svg2paths2(path)
    import re

    def stroke_width(a):
        sw = a.get("stroke-width")
        if sw is None:
            m = re.search(r"stroke-width\s*:\s*([0-9.]+)", a.get("style", ""))
            sw = m.group(1) if m else None
        try:
            return float(sw) if sw is not None else None
        except ValueError:
            return None

    widths = [stroke_width(a) for a in attrs]
    known = sorted({w for w in widths if w is not None})
    wmax = known[-1] if known else 1.0

    def weight(a, sw):
        sid = a.get("semantic-id") or a.get("semantic_id")
        if sid is not None and sid.isdigit() and int(sid) in thick_semantic_ids:
            return THICK
        if sw is None or len(known) < 2:
            return MEDIUM
        if sw >= 0.66 * wmax:
            return THICK
        if sw >= 0.33 * wmax:
            return MEDIUM
        return THIN

    b = DrawingBuilder()
    for pth, a, sw in zip(paths, attrs, widths):
        w = weight(a, sw)
        run: list = []  # consecutive curved segments form one smooth curve

        def flush():
            if len(run) > 1:
                b.curve(run, w)
            run.clear()

        for seg in pth:
            p0 = (seg.start.real, -seg.start.imag)
            p1 = (seg.end.real, -seg.end.imag)
            if isinstance(seg, Line):
                flush()
                b.line(p0[0], p0[1], p1[0], p1[1], w)
            elif isinstance(seg, Arc) and abs(seg.radius.real - seg.radius.imag) < 1e-3 * max(abs(seg.radius), 1e-9):
                flush()
                m = seg.point(0.5)
                arc = arc_from_3pts(p0, (m.real, -m.imag), p1)
                if arc is not None:
                    b.arc(arc[0], arc[1], arc[2], arc[3], arc[4], w)
            else:
                if run and math.hypot(run[-1][0] - p0[0], run[-1][1] - p0[1]) > 1e-6:
                    flush()
                pts = [seg.point(t) for t in np.linspace(0, 1, 9)]
                run.extend((p.real, -p.imag) for p in (pts if not run else pts[1:]))
        flush()
    d = b.build(name=os.path.basename(path))
    d = clean_drawing(d, tol=1e-3 * max(1.0, max(d.bounds()[2] - d.bounds()[0], 1.0)))
    d.weights_known = len(known) >= 2 or bool(thick_semantic_ids)
    return d


# ============================================================================
# ArchCAD (json.zip of 980 x 980 floor plan slices)
# ============================================================================


def _archcad_ellipse(e: dict) -> Optional[np.ndarray]:
    """Points of an ArchCAD ELLIPSE. The file gives centre, major axis, ratio and the
    parameter span; the side of the minor axis is the one that lands on the stored
    start and end points."""
    c = np.asarray(e["center"], dtype=np.float64)
    mj = np.asarray(e["major_axis"], dtype=np.float64)
    ratio = float(e.get("ratio", 1.0))
    t0, t1 = float(e.get("start_param", 0.0)), float(e.get("end_param", 2 * math.pi))
    ccw = bool(e.get("is_ccw", True))
    span = (t1 - t0) % (2 * math.pi) if ccw else -((t0 - t1) % (2 * math.pi))
    if abs(span) < 1e-9:
        span = 2 * math.pi
    sp, ep = e.get("start_point"), e.get("end_point")
    n = int(np.clip(abs(span) / (2 * math.pi) * 96, 8, 96))
    t = t0 + np.linspace(0.0, span, n + 1)
    tol = 1e-3 * max(1.0, float(np.hypot(*mj)))
    for mn in (ratio * np.array([mj[1], -mj[0]]), ratio * np.array([-mj[1], mj[0]])):
        P = c + np.cos(t)[:, None] * mj + np.sin(t)[:, None] * mn
        if sp is None or ep is None or (np.hypot(*(P[0] - sp)) < tol and np.hypot(*(P[-1] - ep)) < tol):
            return P
    return None


def archcad_drawing(entities: Sequence[dict], name: str = "") -> Drawing:
    """ArchCAD slice -> drawing. Its coordinates are image pixels (y down) and are
    taken as they are: the drawing comes out mirrored, which the tile sampler does at
    random anyway. Arcs run counter-clockwise from start_angle to end_angle, or
    clockwise when direction is 1. Every stroke is 0.25 wide in the files, so line
    weights are unknown."""
    b = DrawingBuilder()
    for e in entities:
        typ = e.get("type")
        dash = _dash_from_name(e.get("linetype", ""))
        try:
            if typ == "LINE":
                (x1, y1), (x2, y2) = e["start"], e["end"]
                b.line(x1, y1, x2, y2, MEDIUM, dash)
            elif typ == "ARC":
                (cx, cy), r = e["center"], float(e["radius"])
                a0, a1 = float(e["start_angle"]), float(e["end_angle"])
                if int(e.get("direction", 0)) == 1:
                    a0, a1 = a1, a0
                sw = (a1 - a0) % 360.0
                b.arc(cx, cy, r, a0, sw if sw > 1e-6 else 360.0, MEDIUM, dash)
            elif typ == "CIRCLE":
                (cx, cy), r = e["center"], float(e["radius"])
                b.circle(cx, cy, r, MEDIUM, dash)
            elif typ == "ELLIPSE":
                P = _archcad_ellipse(e)
                if P is not None:
                    b.curve([tuple(p) for p in P], MEDIUM, dash=dash)
        except (KeyError, TypeError, ValueError):
            continue
    d = b.build(name=name)
    # units are pixels of the 980 px slice (about 14 mm): joints and doubled lines
    # closer than 0.05 px are one stroke
    d = clean_drawing(d, tol=0.05)
    d.weights_known = False
    return d


def load_archcad(zip_path: str, n: int = 6000, split: str = "train", seed: int = 0, min_ents: int = 60,
                 cache_dir: str = "cache_sources", verbose: bool = True) -> List[Drawing]:
    """A random subset of ArchCAD slices from its json.zip, cached as one pickle.

    split "train" or "eval": slices whose name hashes to 0 mod 10 are kept for
    evaluation. Slices are cut from larger plans, so neighbours of one plan can land
    on both sides: an ArchCAD eval score runs optimistic; FloorPlanCAD test_eval is
    the honest held-out set."""
    import json
    import zipfile

    key = hashlib.sha1(f"{os.path.abspath(zip_path)}|{os.path.getmtime(zip_path)}|{n}|{split}|{seed}|"
                       f"{min_ents}|archcad1".encode()).hexdigest()[:16]
    os.makedirs(cache_dir, exist_ok=True)
    cp = os.path.join(cache_dir, f"archcad_{split}_{key}.pkl")
    if os.path.exists(cp):
        with open(cp, "rb") as fh:
            out = pickle.load(fh)
        if verbose:
            print(f"[archcad] {len(out)} {split} slices from cache, {sum(d.n_primitives() for d in out)} primitives")
        return out
    z = zipfile.ZipFile(zip_path)
    names = sorted(nm for nm in z.namelist() if nm.endswith(".json"))
    want_eval = split == "eval"
    names = [nm for nm in names
             if (int(hashlib.md5(os.path.basename(nm).encode()).hexdigest(), 16) % 10 == 0) == want_eval]
    order = np.random.default_rng(seed).permutation(len(names))
    out, t0 = [], 0
    for i in order:
        if len(out) >= n:
            break
        nm = names[int(i)]
        try:
            ents = json.loads(z.read(nm)).get("entities", [])
        except Exception:
            continue
        if len(ents) < min_ents:
            continue
        d = archcad_drawing(ents, name="archcad_" + os.path.basename(nm)[:-5])
        if d.n_primitives() < min_ents:
            continue
        d.min_gap = estimate_min_gap(d)
        out.append(d)
        if verbose and len(out) % 500 == 0:
            print(f"[archcad] {len(out)}/{n} slices", flush=True)
    with open(cp, "wb") as fh:
        pickle.dump(out, fh)
    if verbose:
        print(f"[archcad] {len(out)} {split} slices, {sum(d.n_primitives() for d in out)} primitives")
    return out


# ============================================================================
# Loading folders with a cache
# ============================================================================


def estimate_min_gap(d: Drawing, q: float = 5.0) -> Optional[float]:
    """Narrowest gap between parallel lines side by side (a thin wall, a door leaf, a
    sill), as the q-th percentile over lines of each line's nearest parallel
    neighbour, in drawing units. The renderer keeps strokes thinner than that, so two
    lines of the drawing do not merge into one stroke in the image."""
    from scipy.spatial import cKDTree

    L = d.lines
    if len(L) < 2:
        return None
    v = L[:, 2:4] - L[:, 0:2]
    ln = np.hypot(v[:, 0], v[:, 1])
    ok = ln > 0
    L, v, ln = L[ok], v[ok], ln[ok]
    u = v / ln[:, None]
    ext = max(d.bounds()[2] - d.bounds()[0], d.bounds()[3] - d.bounds()[1], 1e-9)
    # samples every 1/8 of a line (at most 1/50 of the drawing apart), with their line
    P, own = [], []
    for i in range(len(L)):
        n = int(min(64, max(3, ln[i] / (ext / 50.0) * 2, 9)))
        t = np.linspace(0.1, 0.9, n)
        P.append(L[i, 0:2] + t[:, None] * v[i])
        own.append(np.full(n, i))
    P, own = np.vstack(P), np.concatenate(own)
    tree = cKDTree(P)
    best = np.full(len(L), np.inf)
    dd, kk = tree.query(P, k=min(12, len(P)))
    for a in range(1, dd.shape[1]):
        j = own[kk[:, a]]
        i = own
        m = (j != i) & (np.abs(np.einsum("ij,ij->i", u[i], u[j])) > 0.985)
        if not m.any():
            continue
        r = P[m] - L[j[m], 0:2]
        gap = np.abs(r[:, 0] * u[j[m], 1] - r[:, 1] * u[j[m], 0])
        # lines doubled closer than a pixel at any usual scale are one stroke (the
        # renderer merges them in the targets), not a gap to keep open
        keep = gap > ext / 400.0
        np.minimum.at(best, i[m][keep], gap[keep])
    best = best[np.isfinite(best)]
    return float(np.percentile(best, q)) if len(best) >= 3 else None


def load_any(path: str) -> List[Drawing]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".dxf":
        ds = [load_dxf(path)]
    elif ext == ".pdf":
        ds = load_pdf(path)
    elif ext == ".svg":
        ds = [load_svg(path)]
    else:
        return []
    for d in ds:
        if d.min_gap is None:
            d.min_gap = estimate_min_gap(d)
    return ds


def load_pdf_pages(items: Sequence[str], cache_dir: str = "cache_sources", min_prims: int = 20,
                   verbose: bool = True) -> List[Drawing]:
    """Single pages of (large) PDFs, given as "path#page" (page counted from 0) or as a
    text file listing such lines; cached per page. For bid sets that keep CAD layers."""
    todo = []
    for it in items:
        if "#" not in it and os.path.isfile(it) and not it.lower().endswith(".pdf"):
            todo += [ln.strip() for ln in open(it, encoding="utf-8") if ln.strip() and not ln.startswith("#")]
        else:
            todo.append(it)
    os.makedirs(cache_dir, exist_ok=True)
    out = []
    for it in todo:
        path, pno = it.rsplit("#", 1)
        pno = int(pno)
        key = hashlib.sha1(f"{os.path.abspath(path)}|{os.path.getmtime(path)}|{pno}|v3p8L".encode()).hexdigest()[:16]
        cp = os.path.join(cache_dir, "pg_" + key + ".pkl")
        try:
            if os.path.exists(cp):
                with open(cp, "rb") as fh:
                    ds = pickle.load(fh)
            else:
                ds = load_pdf(path, pages=[pno])
                for d in ds:
                    if d.min_gap is None:
                        d.min_gap = estimate_min_gap(d)
                with open(cp, "wb") as fh:
                    pickle.dump(ds, fh)
        except Exception as exc:
            if verbose:
                print(f"[pages] skipped {it}: {exc}")
            continue
        ds = [d for d in ds if d.n_primitives() >= min_prims]
        for d in ds:
            d.pdf_path, d.pdf_page = path, pno
        out += ds
    if verbose:
        print(f"[pages] {len(out)} pages, {sum(d.n_primitives() for d in out)} primitives, "
              f"{sum(len(d.hatch_lines) for d in out)} hatch-layer lines")
    return out


def load_sources(dirs: Sequence[str], cache_dir: str = "cache_sources", min_prims: int = 20,
                 verbose: bool = True) -> List[Drawing]:
    """All DXF/PDF/SVG drawings under the given folders (recursive), cached as pickles."""
    files = []
    for d in dirs:
        if os.path.isfile(d):
            files.append(d)
            continue
        for ext in SOURCE_EXTS:
            files += glob.glob(os.path.join(d, "**", "*" + ext), recursive=True)
    os.makedirs(cache_dir, exist_ok=True)
    out = []
    for f in sorted(set(files)):
        ver = "v3p7" if f.lower().endswith(".pdf") else "v3"  # p4: load_pdf keeps only what the page shows; p6: fills even-odd; p7: rotated pages turned as shown
        key = hashlib.sha1(f"{os.path.abspath(f)}|{os.path.getmtime(f)}|{ver}".encode()).hexdigest()[:16]
        cp = os.path.join(cache_dir, key + ".pkl")
        try:
            if os.path.exists(cp):
                with open(cp, "rb") as fh:
                    ds = pickle.load(fh)
            else:
                ds = load_any(f)
                with open(cp, "wb") as fh:
                    pickle.dump(ds, fh)
        except Exception as exc:
            if verbose:
                print(f"[sources] skipped {f}: {exc}")
            continue
        ds = [d for d in ds if d.n_primitives() >= min_prims]
        if verbose:
            print(f"[sources] {f}: {len(ds)} drawing(s), {sum(d.n_primitives() for d in ds)} primitives")
        out += ds
    return out


def write_drawing_dxf(d: Drawing, path: str) -> None:
    """Writes a drawing to DXF (mm), e.g. to inspect a procedural plan in CAD."""
    import ezdxf

    from archivectorizer.vec_core import WEIGHT_LW

    doc = ezdxf.new("R2010", setup=True)
    doc.header["$INSUNITS"] = 4
    doc.header["$LWDISPLAY"] = 1
    for w, nm in ((THICK, "W030"), (MEDIUM, "W009"), (THIN, "W005")):
        doc.layers.add(nm, lineweight=WEIGHT_LW[w])
    doc.layers.add("HATCH", lineweight=5, color=8)
    doc.layers.add("TEXT", lineweight=9, color=2)
    lname = {THICK: "W030", MEDIUM: "W009", THIN: "W005"}
    ltype = {SOLID: "CONTINUOUS", DASHED: "DASHED", DASHDOT: "CENTER"}
    msp = doc.modelspace()
    for (x1, y1, x2, y2), w, dsh in zip(d.lines, d.line_w, d.line_dash):
        msp.add_line((x1, y1), (x2, y2), dxfattribs={"layer": lname[int(w)], "linetype": ltype[int(dsh)]})
    for (cx, cy, r, a0, sw), w, dsh in zip(d.arcs, d.arc_w, d.arc_dash):
        msp.add_arc((cx, cy), r, a0, (a0 + sw) % 360.0, dxfattribs={"layer": lname[int(w)], "linetype": ltype[int(dsh)]})
    for (cx, cy, r), w, dsh in zip(d.circles, d.circle_w, d.circle_dash):
        msp.add_circle((cx, cy), r, dxfattribs={"layer": lname[int(w)], "linetype": ltype[int(dsh)]})
    for P, w, dsh in d.curves:
        msp.add_spline(fit_points=[(float(x), float(y)) for x, y in P[:: max(1, len(P) // 200)]],
                       dxfattribs={"layer": lname[int(w)], "linetype": ltype[int(dsh)]})
    for x1, y1, x2, y2 in d.hatch_lines:
        msp.add_line((x1, y1), (x2, y2), dxfattribs={"layer": "HATCH"})
    for x, y, h, a, s in d.texts:
        msp.add_text(s, height=h, rotation=a, dxfattribs={"layer": "TEXT"}).set_placement((x, y))
    doc.saveas(path)
