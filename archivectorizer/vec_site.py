"""Procedural site plans with freehand symbols: training data for curved and irregular strokes.

Floor plans are almost all straight lines and true arcs. Site plans and entourage
blocks (trees, shrubs, people, rocks, ponds, paths) are smooth or wobbly freehand
outlines. The network learns from these that any stroke is a line to trace, so it
does not mistake squiggly symbols for text. Units are mm, y up.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np

from archivectorizer.vec_core import DASHED, MEDIUM, SOLID, THICK, THIN, Drawing, DrawingBuilder

S_MIN, S_MAX = 0.02, 0.07  # pixels per mm: a 512 px tile shows 7-26 m
SITE_WORDS = ["TRAWNIK", "PLAC ZABAW", "BOISKO", "TARAS", "OCZKO WODNE", "PARKING", "ZIELEN", "WEJSCIE",
              "designed by", "www.example.com", "Plac", "taras", "+0.35", "-0.15", "P=124 m2", "A-A", "N",
              "drzewo do wyciecia", "projektowane", "istniejace", "lawka L1", "kosz K2", "ogrod deszczowy"]


def _w(rng: np.random.Generator) -> int:
    r = rng.random()
    return THIN if r < 0.5 else (MEDIUM if r < 0.9 else THICK)


def _n_pts(length_mm: float) -> int:
    """Vertices for a smooth curve: about 1.2 px apart at the largest render scale."""
    return int(np.clip(length_mm * S_MAX / 1.2, 12, 3000))


def catmull_rom(P: np.ndarray, closed: bool, n_total: int) -> np.ndarray:
    """Smooth curve through control points P (centripetal-ish uniform Catmull-Rom)."""
    P = np.asarray(P, np.float64)
    if closed:
        Q = np.vstack([P[-1:], P, P[:2]])
        segs = len(P)
    else:
        Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
        segs = len(P) - 1
    per = max(2, n_total // max(segs, 1))
    out = []
    t = np.linspace(0, 1, per, endpoint=False)[:, None]
    for i in range(segs):
        p0, p1, p2, p3 = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    C = np.vstack(out)
    return np.vstack([C, C[:1]]) if closed else np.vstack([C, P[-1:]])


def blob(rng, cx, cy, R, amp=0.25, k_max=5, wobble=0.0, k_wob=(10, 28), aspect=1.0, rot=0.0) -> np.ndarray:
    """Closed smooth outline: radius with random low harmonics and optional fine wobble."""
    n = _n_pts(2 * math.pi * R * (1 + wobble * 3))
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    r = np.ones(n)
    for k in range(2, k_max + 1):
        r += rng.normal(0, amp / k) * np.cos(k * t + rng.uniform(0, 2 * math.pi))
    if wobble > 0:
        for k in rng.integers(k_wob[0], k_wob[1], 3):
            r += wobble * rng.uniform(0.3, 1.0) * np.cos(k * t + rng.uniform(0, 2 * math.pi))
    r = np.clip(r, 0.35, None) * R
    x, y = r * np.cos(t) * aspect, r * np.sin(t)
    c, s = math.cos(rot), math.sin(rot)
    P = np.stack([cx + c * x - s * y, cy + s * x + c * y], 1)
    return np.vstack([P, P[:1]])


class _Site:
    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.b = DrawingBuilder()
        self.W = float(rng.uniform(25000, 55000))
        self.H = float(rng.uniform(25000, 55000))

    # --- symbols ----------------------------------------------------------------
    def tree_cloud(self, x, y, R):
        """CAD revision-cloud crown: arcs bulging out between points on a circle."""
        rng, b, w = self.rng, self.b, _w(self.rng)
        n = int(rng.integers(7, 18))
        t = np.sort(rng.uniform(0, 2 * math.pi, n)) if rng.random() < 0.4 else np.linspace(0, 2 * math.pi, n, endpoint=False)
        rr = R * rng.uniform(0.9, 1.1, n)
        P = np.stack([x + rr * np.cos(t), y + rr * np.sin(t)], 1)
        bulge = rng.uniform(0.25, 0.5)
        for i in range(n):
            a, c = P[i], P[(i + 1) % n]
            mid = 0.5 * (a + c)
            d = c - a
            L = float(np.hypot(*d))
            if L < 1e-6:
                continue
            out = np.array([d[1], -d[0]]) / L  # outward for CCW order
            m = mid + out * L * bulge
            pts = catmull_rom(np.array([a, m, c]), False, _n_pts(L * 1.4))
            b.curve(pts, w)
        if rng.random() < 0.6:
            b.circle(x, y, R * rng.uniform(0.04, 0.08), THIN)
        if rng.random() < 0.4:
            k = R * 0.15
            b.line(x - k, y, x + k, y, THIN)
            b.line(x, y - k, x, y + k, THIN)

    def tree_freehand(self, x, y, R):
        """Hand-drawn crown: wobbly outline with loose inner squiggles (entourage style)."""
        rng, b, w = self.rng, self.b, _w(self.rng)
        b.curve(blob(rng, x, y, R, amp=0.3, wobble=rng.uniform(0.02, 0.06)), w)
        for _ in range(int(rng.integers(2, 9))):
            r = R * rng.uniform(0.1, 0.6)
            a = rng.uniform(0, 2 * math.pi)
            cx, cy = x + r * math.cos(a), y + r * math.sin(a)
            if rng.random() < 0.5:
                b.curve(blob(rng, cx, cy, R * rng.uniform(0.08, 0.25), amp=0.4, wobble=rng.uniform(0, 0.05)), THIN)
            else:
                self.squiggle(cx, cy, R * rng.uniform(0.1, 0.3), THIN)

    def squiggle(self, x, y, size, w):
        rng = self.rng
        k = int(rng.integers(3, 7))
        P = np.cumsum(rng.normal(0, size / 2.5, (k, 2)), axis=0) + [x, y]
        L = float(np.hypot(*np.diff(P, axis=0).T).sum())
        if L > 1e-3:
            self.b.curve(catmull_rom(P, False, _n_pts(L * 1.3)), w)

    def shrub(self, x, y, R):
        self.b.curve(blob(self.rng, x, y, R, amp=0.35, wobble=self.rng.uniform(0.03, 0.1), k_wob=(8, 20)), _w(self.rng))

    def rock(self, x, y, R):
        rng, b, w = self.rng, self.b, _w(self.rng)
        n = int(rng.integers(5, 9))
        t = np.sort(rng.uniform(0, 2 * math.pi, n))
        r = R * rng.uniform(0.6, 1.0, n)
        P = [(x + r[i] * math.cos(t[i]), y + r[i] * math.sin(t[i])) for i in range(n)]
        b.polyline(P, w, closed=True)
        if rng.random() < 0.6:
            i, j = rng.choice(n, 2, replace=False)
            b.line(*P[i], (P[j][0] + x) / 2, (P[j][1] + y) / 2, THIN)

    def leaf(self, x, y, L):
        rng, b = self.rng, self.b
        a = rng.uniform(0, 2 * math.pi)
        u = np.array([math.cos(a), math.sin(a)])
        n = np.array([-u[1], u[0]])
        p0, p1 = np.array([x, y]) - u * L / 2, np.array([x, y]) + u * L / 2
        wd = L * rng.uniform(0.2, 0.35)
        side1 = catmull_rom(np.array([p0, (p0 + p1) / 2 + n * wd, p1]), False, _n_pts(L * 1.2))
        side2 = catmull_rom(np.array([p1, (p0 + p1) / 2 - n * wd, p0]), False, _n_pts(L * 1.2))
        b.curve(np.vstack([side1, side2[1:]]), THIN)
        if rng.random() < 0.7:
            b.line(*(p0 + u * L * 0.1), *(p1 - u * L * 0.15), THIN)

    def person(self, x, y, s):
        """Top view figure: head, shoulders, arms as freehand curves."""
        rng, b, w = self.rng, self.b, _w(self.rng)
        rot = rng.uniform(0, 2 * math.pi)
        b.push(x, y, math.degrees(rot))
        b.curve(blob(rng, 0, 0, s * 0.22, amp=0.1, aspect=1.0), w)
        b.curve(blob(rng, 0, -s * 0.05, s * 0.5, amp=0.12, aspect=0.45, rot=math.pi / 2), w)
        for sgn in (-1, 1):
            P = np.array([[sgn * s * 0.45, -s * 0.05], [sgn * s * rng.uniform(0.5, 0.8), s * rng.uniform(-0.2, 0.4)],
                          [sgn * s * rng.uniform(0.4, 0.9), s * rng.uniform(0.2, 0.8)]])
            b.curve(catmull_rom(P, False, _n_pts(s * 1.5)), w)
        if rng.random() < 0.5:
            P = np.array([[-s * 0.15, s * 0.1], [0, s * rng.uniform(0.5, 1.0)], [s * 0.15, s * 0.1]])
            b.curve(catmull_rom(P, False, _n_pts(s * 1.5)), THIN)
        b.pop()

    def animal(self, x, y, s):
        rng, b = self.rng, self.b
        rot = rng.uniform(0, 2 * math.pi)
        b.push(x, y, math.degrees(rot))
        b.curve(blob(rng, 0, 0, s * 0.5, amp=0.15, aspect=0.5), THIN)
        b.curve(blob(rng, s * 0.55, 0, s * 0.18, amp=0.15), THIN)
        self.squiggle(-s * 0.55, 0, s * 0.25, THIN)
        b.pop()

    def umbrella(self, x, y, R):
        rng, b, w = self.rng, self.b, _w(self.rng)
        n = int(rng.integers(6, 11))
        a0 = rng.uniform(0, 2 * math.pi)
        P = [(x + R * math.cos(a0 + 2 * math.pi * i / n), y + R * math.sin(a0 + 2 * math.pi * i / n)) for i in range(n)]
        if rng.random() < 0.5:
            b.polyline(P, w, closed=True)
        else:  # scalloped fabric edge
            for i in range(n):
                p, q = np.array(P[i]), np.array(P[(i + 1) % n])
                m = 0.5 * (p + q)
                m = m + (m - [x, y]) / max(np.hypot(*(m - [x, y])), 1e-9) * R * 0.06
                b.curve(catmull_rom(np.array([p, m, q]), False, _n_pts(R)), w)
        for p in P:
            b.line(x, y, p[0], p[1], THIN)
        b.circle(x, y, R * 0.04, THIN)

    def bench(self, x, y, L):
        rng, b = self.rng, self.b
        wd = rng.uniform(450, 700)
        b.push(x, y, float(rng.choice([0, 90, rng.uniform(0, 180)])))
        b.rect(-L / 2, -wd / 2, L / 2, wd / 2, _w(rng))
        n = int(rng.integers(3, 6))
        for i in range(1, n):
            yy = -wd / 2 + wd * i / n
            b.line(-L / 2, yy, L / 2, yy, THIN)
        b.pop()

    def deck(self, x, y, Wd, Hd):
        rng, b = self.rng, self.b
        rot = float(rng.choice([0, 90, rng.uniform(0, 180)]))
        b.push(x, y, rot)
        b.rect(-Wd / 2, -Hd / 2, Wd / 2, Hd / 2, _w(rng))
        sp = rng.uniform(150, 300)
        k = -Wd / 2 + sp
        while k < Wd / 2 - 1:
            b.line(k, -Hd / 2, k, Hd / 2, THIN)
            k += sp
        b.pop()

    def net(self, x, y, R):
        rng, b = self.rng, self.b
        b.push(x, y, rng.uniform(0, 90))
        corners = [(-R, -R), (R, -R), (R, R), (-R, R)]
        for i in range(4):  # star-shaped frame with inward-curved sides
            p, q = np.array(corners[i]), np.array(corners[(i + 1) % 4])
            m = 0.5 * (p + q) * rng.uniform(0.6, 0.8)
            b.curve(catmull_rom(np.array([p, m, q]), False, _n_pts(2 * R)), MEDIUM)
        sp = max(150.0, R / rng.uniform(4, 8))
        k = -R * 0.7
        while k <= R * 0.7:
            b.line(k, -R * 0.7, k, R * 0.7, THIN)
            b.line(-R * 0.7, k, R * 0.7, k, THIN)
            k += sp
        b.pop()

    def court(self, x, y):
        rng, b = self.rng, self.b
        L, Wc = rng.uniform(15000, 28000), rng.uniform(8000, 15000)
        b.push(x, y, float(rng.choice([0, 90])))
        b.rect(-L / 2 - 1000, -Wc / 2 - 1000, L / 2 + 1000, Wc / 2 + 1000, _w(rng))
        b.rect(-L / 2, -Wc / 2, L / 2, Wc / 2, MEDIUM)
        b.line(0, -Wc / 2, 0, Wc / 2, MEDIUM)
        b.circle(0, 0, 1800, MEDIUM)
        for sgn in (-1, 1):
            b.arc(sgn * L / 2, 0, Wc * 0.42, 90 if sgn > 0 else 270, 180, MEDIUM)
            b.rect(min(sgn * L / 2, sgn * (L / 2 - 5800)), -2450, max(sgn * L / 2, sgn * (L / 2 - 5800)), 2450, THIN)
            b.arc(sgn * (L / 2 - 5800), 0, 1800, 270 if sgn > 0 else 90, 180, THIN)
        b.pop()

    def pond(self, x, y, R):
        rng, b, w = self.rng, self.b, _w(self.rng)
        P = blob(rng, x, y, R, amp=0.35, k_max=4)
        b.curve(P, w)
        if rng.random() < 0.5:
            try:
                from shapely.geometry import Polygon

                inner = Polygon(P).buffer(-rng.uniform(300, 900))
                if not inner.is_empty and inner.geom_type == "Polygon":
                    b.curve(np.array(inner.exterior.coords), THIN, dash=DASHED if rng.random() < 0.3 else SOLID)
            except Exception:
                pass

    def path(self):
        rng, b = self.rng, self.b
        k = int(rng.integers(3, 6))
        P = np.stack([np.sort(rng.uniform(0, self.W, k)), rng.uniform(0, self.H, k)], 1)
        if rng.random() < 0.5:
            P = P[:, ::-1]
        C = catmull_rom(P, False, _n_pts(float(np.hypot(*np.diff(P, axis=0).T).sum()) * 1.2))
        try:
            from shapely.geometry import LineString

            ls = LineString(C)
            hw = rng.uniform(600, 1500)
            w = _w(rng)
            for off in (-hw, hw):
                o = ls.offset_curve(off)
                if o.geom_type == "LineString" and len(o.coords) > 2:
                    b.curve(np.array(o.coords), w)
            if rng.random() < 0.3:
                b.curve(C, THIN, dash=DASHED)
        except Exception:
            b.curve(C, _w(rng))

    def label(self, x, y):
        rng = self.rng
        s = str(rng.choice(SITE_WORDS))
        if rng.random() < 0.3:
            s = s.upper()
        self.b.text(x, y, float(rng.uniform(250, 900)), s, float(rng.choice([0, 0, 0, 90, rng.uniform(0, 360)])))

    # --- composition -------------------------------------------------------------
    def build(self) -> Drawing:
        rng = self.rng
        for _ in range(int(rng.integers(0, 3))):
            self.pond(rng.uniform(0, self.W), rng.uniform(0, self.H), rng.uniform(3000, 9000))
        for _ in range(int(rng.integers(0, 3))):
            self.path()
        if rng.random() < 0.35:
            self.court(rng.uniform(0, self.W), rng.uniform(0, self.H))
        cell = rng.uniform(4000, 8000)
        kinds = ["tree_cloud", "tree_freehand", "tree_freehand", "shrub", "rock", "leaf", "person", "person",
                 "animal", "umbrella", "bench", "deck", "net", "label", "squiggle", "empty"]
        for gx in np.arange(0, self.W, cell):
            for gy in np.arange(0, self.H, cell):
                x, y = gx + rng.uniform(0.2, 0.8) * cell, gy + rng.uniform(0.2, 0.8) * cell
                k = str(rng.choice(kinds))
                if k == "tree_cloud":
                    self.tree_cloud(x, y, rng.uniform(1200, 4000))
                elif k == "tree_freehand":
                    self.tree_freehand(x, y, rng.uniform(1200, 4000))
                elif k == "shrub":
                    for _ in range(int(rng.integers(1, 5))):
                        self.shrub(x + rng.normal(0, 800), y + rng.normal(0, 800), rng.uniform(300, 1200))
                elif k == "rock":
                    for _ in range(int(rng.integers(1, 4))):
                        self.rock(x + rng.normal(0, 600), y + rng.normal(0, 600), rng.uniform(250, 900))
                elif k == "leaf":
                    for _ in range(int(rng.integers(1, 4))):
                        self.leaf(x + rng.normal(0, 800), y + rng.normal(0, 800), rng.uniform(250, 700))
                elif k == "person":
                    for _ in range(int(rng.integers(1, 3))):
                        self.person(x + rng.normal(0, 500), y + rng.normal(0, 500), rng.uniform(550, 1100))
                elif k == "animal":
                    self.animal(x, y, rng.uniform(500, 1000))
                elif k == "umbrella":
                    self.umbrella(x, y, rng.uniform(1100, 1800))
                elif k == "bench":
                    self.bench(x, y, rng.uniform(1500, 3000))
                elif k == "deck":
                    self.deck(x, y, rng.uniform(1500, 5000), rng.uniform(1500, 5000))
                elif k == "net":
                    self.net(x, y, rng.uniform(800, 1800))
                elif k == "label":
                    self.label(x, y)
                elif k == "squiggle":
                    for _ in range(int(rng.integers(1, 4))):
                        self.squiggle(x, y, rng.uniform(200, 900), THIN)
        return self.b.build(name="procedural_site", scale_range=(S_MIN, S_MAX), min_gap=150.0)


def procedural_site(rng: np.random.Generator) -> Drawing:
    """A random site plan in mm with freehand trees, shrubs, people, rocks, ponds and paths."""
    return _Site(rng).build()
