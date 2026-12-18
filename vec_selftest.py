#!/usr/bin/env python3
"""Checks the pipeline without a trained network.

1. Oracle test: renders procedural tiles and runs stage 2 (extraction and
   clean-up) on their perfect target maps. The scores are the ceiling the
   network can reach; if they drop, the extraction got worse.
2. Loader round trips: a procedural plan written to DXF and to a vector PDF and
   read back must keep its primitives.

    python vec_selftest.py [--tiles 30] [--out selftest_out]
"""

from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np

from archivectorizer.vec_core import draw_prims, prim_endpoints, vector_metrics
from archivectorizer.vec_extract import extract_primitives, oracle_maps
from archivectorizer.vec_render import sample_tile
from archivectorizer.vec_sources import load_dxf, load_pdf, procedural_drawing, procedural_plan, write_drawing_dxf

KEYS = ("geom_f1", "cls_f1", "end_f1", "frag")


def oracle_test(n: int, out: str, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    acc = {k: [] for k in KEYS}
    rows, t_ext = [], 0.0
    for i in range(n):
        t = sample_tile(procedural_drawing(rng), rng)
        t0 = time.time()
        prims = extract_primitives(*oracle_maps(t))
        t_ext += time.time() - t0
        m = vector_metrics(prims, t["prims"], 512, 512, ignore=t["ignore"])
        for k in KEYS:
            acc[k].append(m[k])
        if i < 4:
            a = cv2.cvtColor(t["image"], cv2.COLOR_GRAY2BGR)
            b = draw_prims(np.full_like(a, 255), t["prims"])
            c = draw_prims(np.full_like(a, 255), prims)
            for p in prims:
                for e in prim_endpoints(p):
                    cv2.circle(c, (int(round(e[0])), int(round(e[1]))), 2, (0, 0, 255), 1)
            rows.append(np.hstack([a, b, c]))
    cv2.imwrite(os.path.join(out, "oracle.png"), np.vstack(rows))
    res = {k: float(np.mean(v)) for k, v in acc.items()}
    print(f"[oracle] {n} tiles, extraction {t_ext / n * 1000:.0f} ms/tile: "
          + ", ".join(f"{k}={v:.3f}" for k, v in res.items()))
    print(f"[oracle] true vs extracted primitives: {os.path.join(out, 'oracle.png')}")
    return res


def loader_test(out: str) -> None:
    rng = np.random.default_rng(3)
    d = procedural_plan(rng)
    d.hatch_lines = d.hatch_lines[:0]  # the test writer would store hatching as plain lines
    p = os.path.join(out, "roundtrip.dxf")
    write_drawing_dxf(d, p)
    r = load_dxf(p)
    print(f"[dxf] lines {len(d.lines)} -> {len(r.lines)}, arcs {len(d.arcs)} -> {len(r.arcs)}, "
          f"circles {len(d.circles)} -> {len(r.circles)}, texts {len(d.texts)} -> {len(r.texts)}, "
          f"hatch {len(d.hatch_lines)} -> {len(r.hatch_lines)}")
    wd = [np.bincount(d.line_w, minlength=3).tolist(), np.bincount(r.line_w, minlength=3).tolist()]
    print(f"[dxf] line weights (030/009/005) {wd[0]} -> {wd[1]}")

    import fitz

    pdf = os.path.join(out, "roundtrip.pdf")
    x0, y0, x1, y1 = d.bounds()
    k = 0.01 * 72 / 25.4  # 1:100 in points
    doc = fitz.open()
    page = doc.new_page(width=(x1 - x0) * k + 40, height=(y1 - y0) * k + 40)
    H = page.rect.height

    def P(x, y):
        return fitz.Point((x - x0) * k + 20, H - ((y - y0) * k + 20))

    widths = {0: 0.30, 1: 0.09, 2: 0.05}
    for (a, b, c, e), w in zip(d.lines, d.line_w):
        page.draw_line(P(a, b), P(c, e), width=widths[int(w)] * 72 / 25.4)
    for (cx, cy, r_, a0, sw), w in zip(d.arcs, d.arc_w):
        # arcs as cubic Beziers of up to 90 degrees, as CAD programs write them
        n = int(np.ceil(sw / 90.0))
        step = np.radians(sw / n)
        kk = 4.0 / 3.0 * np.tan(step / 4.0)
        sh = page.new_shape()
        for i in range(n):
            t0 = np.radians(a0) + i * step
            t1 = t0 + step
            p0 = (cx + r_ * np.cos(t0), cy + r_ * np.sin(t0))
            p3 = (cx + r_ * np.cos(t1), cy + r_ * np.sin(t1))
            c1 = (p0[0] - kk * r_ * np.sin(t0), p0[1] + kk * r_ * np.cos(t0))
            c2 = (p3[0] + kk * r_ * np.sin(t1), p3[1] - kk * r_ * np.cos(t1))
            sh.draw_bezier(P(*p0), P(*c1), P(*c2), P(*p3))
        sh.finish(width=widths[int(w)] * 72 / 25.4, color=(0, 0, 0), closePath=False)
        sh.commit()
    for (cx, cy, r_), w in zip(d.circles, d.circle_w):
        page.draw_circle(P(cx, cy), r_ * k, width=widths[int(w)] * 72 / 25.4)
    doc.save(pdf)
    rp = load_pdf(pdf)[0]
    print(f"[pdf] lines {len(d.lines)} -> {len(rp.lines)}, arcs {len(d.arcs)} -> {len(rp.arcs)}, "
          f"circles {len(d.circles)} -> {len(rp.circles)}; weights {np.bincount(rp.line_w, minlength=3).tolist()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", type=int, default=30)
    ap.add_argument("--out", default="selftest_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    oracle_test(a.tiles, a.out)
    loader_test(a.out)


if __name__ == "__main__":
    main()
