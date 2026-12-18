"""Test tiles cut from real renders of vector PDF pages, for scoring the network on
pages the way a PDF viewer or exporter draws them: the page's own line widths,
colours, fills, fonts and paint order, at a given DPI, optionally without
anti-aliasing (crisp 0/255 pixels, as in many exported catalogue images) and
enlarged k times like vectorize --resize k.

The ground truth is the page's own vectors (vec_sources.load_pdf) mapped into the
same pixel frame, kept only where the render shows them: lines under white masks
or inside dark fills are cut out or dropped. Text and embedded pictures are left
out of the metrics (ignore mask).

    tiles = RealPdfTiles(files, n=300, seed=2024, size=512, dpi=77, k=3, alias_p=1.0)
    t = tiles.tile(0)   # dict(image, prims, ignore, ...)
"""
from __future__ import annotations

import math
from typing import List, Sequence

import cv2
import numpy as np

from archivectorizer.vec_core import Prim, prim_sample
from archivectorizer.vec_render import _random_anchor, random_style, render_scene, transform_drawing
from archivectorizer.vec_sources import load_sources

KPT = 25.4 / 72.0  # mm per PDF point


def _visible_along(img: np.ndarray, P: np.ndarray, side: float, contrast: float) -> np.ndarray:
    """For points P along a stroke: True where the image shows a stroke there, i.e. the
    point is darker than the paper (or fill) on at least one side of it, looking across
    the stroke. A line painted over by a fill, or running inside another stroke, reads
    as hidden; one bounding a dark fill still shows against the paper side."""
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.hypot(T[:, 0], T[:, 1]), 1e-9)[:, None]
    N = np.stack([-T[:, 1], T[:, 0]], axis=1)
    f = img.astype(np.float32)

    def at(Q):
        mx = Q[:, 0].astype(np.float32).reshape(1, -1)
        my = Q[:, 1].astype(np.float32).reshape(1, -1)
        return cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]

    dark = np.minimum(np.minimum(at(P), at(P + N)), at(P - N))
    paper = np.maximum(at(P + side * N), at(P - side * N))
    return (paper - dark) >= contrast


def _filter_visible(prims: Sequence[Prim], img: np.ndarray, r: float, contrast: float, ignore: np.ndarray,
                    size: int) -> List[Prim]:
    """Keeps the parts of the true primitives the image shows. Solid primitives are cut
    into their visible runs (lines stay lines, the rest become polylines); dashed ones
    are kept when mostly visible, dropped when mostly hidden, and left out of the
    metrics (ignore) in between."""
    side = max(3.0, 1.5 * r + 2.0)
    out = []
    for p in prims:
        P = prim_sample(p, 1.0)
        if len(P) < 2:
            continue
        xi = np.clip(np.round(P[:, 0]).astype(int), 0, size - 1)
        yi = np.clip(np.round(P[:, 1]).astype(int), 0, size - 1)
        inside = (P[:, 0] >= -0.5) & (P[:, 0] <= size - 0.5) & (P[:, 1] >= -0.5) & (P[:, 1] <= size - 0.5)
        v = _visible_along(img, P, side, contrast) | ~inside  # outside the tile: not judged here
        frac = float(v.mean())
        if frac >= 0.9:
            out.append(p)
            continue
        if p.dash == 0:
            # visible runs, closing gaps of up to 2 px (anti-aliasing, crossings)
            vv = v.copy()
            gaps = np.flatnonzero(~vv)
            if len(gaps):
                runs = np.split(gaps, np.flatnonzero(np.diff(gaps) > 1) + 1)
                for g in runs:
                    if len(g) <= 2 and g[0] > 0 and g[-1] < len(vv) - 1:
                        vv[g] = True
            idx = np.flatnonzero(vv)
            if not len(idx):
                continue
            for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                if len(run) < 4:
                    continue
                q = p.copy()
                if p.kind == "line":
                    a, b = P[run[0]], P[run[-1]]
                    q.g = np.array([a[0], a[1], b[0], b[1]], dtype=np.float64)
                else:
                    q.kind, q.g = "poly", P[run].astype(np.float64).copy()
                    q.tag = (-1, -1)
                out.append(q)
            continue
        if frac >= 0.6:
            out.append(p)
        elif frac > 0.2:
            for x, y in zip(xi[inside], yi[inside]):
                ignore[max(0, y - 3):y + 4, max(0, x - 3):x + 4] = True
    return out


class RealPdfTiles:
    """Fixed test tiles (tile(i) is the same for the same seed) from vector PDF pages."""

    def __init__(self, files: Sequence[str], n: int, seed: int, size: int = 512, dpi: float = 77.0,
                 k: float = 1.0, alias_p: float = 0.0, contrast: float = 40.0, pre: str = "cubic",
                 jpeg_q: int = 0, hatch_anchor_p: float = 0.0) -> None:
        import fitz

        self.fitz = fitz
        self.n, self.seed, self.size, self.dpi, self.k, self.alias_p = n, seed, size, dpi, max(1.0, k), alias_p
        self.contrast = contrast
        self.pre, self.jpeg_q = pre, jpeg_q  # vec_pre method for the network input; JPEG quality (0 = none)
        self.hatch_anchor_p = hatch_anchor_p  # share of tiles centred on hatch-layer lines (fill test)
        self.items = []  # (page, drawing)
        self._docs = []
        opened = {}
        for f in files:
            if "#" in f:  # one page of a large PDF ("path#page", page from 0), layers kept
                from archivectorizer.vec_sources import load_pdf_pages

                for d in load_pdf_pages([f], verbose=False):
                    if d.pdf_path not in opened:
                        opened[d.pdf_path] = fitz.open(d.pdf_path)
                        self._docs.append(opened[d.pdf_path])
                    self.items.append((opened[d.pdf_path][d.pdf_page], d))
                continue
            if not f.lower().endswith(".pdf"):
                continue
            ds = load_sources([f], verbose=False)
            if not ds:
                continue
            doc = fitz.open(f)
            self._docs.append(doc)
            for d in ds:
                pno = int(str(d.name).rsplit("#p", 1)[1]) - 1
                self.items.append((doc[pno], d))
        if not self.items:
            raise ValueError("no vector PDF pages")

    def __len__(self) -> int:
        return self.n

    def _render(self, page, z: float, X0: int, Y0: int, n: int, aa: bool) -> np.ndarray:
        fitz = self.fitz
        clip = fitz.Rect((X0 - 2) / z, (Y0 - 2) / z, (X0 + n + 2) / z, (Y0 + n + 2) / z)
        fitz.TOOLS.set_aa_level(8 if aa else 0)
        try:
            pix = page.get_pixmap(matrix=fitz.Matrix(z, z), clip=clip, alpha=False, colorspace=fitz.csGRAY)
        finally:
            fitz.TOOLS.set_aa_level(8)
        arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.stride)[:, :pix.w]
        small = np.full((n, n), 255, np.uint8)
        ox, oy = X0 - pix.x, Y0 - pix.y  # tile origin inside the pixmap
        x0, y0 = max(0, -ox), max(0, -oy)
        x1, y1 = min(n, pix.w - ox), min(n, pix.h - oy)
        if x1 > x0 and y1 > y0:
            small[y0:y1, x0:x1] = arr[oy + y0:oy + y1, ox + x0:ox + x1]
        return small

    def tile(self, i: int) -> dict:
        rng = np.random.default_rng([self.seed, i])
        size, k = self.size, self.k
        n = size if k <= 1.0 else max(16, int(round(size / k)))
        r = size / n  # enlargement actually applied
        z = self.dpi / 72.0  # pixels per point in the small image
        aa = not (rng.random() < self.alias_p)
        out = None
        for _ in range(8):
            page, d = self.items[int(rng.integers(len(self.items)))]
            Hpt = page.rect.height
            if len(d.hatch_lines) and rng.random() < self.hatch_anchor_p:
                hl = d.hatch_lines[int(rng.integers(len(d.hatch_lines)))]
                ax, ay = 0.5 * (hl[0] + hl[2]), 0.5 * (hl[1] + hl[3])
            else:
                ax, ay = _random_anchor(d, rng)
            cx, cy = ax / KPT * z, (Hpt - ay / KPT) * z
            X0 = int(math.floor(cx - n / 2 + rng.uniform(-0.25, 0.25) * n))
            Y0 = int(math.floor(cy - n / 2 + rng.uniform(-0.25, 0.25) * n))
            small = self._render(page, z, X0, Y0, n, aa)
            img = small if n == size else cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
            # small pixel i covers device [X0 + i, X0 + i + 1); cv2.resize puts its centre
            # at (i + 0.5) r - 0.5, so a device x lands at (x - X0) r - 0.5 in the tile.
            # Without anti-aliasing MuPDF draws strokes half a pixel up and left
            # (measured: -0.50 +- 0.29 px in x and y at 77-150 DPI; -0.03 with it).
            off = 0.0 if aa else -0.5
            a = z * r / KPT
            M = np.array([[a, 0.0, (off - X0) * r - 0.5], [0.0, -a, (Hpt * z + off - Y0) * r - 0.5]])
            sc = transform_drawing(d, M, size, size)
            st = random_style(rng)
            st.width_px = (r, r, r)  # dense-group test at about one small pixel
            hatch_px = sc.hatch_lines.copy()  # hatch-layer lines in tile pixels: the true fill
            _, _, _, _, prims, ignore = render_scene(sc, size, size, st, rng, merge_gt=True)
            ignore = ignore.copy()
            # real text and pictures of the page: no vector ground truth there
            clip = self.fitz.Rect(X0 / z, Y0 / z, (X0 + n) / z, (Y0 + n) / z)

            # text and picture boxes come in the unrotated page's frame (see load_pdf)
            rot = page.rotation % 360 != 0

            def box(b, pad=2):
                if rot:
                    b = tuple(self.fitz.Rect(b) * page.rotation_matrix)
                u0, v0 = (b[0] * z - X0) * r - 0.5, (b[1] * z - Y0) * r - 0.5
                u1, v1 = (b[2] * z - X0) * r - 0.5, (b[3] * z - Y0) * r - 0.5
                c0, c1 = int(max(0, math.floor(min(u0, u1)) - pad)), int(min(size, math.ceil(max(u0, u1)) + pad + 1))
                r0, r1 = int(max(0, math.floor(min(v0, v1)) - pad)), int(min(size, math.ceil(max(v0, v1)) + pad + 1))
                if c1 > c0 and r1 > r0:
                    ignore[r0:r1, c0:c1] = True

            for blk in page.get_text("dict", clip=clip * page.derotation_matrix if rot else clip).get("blocks", []):
                if blk.get("type") == 1:
                    box(blk["bbox"])
                for line in blk.get("lines", []):
                    for span in line.get("spans", []):
                        if span.get("text", "").strip():
                            box(span["bbox"])
            for info in page.get_image_info():
                if (self.fitz.Rect(info["bbox"]) * (page.rotation_matrix if rot else self.fitz.Identity)).intersects(clip):
                    box(info["bbox"], 0)
            # ink drawn as thin filled outlines (outlined strokes, glyphs): no centrelines
            polys = []
            for S in getattr(d, "ink_polys", []):
                Q = S @ M[:, :2].T + M[:, 2]
                if Q[:, 0].max() < -4 or Q[:, 0].min() > size + 4 or Q[:, 1].max() < -4 or Q[:, 1].min() > size + 4:
                    continue
                polys.append(np.round(Q * 16).astype(np.int32))
            if polys:
                pm = np.zeros((size, size), np.uint8)
                cv2.fillPoly(pm, polys, 1, cv2.LINE_8, 4)
                ignore |= cv2.dilate(pm, np.ones((5, 5), np.uint8)) > 0
            prims = _filter_visible(prims, img, r, self.contrast, ignore, size)
            # what is visible is judged on the clean bicubic image above, the same for every
            # preparation method; the network gets the JPEG'd and prepared one
            net_img = img
            if self.jpeg_q or self.pre != "cubic":
                from archivectorizer.vec_pre import jpeg, prepare

                net_img = prepare(jpeg(small, self.jpeg_q) if self.jpeg_q else small, size, self.pre)
            out = dict(image=net_img, prims=prims, ignore=ignore, lowres_k=r, aa=aa, name=d.name,
                       hatch=hatch_px, plain=img)
            ink_share = float(((img < 200) & ~ignore).mean())
            if ink_share > 0.004 and (len(prims) >= 3 or len(hatch_px) >= 10):
                break
        return out
