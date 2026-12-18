"""Finds text in a drawing so its traced strokes can be removed from the vectors.

The vectorizing network traces every stroke, letters included; it is not asked
what text is. This module answers that with a pretrained scene-text detector
(EasyOCR: CRAFT finds characters per pixel and links them into words) run in
overlapping windows over the image, plus EasyOCR's recognizer for the strings,
which go to the DXF as TEXT entities. CRAFT is language-independent; the
recognizer languages only matter for the strings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from archivectorizer.vec_core import Prim, prim_sample


@dataclass
class TextBox:
    poly: np.ndarray  # (4, 2) px corners: start-top, end-top, end-bottom, start-bottom of the reading direction
    text: str
    conf: float

    @property
    def angle(self) -> float:
        """Reading direction in pixel degrees (y down)."""
        d = self.poly[1] - self.poly[0]
        return math.degrees(math.atan2(d[1], d[0]))

    @property
    def height(self) -> float:
        return float(np.linalg.norm(self.poly[3] - self.poly[0]))


_READERS: dict = {}


def get_reader(langs: Sequence[str] = ("en", "pl"), gpu: bool = True):
    import easyocr

    key = (tuple(langs), gpu)
    if key not in _READERS:
        _READERS[key] = easyocr.Reader(list(langs), gpu=gpu, verbose=False)
    return _READERS[key]


def _windows(n: int, size: int, overlap: int) -> List[int]:
    if n <= size:
        return [0]
    step = size - overlap
    starts = list(range(0, n - size, step)) + [n - size]
    return sorted(set(starts))


def _orient(poly: np.ndarray) -> np.ndarray:
    """Orders a word box so poly[0]->poly[1] runs along the text. Tall boxes are
    vertical text, read bottom to top as on drawings."""
    P = np.asarray(poly, np.float64).reshape(4, 2)
    e01 = np.linalg.norm(P[1] - P[0])
    e12 = np.linalg.norm(P[2] - P[1])
    if e12 > 1.6 * e01:  # tall: rotate the corner order so the long side comes first
        P = P[[3, 0, 1, 2]]
    return P


def _upscale_for(tb: TextBox) -> float:
    """How much to enlarge a word's crop before re-reading it: the recognizer wants
    glyphs ~30 px tall, while small drawing labels run 6-12 px."""
    return float(np.clip(30.0 / max(tb.height, 1.0), 1.0, 4.0))


def _read_vertical(reader, gray: np.ndarray, tb: TextBox, up: float = 1.0) -> TextBox:
    """Re-reads a vertical word turned upright (enlarged `up` times, so small labels
    keep their glyphs). Drawings run vertical text bottom to top; top to bottom wins
    only when it reads clearly better."""
    H, W = gray.shape
    x0, y0 = np.floor(tb.poly.min(0)).astype(int) - 2
    x1, y1 = np.ceil(tb.poly.max(0)).astype(int) + 3
    crop = gray[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)]
    if crop.size == 0:
        return tb
    if up > 1.0:
        crop = cv2.resize(crop, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    best = []
    for rot, order in ((cv2.ROTATE_90_CLOCKWISE, [0, 1, 2, 3]), (cv2.ROTATE_90_COUNTERCLOCKWISE, [2, 3, 0, 1])):
        r = cv2.rotate(crop, rot)
        res = reader.recognize(r, horizontal_list=[[0, r.shape[1], 0, r.shape[0]]], free_list=[], detail=1,
                               paragraph=False)
        text, conf = (str(res[0][1]).strip(), float(res[0][2])) if res else ("", 0.0)
        best.append((conf, text, order))
    (c_up, t_up, o_up), (c_dn, t_dn, o_dn) = best
    if c_up < 0.4 and c_dn > c_up + 0.3:
        return TextBox(tb.poly[o_dn], t_dn, c_dn)
    return TextBox(tb.poly[o_up], t_up, c_up)


def _read_flat(reader, gray: np.ndarray, tb: TextBox, up: float) -> TextBox:
    """Re-reads a horizontal word from its own crop enlarged `up` times: 8 px labels
    and their decimal points survive the recognizer at 30 px. The more confident
    reading wins."""
    H, W = gray.shape
    pad = max(2.0, 0.15 * tb.height)
    x0 = int(math.floor(tb.poly[:, 0].min() - pad))
    x1 = int(math.ceil(tb.poly[:, 0].max() + pad))
    y0 = int(math.floor(tb.poly[:, 1].min() - pad))
    y1 = int(math.ceil(tb.poly[:, 1].max() + pad))
    crop = gray[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)]
    if crop.size == 0:
        return tb
    big = cv2.resize(crop, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    res = reader.recognize(big, horizontal_list=[[0, big.shape[1], 0, big.shape[0]]], free_list=[], detail=1,
                           paragraph=False)
    if res:
        text, conf = str(res[0][1]).strip(), float(res[0][2])
        if text and conf > tb.conf:
            return TextBox(tb.poly, text, conf)
    return tb


def _iou_or_cover(a: np.ndarray, b: np.ndarray) -> float:
    from shapely.geometry import Polygon

    pa, pb = Polygon(a).buffer(0), Polygon(b).buffer(0)
    if pa.is_empty or pb.is_empty:
        return 0.0
    inter = pa.intersection(pb).area
    return max(inter / max(min(pa.area, pb.area), 1e-9), inter / max(pa.union(pb).area, 1e-9))


def detect_text(gray: np.ndarray, langs: Sequence[str] = ("en", "pl"), gpu: bool = True, window: int = 1600,
                overlap: int = 240, mag_ratio: float = 1.0, min_conf: float = 0.4, min_height: float = 5.0,
                recognize: bool = True) -> List[TextBox]:
    """Text boxes in a dark-on-white gray image, in its pixel coordinates.

    Boxes whose recognized string has confidence below min_conf are dropped: the
    detector also fires on texture and small symbols, and real words read well.
    With recognize=False every detected box is kept, without strings.
    """
    reader = get_reader(langs, gpu)
    H, W = gray.shape
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    found: List[TextBox] = []
    for y0 in _windows(H, window, overlap):
        for x0 in _windows(W, window, overlap):
            win = rgb[y0:y0 + window, x0:x0 + window]
            if int(np.count_nonzero(win[:, :, 0] < 200)) < 30:  # blank paper: nothing to read
                continue
            canvas = int(max(win.shape[:2]) * mag_ratio) + 32
            if recognize:
                res = reader.readtext(win, detail=1, paragraph=False, mag_ratio=mag_ratio, canvas_size=canvas,
                                      text_threshold=0.6, low_text=0.35, link_threshold=0.4, width_ths=0.6)
            else:
                hor, free = reader.detect(win, mag_ratio=mag_ratio, canvas_size=canvas, text_threshold=0.6,
                                          low_text=0.35, link_threshold=0.4, width_ths=0.6)
                res = [([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], "", 1.0) for x1, x2, y1, y2 in hor[0]]
                res += [(q, "", 1.0) for q in free[0]]
            for box, text, conf in res:
                P = _orient(np.asarray(box, np.float64)) + [x0, y0]
                tb = TextBox(P, str(text).strip(), float(conf))
                if tb.height < min_height:
                    # too small to be a label: texture (seat rows, hatching) fires
                    # the detector by the hundred, and re-reading each costs a
                    # recognizer pass or two
                    continue
                if recognize:
                    up = _upscale_for(tb)
                    ang = abs(tb.angle)
                    if abs(ang - 90.0) < 20.0:
                        tb = _read_vertical(reader, gray, tb, up=up)
                    elif (up > 1.2 or tb.conf < 0.85) and (ang < 20.0 or ang > 160.0):
                        tb = _read_flat(reader, gray, tb, up=max(up, 1.5))
                if recognize and (tb.conf < min_conf or not any(ch.isalnum() for ch in tb.text)):
                    continue
                found.append(tb)
    # overlapping windows see a word twice: keep the more confident box
    found.sort(key=lambda b: -b.conf)
    keep: List[TextBox] = []
    for b in found:
        if all(_iou_or_cover(b.poly, k.poly) < 0.6 for k in keep):
            keep.append(b)
    return keep


def text_mask(boxes: Sequence[TextBox], H: int, W: int, pad: float = 2.0) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    for b in boxes:
        c = b.poly.mean(0)
        P = b.poly + pad * (b.poly - c) / np.maximum(np.linalg.norm(b.poly - c, axis=1, keepdims=True), 1e-9)
        cv2.fillPoly(m, [np.round(P).astype(np.int32)], 1)
    return m > 0


def split_text_prims(prims: Sequence[Prim], boxes: Sequence[TextBox], H: int, W: int,
                     inside: float = 0.7) -> Tuple[List[Prim], List[Prim]]:
    """(drawing primitives, text strokes): a primitive is a text stroke when at least
    `inside` of its length lies in a text box. Lines that only pass through a box
    (a dimension line under its number) stay."""
    if not boxes:
        return list(prims), []
    m = text_mask(boxes, H, W)
    keep, text = [], []
    for p in prims:
        s = prim_sample(p, 1.0)
        xi = np.clip(np.round(s[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(s[:, 1]).astype(int), 0, H - 1)
        (text if m[yi, xi].mean() >= inside else keep).append(p)
    return keep, text


def dxf_texts(boxes: Sequence[TextBox], cap: float = 0.62) -> List[Tuple[float, float, float, float, str]]:
    """(u, v, height_px, angle_px_deg, text) for vec_core.export_dxf: baseline start
    just above the box's bottom-left corner, cap height from the box height."""
    out = []
    for b in boxes:
        if not b.text:
            continue
        h = b.height
        up = (b.poly[0] - b.poly[3]) / max(h, 1e-9)
        base = b.poly[3] + up * h * 0.18
        out.append((float(base[0]), float(base[1]), h * cap, b.angle, b.text))
    return out
