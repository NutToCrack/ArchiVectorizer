"""Image preparation before the network: enlargement and line enhancement variants.

prepare(small, size, method) turns a small gray image (ink dark on white) into the
size x size network input. Small pixel i ends up centred at (i + 0.5) r - 0.5 in the
output (r = size / n), as cv2.resize puts it, so ground truth transforms stay valid.

Methods:
  cubic    bicubic enlargement (what vectorize does)
  lanczos  Lanczos-4 enlargement
  usm      bicubic, then unsharp masking at the enlarged line width
  gamma    faint grey lines darkened (gamma 2 on the small image), then bicubic
  nlm      non-local means denoising of the small image (JPEG ringing), then bicubic
  sr       learned line-art super-resolution (Real-ESRGAN animevideo-v3, x4) down to size
  srgen    learned general super-resolution (Real-ESRGAN general-x4v3) down to size
"""
from __future__ import annotations

import os
from typing import Dict, Tuple

import cv2
import numpy as np

METHODS = ("cubic", "lanczos", "usm", "gamma", "nlm", "sr", "srgen")

WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "realesrgan")
SR_MODELS = {  # name: (file, num_conv)
    "sr": ("realesr-animevideov3.pth", 16),
    "srgen": ("realesr-general-x4v3.pth", 32),
}
_sr_cache: Dict[tuple, object] = {}


def _resize(img: np.ndarray, size: int, interp: int) -> np.ndarray:
    if img.shape[0] == size and img.shape[1] == size:
        return img
    return cv2.resize(img, (size, size), interpolation=interp)


def _sr_net(name: str, device=None):
    import torch
    from torch import nn
    import torch.nn.functional as F

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if (name, dev.type) in _sr_cache:
        return _sr_cache[(name, dev.type)]

    class SRVGGNetCompact(nn.Module):
        """Real-ESRGAN's compact VGG-style net (BSD-3, xinntao/Real-ESRGAN)."""

        def __init__(self, num_conv: int, num_feat: int = 64, upscale: int = 4) -> None:
            super().__init__()
            self.upscale = upscale
            body = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
            for _ in range(num_conv):
                body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
            body.append(nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1))
            self.body = nn.ModuleList(body)
            self.upsampler = nn.PixelShuffle(upscale)

        def forward(self, x):
            out = x
            for m in self.body:
                out = m(out)
            return self.upsampler(out) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")

    fname, num_conv = SR_MODELS[name]
    path = os.path.join(WEIGHTS_DIR, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: download it from github.com/xinntao/Real-ESRGAN releases v0.2.5.0")
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = sd.get("params", sd.get("params_ema", sd))
    net = SRVGGNetCompact(num_conv)
    net.load_state_dict(sd)
    net = net.to(dev).eval()
    _sr_cache[(name, dev.type)] = (net, dev)
    return net, dev


def super_resolve(small: np.ndarray, name: str = "sr", device=None, tile: int = 384) -> np.ndarray:
    """4x enlargement of a gray image by a Real-ESRGAN compact model.

    Large images go through in tiles with a margin wider than the net's reach
    (num_conv + 2 px), so the result is the same as in one piece."""
    import torch

    net, dev = _sr_net(name, device)
    pad = SR_MODELS[name][1] + 8
    H, W = small.shape
    out = np.empty((4 * H, 4 * W), np.uint8)
    with torch.no_grad():
        for y0 in range(0, H, tile):
            for x0 in range(0, W, tile):
                y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
                ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
                yb, xb = min(y1 + pad, H), min(x1 + pad, W)
                x = torch.from_numpy(np.ascontiguousarray(small[ya:yb, xa:xb])).float().div(255.0)
                x = x[None, None].expand(1, 3, -1, -1).to(dev)
                y = net(x).clamp(0, 1).mean(1)[0]
                y = (y * 255.0 + 0.5).byte().cpu().numpy()
                out[4 * y0:4 * y1, 4 * x0:4 * x1] = y[4 * (y0 - ya):4 * (y1 - ya), 4 * (x0 - xa):4 * (x1 - xa)]
    return out


def prepare(small: np.ndarray, size: int, method: str = "cubic") -> np.ndarray:
    """Network input (size x size) from a small gray image (n x n, n <= size)."""
    n = small.shape[0]
    r = size / n
    if method == "cubic":
        return _resize(small, size, cv2.INTER_CUBIC)
    if method == "lanczos":
        return _resize(small, size, cv2.INTER_LANCZOS4)
    if method == "usm":
        img = _resize(small, size, cv2.INTER_CUBIC).astype(np.float32)
        blur = cv2.GaussianBlur(img, (0, 0), max(0.6, 0.5 * r))
        return np.clip(img + 1.0 * (img - blur), 0, 255).astype(np.uint8)
    if method == "gamma":
        lut = (255.0 * (np.arange(256) / 255.0) ** 2.0 + 0.5).astype(np.uint8)
        return _resize(cv2.LUT(small, lut), size, cv2.INTER_CUBIC)
    if method == "nlm":
        den = cv2.fastNlMeansDenoising(small, None, h=12, templateWindowSize=7, searchWindowSize=21)
        return _resize(den, size, cv2.INTER_CUBIC)
    if method in SR_MODELS:
        if r <= 1.0:
            return small
        # pixel i of the 4x image is centred at (i + 0.5) 4 - 0.5; INTER_AREA down to
        # size keeps the (i + 0.5) r - 0.5 convention
        big = super_resolve(small, method)
        return cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def prepare_image(gray: np.ndarray, f: float, method: str = "auto", device=None) -> Tuple[np.ndarray, str]:
    """A whole drawing (any shape) enlarged by f for the network, and the method used.

    auto (2026-12-16): learned super-resolution (srgen) for enlargements of 2.5x and
    more, plain bicubic below, INTER_AREA for reductions. On the AEC-Bench real-render
    test srgen gained +0.02..0.07 at 3x and nlm +0.005..0.02 at 1-2x, but on real
    drawings nlm (h=12) wipes out light-grey lines (dimensions, insulation: gradinage
    recall 0.99 -> 0.79) and srgen at 2x lost recall too (0.99 -> 0.98, 0.88 -> 0.83),
    so only 3x uses it. The output has exactly the size cv2.resize(gray, None, fx=f,
    fy=f) gives."""
    if method == "auto":
        method = "area" if f < 1.0 - 1e-3 else ("srgen" if f >= 2.5 else "cubic")
    if f < 1.0 - 1e-3 and method != "area":
        method = "area"  # the variants were measured on enlargements only
    if abs(f - 1.0) < 1e-3:
        plain = gray
    else:
        plain = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    if method in ("area", "cubic"):
        return plain, method
    dsize = (plain.shape[1], plain.shape[0])
    if method == "nlm":
        den = cv2.fastNlMeansDenoising(gray, None, h=12, templateWindowSize=7, searchWindowSize=21)
        return (den if plain is gray else cv2.resize(den, dsize, interpolation=cv2.INTER_CUBIC)), method
    if method in SR_MODELS:
        if f <= 1.0 + 1e-3:
            return plain, "cubic"
        big = super_resolve(gray, method, device)
        # 4x pixel i is centred at (i + 0.5) 4 - 0.5: INTER_AREA (down to f < 4) or
        # INTER_CUBIC (up to f > 4) keeps the (i + 0.5) f - 0.5 convention
        return cv2.resize(big, dsize, interpolation=cv2.INTER_AREA if f <= 4 else cv2.INTER_CUBIC), method
    raise ValueError(f"unknown method {method!r}; choose from auto, cubic, nlm, sr, srgen")


def jpeg(small: np.ndarray, quality: int) -> np.ndarray:
    """The image as a JPEG of that quality would hold it (web images)."""
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
