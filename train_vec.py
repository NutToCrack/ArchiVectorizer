#!/usr/bin/env python3
"""Trains the dense vectorization network on rendered drawings.

Tiles are rendered on the fly from procedural floor and site plans and, with --sources,
from your own vector drawings (DXF, vector PDF, SVG), so every pixel's target is
exact. Validation runs the whole pipeline (network + extraction) on fixed tiles
and keeps the checkpoint with the best vector score.

    python train_vec.py --epochs 40
    python train_vec.py --sources data/vector_sources --procedural-p 0.5 --epochs 60
    python train_vec.py --resume checkpoints_fill/latest.pth
    python train_vec.py --init checkpoints_fill/best.pth --sources data/vector_sources --out checkpoints_own
    python train_vec.py --init checkpoints_fill/best.pth --archcad ArchCAD/data/json.zip --lowres-p 0.45 \
        --val-sources data/raw_cad_dataset/fpcad_svg/test_eval --out checkpoints_lowres

--lowres-p trains on small images enlarged for tracing (vectorize --resize 2-3.5):
tiles drawn with 1 px pens at the small size, shrunk, degraded and enlarged back,
with sharp targets at the enlarged size. Validation then also scores real and
procedural tiles made that way at k = 3, and the pick score averages both sizes.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from archivectorizer.vec_core import NUM_INK, draw_prims, vector_metrics
from archivectorizer.vec_extract import ExtractConfig, extract_primitives
from archivectorizer.vec_model import DenseVectorLoss, DenseVectorNet, normalize_gray
from archivectorizer.vec_render import sample_tile
from archivectorizer.vec_sources import load_sources, procedural_drawing

INK_PALETTE = np.array([[255, 255, 255], [200, 110, 0], [0, 140, 0], [20, 20, 20], [170, 170, 255]], np.uint8)


class TileDataset(Dataset):
    def __init__(self, n: int, seed: int, sources=None, procedural_p: float = 1.0, size: int = 512,
                 fixed: bool = False, screen_p: float = 0.0, site_p: float = 0.35, lowres_p: float = 0.0,
                 lowres_k=(2.0, 3.5), alias_p: float = 0.0, scale=None) -> None:
        self.n, self.seed, self.sources, self.p, self.size, self.fixed = n, seed, sources or [], procedural_p, size, fixed
        self.screen_p, self.site_p, self.lowres_p, self.lowres_k = screen_p, site_p, lowres_p, tuple(lowres_k)
        self.alias_p = alias_p
        self.scale = scale  # fixed pixels per drawing unit in the tile (None = the usual zoom range)

    def __len__(self) -> int:
        return self.n

    def tile(self, i: int) -> dict:
        if self.fixed:
            rng = np.random.default_rng([self.seed, i])
        else:
            rng = np.random.default_rng([self.seed, i, int.from_bytes(os.urandom(4), "little")])
        if not self.sources or rng.random() < self.p:
            d = procedural_drawing(rng, self.site_p)
        else:
            d = self.sources[int(rng.integers(len(self.sources)))]
        return sample_tile(d, rng, self.size, screen_p=self.screen_p, lowres_p=self.lowres_p,
                           lowres_k=self.lowres_k, alias_p=self.alias_p, scale=self.scale)

    def __getitem__(self, i: int):
        t = self.tile(i)
        return (torch.from_numpy(t["image"]), torch.from_numpy(t["center"]), torch.from_numpy(t["ends"]),
                torch.from_numpy(t["ink"].astype(np.int64)), torch.from_numpy(t["junc"].astype(np.float16)))


@torch.no_grad()
def predict_batch(model, imgs_u8: torch.Tensor, device) -> dict:
    x = normalize_gray(imgs_u8.to(device)).contiguous(memory_format=torch.channels_last)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model(x)
    return {
        "center": torch.sigmoid(out["center"].float())[:, 0].cpu().numpy(),
        "ends": torch.sigmoid(out["ends"].float())[:, 0].cpu().numpy(),
        "ink": torch.softmax(out["ink"].float(), dim=1).cpu().numpy(),
        "junc": torch.sigmoid(out["junc"].float()).cpu().numpy() if "junc" in out else None,
    }


def validate(model, crit, val_tiles, device, out_dir: str, epoch: int) -> dict:
    model.eval()
    losses, mets, rows = [], [], []
    keys = ("geom_f1", "cls_f1", "end_f1", "vend_f1", "frag")
    for s in range(0, len(val_tiles), 8):
        chunk = val_tiles[s:s + 8]
        imgs = torch.from_numpy(np.stack([t["image"] for t in chunk]))
        x = normalize_gray(imgs.to(device)).contiguous(memory_format=torch.channels_last)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x)
            if all("center" in t for t in chunk):  # real-render tiles (vec_pdfreal) have no target maps
                l = crit(out, torch.from_numpy(np.stack([t["center"] for t in chunk])).to(device),
                         torch.from_numpy(np.stack([t["ends"] for t in chunk])).to(device),
                         torch.from_numpy(np.stack([t["ink"] for t in chunk]).astype(np.int64)).to(device),
                         torch.from_numpy(np.stack([t["junc"] for t in chunk])).to(device))
                losses.append(float(l["loss"]))
        center = torch.sigmoid(out["center"].float())[:, 0].cpu().numpy()
        ends = torch.sigmoid(out["ends"].float())[:, 0].cpu().numpy()
        ink = torch.softmax(out["ink"].float(), dim=1).cpu().numpy()
        junc = torch.sigmoid(out["junc"].float()).cpu().numpy() if "junc" in out else None
        for j, t in enumerate(chunk):
            prims = extract_primitives(center[j], ends[j], ink[j], ExtractConfig().chain_for(t.get("lowres_k") or 1.0),
                                       image=t["image"], junc=None if junc is None else junc[j])
            mets.append(vector_metrics(prims, t["prims"], t["image"].shape[1], t["image"].shape[0],
                                       ignore=t.get("ignore")))
            if s + j < 4 and out_dir:
                a = cv2.cvtColor(t["image"], cv2.COLOR_GRAY2BGR)
                c = cv2.applyColorMap((center[j] * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                e = (ends[j] > 0.3)
                c[e] = (255, 255, 0)
                k = INK_PALETTE[ink[j].argmax(0)].copy()
                v = draw_prims(np.full_like(a, 255), prims)
                rows.append(np.hstack([a, c, k, v]))
    if rows:
        cv2.imwrite(os.path.join(out_dir, f"val_ep{epoch:03d}.png"),
                    cv2.resize(np.vstack(rows), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    res = {k: float(np.mean([m[k] for m in mets])) for k in keys}
    res["val_loss"] = float(np.mean(losses)) if losses else float("nan")
    res["score"] = (res["geom_f1"] + res["cls_f1"] + res["end_f1"]) / 3.0
    model.train()
    return res


def load_init(model, path: str) -> None:
    """Loads weights to fine-tune from. Older heads are mapped onto the current one
    (2 maps + bg, 3 weights, fill): the 6-class head (bg, hatch, text, 3 weights)
    drops hatch and text; the line-only head gets a fill class started from the
    background row, biased low."""
    sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
    own = model.state_dict()
    n_ink_junc = own["head.1.bias"].shape[0]
    for k in ("head.1.weight", "head.1.bias"):
        if k not in sd:
            continue
        if sd[k].shape[0] == 8:
            sd[k] = sd[k][[0, 1, 2, 5, 6, 7]]
        if sd[k].shape[0] == 6 and own[k].shape[0] == 7:
            extra = sd[k][2:3].clone()
            if k.endswith("bias"):
                extra -= 2.0
            sd[k] = torch.cat([sd[k], extra], 0)
        if sd[k].shape[0] < n_ink_junc:
            # heads from before the junction maps: new rows start at zero weights, low bias
            pad = torch.zeros((n_ink_junc - sd[k].shape[0],) + tuple(sd[k].shape[1:]), dtype=sd[k].dtype)
            if k.endswith("bias"):
                pad -= 4.0
            sd[k] = torch.cat([sd[k], pad], 0)
    model.load_state_dict(sd)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=500, help="steps per epoch")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--sources", nargs="*", default=[], help="folders/files with DXF, PDF or SVG drawings")
    ap.add_argument("--procedural-p", type=float, default=0.5,
                    help="share of procedural plans when --sources are given")
    ap.add_argument("--screen-p", type=float, default=0.25,
                    help="share of tiles drawn like CAD screenshots (1 px lines, weights not visible)")
    ap.add_argument("--site-p", type=float, default=0.35,
                    help="share of procedural site plans (freehand symbols) among procedural drawings")
    ap.add_argument("--archcad", default=None, help="ArchCAD json.zip: its floor plan slices join the sources")
    ap.add_argument("--archcad-n", type=int, default=6000, help="ArchCAD slices to load (random, fixed subset)")
    ap.add_argument("--lowres-p", type=float, default=0.0,
                    help="share of tiles made like small images enlarged for tracing (see above)")
    ap.add_argument("--lowres-k", type=float, nargs=2, default=(2.0, 3.5), help="enlargement range of those tiles")
    ap.add_argument("--alias-p", type=float, default=0.0,
                    help="share of those small images drawn without anti-aliasing (crisp 1 px strokes)")
    ap.add_argument("--init", default=None, help="start from these weights (fine-tuning), fresh optimizer")
    ap.add_argument("--val-tiles", type=int, default=48, help="procedural validation tiles (fixed)")
    ap.add_argument("--val-sources", nargs="*", default=[],
                    help="held-out real drawings: validated too, and the best checkpoint is picked "
                         "on both (synthetic score + real (geom + visible ends) / 2) / 2")
    ap.add_argument("--val-real-tiles", type=int, default=96)
    ap.add_argument("--val-real-pdf", nargs="*", default=[],
                    help="vector PDF pages (files, folders or a .txt list) scored as real renders (vec_pdfreal): "
                         "half the tiles at 150 DPI, half at 77 DPI without anti-aliasing enlarged 3x; their "
                         "score joins the pick score with equal weight")
    ap.add_argument("--val-real-pdf-tiles", type=int, default=96)
    ap.add_argument("--layered-pages", nargs="*", default=[],
                    help="list files of path#page lines: PDF pages that keep CAD layers (hatch layers = fill targets)")
    ap.add_argument("--layered-repeat", type=int, default=1, help="list the layered pages this many times")
    ap.add_argument("--no-dense-fill", action="store_true",
                    help="dense groups of plain lines (no layers) are left out of the targets, not made fill")
    ap.add_argument("--sources-repeat", type=int, default=1,
                    help="draw tiles from --sources this many times as often as from one ArchCAD slice")
    ap.add_argument("--out", default="checkpoints_fill")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    sources = load_sources(a.sources) if a.sources else []
    sources = sources * max(1, a.sources_repeat)  # the same objects, listed again: sampled more often
    if a.no_dense_fill:
        from archivectorizer import vec_render

        os.environ["VEC_DENSE_FILL"] = "0"  # loader workers import vec_render afresh
        vec_render.DENSE_GROUPS_FILL = False
    if a.layered_pages:
        from archivectorizer.vec_sources import load_pdf_pages

        sources += load_pdf_pages(a.layered_pages) * max(1, a.layered_repeat)
    if a.archcad:
        from archivectorizer.vec_sources import load_archcad

        sources += load_archcad(a.archcad, n=a.archcad_n, split="train")
    p_proc = a.procedural_p if sources else 1.0
    print(f"[data] {len(sources)} vector drawings from sources, procedural share {p_proc:.2f}")

    train_ds = TileDataset(a.steps * a.batch_size, a.seed, sources, p_proc, a.tile, screen_p=a.screen_p,
                           site_p=a.site_p, lowres_p=a.lowres_p, lowres_k=a.lowres_k, alias_p=a.alias_p)
    loader = DataLoader(train_ds, batch_size=a.batch_size, num_workers=a.workers, pin_memory=True,
                        persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers > 0 else None,
                        drop_last=True)
    # procedural validation tiles are the same in every run, so scores compare across runs
    val_ds = TileDataset(a.val_tiles, 12345, [], 1.0, a.tile, fixed=True, site_p=a.site_p)
    val_tiles = [val_ds.tile(i) for i in range(a.val_tiles)]
    real_tiles, low_tiles, low_real_tiles = [], [], []
    if a.lowres_p > 0:
        # the same tiles in every run with --lowres-p: small images enlarged 3x
        low_tiles = [TileDataset(a.val_tiles, 23456, [], 1.0, a.tile, fixed=True, site_p=a.site_p,
                                 lowres_p=1.0, lowres_k=(3.0, 3.0), alias_p=a.alias_p).tile(i)
                     for i in range(a.val_tiles)]
    if a.val_sources:
        real = load_sources(a.val_sources, verbose=False)
        real_tiles = [TileDataset(a.val_real_tiles, 777, real, 0.0, a.tile, fixed=True).tile(i)
                      for i in range(a.val_real_tiles)]
        if a.lowres_p > 0:
            low_real_tiles = [TileDataset(a.val_real_tiles, 778, real, 0.0, a.tile, fixed=True, lowres_p=1.0,
                                          lowres_k=(3.0, 3.0), alias_p=a.alias_p).tile(i)
                              for i in range(a.val_real_tiles)]
        print(f"[val] {len(real)} held-out real drawings, {len(real_tiles)} tiles"
              + (f" (+ {len(low_real_tiles)} enlarged 3x)" if low_real_tiles else ""))

    pdf_tiles = []
    if a.val_real_pdf:
        from archivectorizer.vec_pdfreal import RealPdfTiles

        files = []
        for src in a.val_real_pdf:
            if src.lower().endswith(".txt"):
                base = os.path.dirname(src)
                files += [os.path.join(base, l.strip()) for l in open(src) if l.strip()]
            elif os.path.isdir(src):
                files += sorted(glob.glob(os.path.join(src, "**", "*.pdf"), recursive=True))
            else:
                files.append(src)
        half = a.val_real_pdf_tiles // 2
        hi = RealPdfTiles(files, half, 4242, size=a.tile, dpi=150.0, k=1.0)
        lo = RealPdfTiles(files, half, 4343, size=a.tile, dpi=77.0, k=3.0, alias_p=1.0)
        pdf_tiles = ([hi.tile(i) for i in range(half)], [lo.tile(i) for i in range(half)])
        print(f"[val] {len(hi.items)} real PDF pages, {half} tiles at 150 DPI + {half} at 77 DPI crisp x3")

    model = DenseVectorNet(a.backbone, pretrained=not (a.resume or a.init)).to(device).to(memory_format=torch.channels_last)
    if a.init:
        load_init(model, a.init)
        print(f"[init] weights from {a.init}")
    crit = DenseVectorLoss().to(device)
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr * 0.5}, {"params": rest, "lr": a.lr}], weight_decay=1e-4)
    total = a.epochs * a.steps

    def lr_factor(step: int) -> float:
        if step < a.warmup:
            return (step + 1) / a.warmup
        t = (step - a.warmup) / max(1, total - a.warmup)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    start_epoch, best = 1, -1.0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
        start_epoch, best = ck.get("epoch", 0) + 1, ck.get("best", -1.0)
        print(f"[resume] {a.resume} at epoch {start_epoch - 1}, best score {best:.4f}")

    log_path = os.path.join(a.out, "log.csv")
    new_log = not os.path.exists(log_path)
    logf = open(log_path, "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["epoch", "train_loss", "val_loss", "geom_f1", "cls_f1", "end_f1", "frag", "score",
                      "real_geom_f1", "real_vend_f1", "real_score", "pick_score", "minutes",
                      "low_geom_f1", "low_end_f1", "low_score", "low_real_geom_f1", "low_real_vend_f1",
                      "low_real_score", "pdf150_score", "pdf77x3c_score"])

    t_start = time.time()
    model.train()
    for epoch in range(start_epoch, a.epochs + 1):
        run = {"loss": 0.0, "center": 0.0, "ends": 0.0, "ink": 0.0, "junc": 0.0, "cldice": 0.0}
        n = 0
        t0 = time.time()
        for step, (img, center, ends, ink, junc) in enumerate(loader):
            x = normalize_gray(img.to(device, non_blocking=True)).contiguous(memory_format=torch.channels_last)
            center, ends, ink, junc = (t.to(device, non_blocking=True) for t in (center, ends, ink, junc))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(x)
            l = crit(out, center, ends, ink, junc.float())
            opt.zero_grad(set_to_none=True)
            l["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k in run:
                run[k] += float(l.get(k, 0.0))
            n += 1
            if (step + 1) % 50 == 0:
                dt = time.time() - t0
                print(f"ep {epoch:03d} step {step + 1:4d}/{a.steps} loss {run['loss'] / n:.4f} "
                      f"(center {run['center'] / n:.3f} ends {run['ends'] / n:.3f} ink {run['ink'] / n:.3f} "
                      f"junc {run['junc'] / n:.3f} cldice {run['cldice'] / n:.3f}) "
                      f"{n * a.batch_size / dt:.1f} tiles/s lr {sched.get_last_lr()[1]:.2e}", flush=True)
        v = validate(model, crit, val_tiles, device, a.out, epoch)
        rv = validate(model, crit, real_tiles, device, "", epoch) if real_tiles else None
        real_score = (rv["geom_f1"] + rv["vend_f1"]) / 2 if rv else float("nan")
        pick = (v["score"] + real_score) / 2 if rv else v["score"]
        lv = validate(model, crit, low_tiles, device, "", epoch) if low_tiles else None
        lrv = validate(model, crit, low_real_tiles, device, "", epoch) if low_real_tiles else None
        low_real_score = (lrv["geom_f1"] + lrv["vend_f1"]) / 2 if lrv else float("nan")
        if lv:
            low_pick = (lv["score"] + low_real_score) / 2 if lrv else lv["score"]
            pick = (pick + low_pick) / 2
        pdf_hi = pdf_lo = pdf_score = float("nan")
        if pdf_tiles:
            ph = validate(model, crit, pdf_tiles[0], device, "", epoch)
            pl = validate(model, crit, pdf_tiles[1], device, "", epoch)
            pdf_hi, pdf_lo = (ph["geom_f1"] + ph["vend_f1"]) / 2, (pl["geom_f1"] + pl["vend_f1"]) / 2
            pdf_score = (pdf_hi + pdf_lo) / 2
            pick = (pick + pdf_score) / 2
        mins = (time.time() - t_start) / 60
        print(f"== epoch {epoch:03d} val loss {v['val_loss']:.4f} geom_f1 {v['geom_f1']:.3f} cls_f1 {v['cls_f1']:.3f} "
              f"end_f1 {v['end_f1']:.3f} frag {v['frag']:.2f} score {v['score']:.4f}"
              + (f" | real geom_f1 {rv['geom_f1']:.3f} vend_f1 {rv['vend_f1']:.3f} score {real_score:.4f}" if rv else "")
              + (f" | 3x small: geom_f1 {lv['geom_f1']:.3f} end_f1 {lv['end_f1']:.3f} score {lv['score']:.4f}" if lv else "")
              + (f" real geom_f1 {lrv['geom_f1']:.3f} vend_f1 {lrv['vend_f1']:.3f}" if lrv else "")
              + (f" | pdf 150dpi {pdf_hi:.4f} 77dpi-3x {pdf_lo:.4f}" if pdf_tiles else "")
              + f" | pick {pick:.4f} ({mins:.1f} min)", flush=True)
        log.writerow([epoch, run["loss"] / max(n, 1), v["val_loss"], v["geom_f1"], v["cls_f1"], v["end_f1"],
                      v["frag"], v["score"], rv["geom_f1"] if rv else "", rv["vend_f1"] if rv else "",
                      real_score if rv else "", pick, round(mins, 2),
                      lv["geom_f1"] if lv else "", lv["end_f1"] if lv else "", lv["score"] if lv else "",
                      lrv["geom_f1"] if lrv else "", lrv["vend_f1"] if lrv else "", low_real_score if lrv else "",
                      pdf_hi if pdf_tiles else "", pdf_lo if pdf_tiles else ""])
        logf.flush()
        state = {"model": model.state_dict(), "backbone": a.backbone, "epoch": epoch, "metrics": v,
                 "real_metrics": rv, "lowres_metrics": lv, "lowres_real_metrics": lrv,
                 "pdf_scores": (pdf_hi, pdf_lo) if pdf_tiles else None}
        if pick > best:
            best = pick
            torch.save({**state, "best": best}, os.path.join(a.out, "best.pth"))
            print(f"   saved best.pth (pick score {best:.4f})", flush=True)
        torch.save({**state, "best": best, "opt": opt.state_dict(), "sched": sched.state_dict()},
                   os.path.join(a.out, "latest.pth"))
    logf.close()


if __name__ == "__main__":
    main()
