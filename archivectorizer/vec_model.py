"""Dense prediction network: a U-Net over a pretrained ConvNeXt encoder.

Outputs, all at full input resolution:
  center  (B, 1, H, W) logits of the centerline map
  ends    (B, 1, H, W) logits of the endpoint map
  ink     (B, 4, H, W) logits of the per-pixel line weight class (vec_core.INK_*)

Being fully convolutional, it has no limit on how many lines a tile holds, and
neighbouring tiles agree at their seams, unlike set or sequence prediction.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from archivectorizer.vec_core import INK_THICK, INK_THIN, NUM_INK, NUM_JUNC

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ConvBNAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.GELU(),
        )


class UpBlock(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(ConvBNAct(cin + cskip, cout), ConvBNAct(cout, cout))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class DenseVectorNet(nn.Module):
    def __init__(self, backbone: str = "convnext_tiny", pretrained: bool = True) -> None:
        super().__init__()
        import timm

        self.backbone_name = backbone
        self.encoder = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3))
        c4, c8, c16, c32 = self.encoder.feature_info.channels()
        # Full-resolution stem: the encoder patchifies by 4, which would lose 1 px lines.
        self.stem1 = nn.Sequential(ConvBNAct(3, 32), ConvBNAct(32, 32))
        self.stem2 = nn.Sequential(ConvBNAct(32, 64, stride=2), ConvBNAct(64, 64))
        self.up16 = UpBlock(c32, c16, 256)
        self.up8 = UpBlock(256, c8, 192)
        self.up4 = UpBlock(192, c4, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 32, 32)
        # one shared full-resolution head: channel 0 center, 1 ends, then the ink classes,
        # then one heatmap per junction type (vec_core.JUNC_*)
        self.head = nn.Sequential(ConvBNAct(32, 32), nn.Conv2d(32, 2 + NUM_INK + NUM_JUNC, 1))
        with torch.no_grad():
            self.head[-1].bias[:2] = -4.0  # sparse targets: start near zero
            self.head[-1].bias[2 + NUM_INK:] = -4.0

    def forward(self, x: torch.Tensor) -> dict:
        s1 = self.stem1(x)
        s2 = self.stem2(s1)
        f4, f8, f16, f32 = self.encoder(x)
        y = self.up16(f32, f16)
        y = self.up8(y, f8)
        y = self.up4(y, f4)
        y = self.up2(y, s2)
        y = self.up1(y, s1)
        h = self.head(y)
        return {"center": h[:, 0:1], "ends": h[:, 1:2], "ink": h[:, 2:2 + NUM_INK], "junc": h[:, 2 + NUM_INK:]}


def heatmap_focal_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    """CornerNet focal loss for soft heatmaps (positives where target ~ 1)."""
    if logits.dim() == 4 and logits.shape[1] == 1:
        logits = logits[:, 0]
    assert logits.shape == target.shape, (tuple(logits.shape), tuple(target.shape))
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    t = target.float()
    pos = t.ge(0.99).float()
    neg = 1.0 - pos
    pos_loss = -torch.log(p) * (1 - p) ** alpha * pos
    neg_loss = -torch.log(1 - p) * p ** alpha * (1 - t) ** beta * neg
    n = pos.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / n


INK_CLASS_WEIGHTS = (0.1, 1.5, 1.5, 1.5, 1.0)


def ink_loss(logits: torch.Tensor, target: torch.Tensor, cls_w: torch.Tensor) -> torch.Tensor:
    """Weighted cross-entropy over ink classes. Target 255 is skipped; 254 (a stroke of
    unknown weight) asks for the three line classes together: -log(p_thin + p_medium
    + p_thick), weighted like a line class."""
    logp = F.log_softmax(logits, dim=1)
    known = target < 254
    t = torch.where(known, target, torch.zeros_like(target))
    nll = -logp.gather(1, t.unsqueeze(1)).squeeze(1)
    w = cls_w[t] * known
    anyl = target == 254
    num = (nll * w).sum()
    den = w.sum()
    if anyl.any():
        lines = logp[:, INK_THIN:INK_THICK + 1]
        nll_any = -torch.logsumexp(lines, dim=1)
        wa = cls_w[INK_THIN]
        num = num + (nll_any * anyl).sum() * wa
        den = den + anyl.sum() * wa
    return num / den.clamp_min(1e-6)


def _soft_erode(x: torch.Tensor) -> torch.Tensor:
    return torch.min(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def _soft_open(x: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(_soft_erode(x), 3, 1, 1)


def soft_skeleton(x: torch.Tensor, iters: int = 4) -> torch.Tensor:
    """Differentiable skeleton by repeated soft erosion and opening (Shit et al.,
    clDice, CVPR 2021)."""
    skel = F.relu(x - _soft_open(x))
    for _ in range(iters):
        x = _soft_erode(x)
        delta = F.relu(x - _soft_open(x))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def cldice_loss(center_logits: torch.Tensor, center_t: torch.Tensor) -> torch.Tensor:
    """1 - clDice between the predicted centerline map and the target: the predicted
    skeleton must lie on the drawn strokes and the drawn centerlines must be covered,
    so a gap or a bridge costs in proportion to its length, not its few pixels."""
    p = torch.sigmoid(center_logits.float())
    t = center_t.float().unsqueeze(1) if center_t.dim() == 3 else center_t.float()
    v_gt = (t > 0.1).float()  # stroke band, ~2 px either side of the centerline
    s_gt = (t > 0.99).float()  # the centerline itself
    s_p = soft_skeleton(p)
    tprec = (s_p * v_gt).sum() / s_p.sum().clamp_min(1.0)
    tsens = (s_gt * p).sum() / s_gt.sum().clamp_min(1.0)
    return 1.0 - 2.0 * tprec * tsens / (tprec + tsens).clamp_min(1e-6)


class DenseVectorLoss(nn.Module):
    def __init__(self, w_center: float = 1.0, w_ends: float = 1.0, w_ink: float = 1.0, w_junc: float = 1.0,
                 w_cldice: float = 0.3) -> None:
        super().__init__()
        self.w = (w_center, w_ends, w_ink, w_junc, w_cldice)
        self.register_buffer("cls_w", torch.tensor(INK_CLASS_WEIGHTS))

    def forward(self, out: dict, center: torch.Tensor, ends: torch.Tensor, ink: torch.Tensor,
                junc: torch.Tensor | None = None) -> dict:
        lc = heatmap_focal_loss(out["center"], center)
        le = heatmap_focal_loss(out["ends"], ends)
        li = ink_loss(out["ink"].float(), ink.long(), self.cls_w)
        total = self.w[0] * lc + self.w[1] * le + self.w[2] * li
        res = {"center": lc.detach(), "ends": le.detach(), "ink": li.detach()}
        if junc is not None and "junc" in out:
            lj = heatmap_focal_loss(out["junc"], junc)
            total = total + self.w[3] * lj
            res["junc"] = lj.detach()
        if self.w[4] > 0:
            lk = cldice_loss(out["center"], center)
            total = total + self.w[4] * lk
            res["cldice"] = lk.detach()
        res["loss"] = total
        return res


def normalize_gray(img_u8: torch.Tensor) -> torch.Tensor:
    """(B, H, W) uint8 gray -> (B, 3, H, W) float normalized for the ImageNet encoder."""
    x = img_u8.float().div(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def load_model(path: str, device: str | torch.device = "cpu") -> DenseVectorNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = DenseVectorNet(ck.get("backbone", "convnext_tiny"), pretrained=False)
    sd, own = ck["model"], model.state_dict()
    for k in ("head.1.weight", "head.1.bias"):
        n = own[k].shape[0] - sd[k].shape[0]
        if n > 0:  # a model from before the junction maps: they stay empty (sigmoid(-4))
            pad = torch.zeros((n,) + tuple(sd[k].shape[1:]), dtype=sd[k].dtype)
            sd[k] = torch.cat([sd[k], pad - 4.0 if k.endswith("bias") else pad], 0)
    model.load_state_dict(sd)
    return model.to(device).eval()
