# -*- coding: utf-8 -*-
"""
FBC-Net: Frequency-Boundary-Consistency Network
================================================

Three deliberately independent modules:
    1. use_bssf: Band-Selective Scale Fusion (BSSF)
    2. use_stnr: Structure-Tensor Normal Rectification (STNR)
    3. use_crc : Cross-Resolution Logit Calibration (CRLC)

Encoder:
    VMamba-S2L15, shared with MoEMixer.
    x1: 1/4, 128; x2: 1/8, 256; x3: 1/16, 512; x4: 1/32, 1024.

Convention:
    x1 + x2 -> shallow features
    x3 + x4 -> deep features

The decoder returns one feature map to STNR and one probability map from CRLC,
so the intermediate interface stays small and the ablation switches are clean.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # support both "python fbcnet.py" and "from models.fbcnet import FBCNet"
    from .vmamba import vmamba_base_s2l15
except ImportError:
    from vmamba import vmamba_base_s2l15


def _group_norm(channels):
    groups = 8
    while groups > 1 and channels % groups != 0:
        groups //= 2
    return nn.GroupNorm(groups, channels)


class ConvNormAct(nn.Module):
    """Small convolution block used throughout the decoder."""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, groups=1, act=True):
        super().__init__()
        padding = kernel_size // 2
        layers = [
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            _group_norm(out_ch),
        ]
        if act:
            layers.append(nn.GELU())
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class BandSplit(nn.Module):
    """
    Fixed low-pass / residual high-pass decomposition.

    The low band is obtained by 2x average pooling followed by bilinear
    restoration. The high band is the residual x - low. A learnable
    channel gain lets the network decide how much high-frequency evidence
    each channel should contribute.
    """

    def __init__(self, dim):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.low_proj = ConvNormAct(dim, dim, kernel_size=1)
        self.high_proj = ConvNormAct(dim, dim, kernel_size=1)
        self.high_gain = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x):
        low = F.interpolate(
            self.pool(x), size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        high = x - low
        return self.low_proj(low), self.high_proj(high) * self.high_gain


class BandSelectiveFusion(nn.Module):
    """
    Innovation 1: Band-Selective Scale Fusion (BSSF).

    Shallow group : x1 (1/4) and x2 (1/8)
    Deep group    : x3 (1/16) and x4 (1/32)

    The two groups are first fused separately. Their low-frequency
    components are compared to form an agreement map A. A is then used
    as a reliability gate for high-frequency injection:

        F = S + gamma * Phi([L_t, A * H_s, (1 - A) * H_t])

    Thus shallow detail is injected only where shallow and deep evidence
    describe the same underlying structure. If the bands disagree, the
    module falls back to the high-frequency component of the deep path.

    When use_bssf is False, the module degenerates to a plain two-branch
    FPN fusion, which is the intended ablation baseline.
    """

    def __init__(self, channels=(128, 256, 512, 1024), dim=96, use_bssf=True):
        super().__init__()
        self.use_bssf = use_bssf

        c1, c2, c3, c4 = channels
        self.p1 = ConvNormAct(c1, dim, kernel_size=1)
        self.p2 = ConvNormAct(c2, dim, kernel_size=1)
        self.p3 = ConvNormAct(c3, dim, kernel_size=1)
        self.p4 = ConvNormAct(c4, dim, kernel_size=1)

        # Shallow group: x2 is lifted to the x1 resolution.
        self.fuse_s = nn.Sequential(
            ConvNormAct(dim * 2, dim, kernel_size=3),
            ConvNormAct(dim, dim, kernel_size=3),
        )

        # Deep group: x4 is lifted to the x3 resolution.
        self.fuse_d = nn.Sequential(
            ConvNormAct(dim * 2, dim, kernel_size=3),
            ConvNormAct(dim, dim, kernel_size=3),
        )
        self.up_d = ConvNormAct(dim, dim, kernel_size=3)

        # Plain ablation path.
        self.plain_fuse = ConvNormAct(dim * 2, dim, kernel_size=3)

        if use_bssf:
            self.band_s = BandSplit(dim)
            self.band_d = BandSplit(dim)
            self.agreement = nn.Sequential(
                ConvNormAct(dim * 3, dim, kernel_size=3),
                nn.Conv2d(dim, dim, kernel_size=1),
                nn.Sigmoid(),
            )
            self.out_proj = ConvNormAct(dim * 3, dim, kernel_size=3)
            # Non-zero initialization keeps gradients alive in the new branch.
            self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, x1, x2, x3, x4):
        p1 = self.p1(x1)
        p2 = self.p2(x2)
        p3 = self.p3(x3)
        p4 = self.p4(x4)

        # ----------------------------- shallow group -----------------------------
        p2_up = F.interpolate(
            p2, size=p1.shape[-2:], mode="bilinear", align_corners=False
        )
        s = self.fuse_s(torch.cat([p1, p2_up], dim=1))  # [B, D, 1/4, 1/4]

        # ------------------------------ deep group -------------------------------
        p4_up = F.interpolate(
            p4, size=p3.shape[-2:], mode="bilinear", align_corners=False
        )
        d = self.fuse_d(torch.cat([p3, p4_up], dim=1))  # [B, D, 1/16, 1/16]
        d = F.interpolate(
            d, size=p2.shape[-2:], mode="bilinear", align_corners=False
        )
        d = self.up_d(d)  # [B, D, 1/8, 1/8]
        d = F.interpolate(
            d, size=p1.shape[-2:], mode="bilinear", align_corners=False
        )  # [B, D, 1/4, 1/4]

        if not self.use_bssf:
            return self.plain_fuse(torch.cat([s, d], dim=1))

        # --------------------- band-selective cross-scale fusion -----------------
        low_s, high_s = self.band_s(s)
        low_d, high_d = self.band_d(d)

        agreement = self.agreement(
            torch.cat([low_s, low_d, (low_s - low_d).abs()], dim=1)
        )
        fused = self.out_proj(
            torch.cat(
                [low_d, agreement * high_s, (1.0 - agreement) * high_d], dim=1
            )
        )
        return s + self.gamma * fused


class StructureTensorNormalRectification(nn.Module):
    """
    Innovation 2: Structure-Tensor Normal Rectification (STNR).

    The local structure tensor of the fused feature gives a normal direction
    n(p) and a coherence value kappa(p). We sample the feature at p + r*n
    and p - r*n, then use the cross-boundary difference as boundary evidence.
    A gated residual updates the feature:

        F' = F + gamma * g([F, delta, c, kappa]) * phi([F, delta, c, kappa])

    This is an anisotropic feature operator, not an auxiliary boundary head.
    It requires no boundary label, level-set field, second encoder, or
    attention map. In flat regions the coherence gate suppresses sampling.
    """

    def __init__(self, dim, radius_init=1.0):
        super().__init__()
        self.radius = nn.Parameter(torch.tensor(float(radius_init)))

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3)
        sobel_y = sobel_x.transpose(2, 3).contiguous()
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

        self.fuse = ConvNormAct(dim * 2 + 2, dim, kernel_size=3)
        self.gate = nn.Sequential(
            ConvNormAct(dim + 2, dim, kernel_size=1),
            nn.Conv2d(dim, dim, kernel_size=1),
        )
        self.out = nn.Conv2d(dim, dim, kernel_size=1)
        nn.init.normal_(self.out.weight, std=0.02)
        nn.init.zeros_(self.out.bias)
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def _structure_tensor(self, x):
        b, c, h, w = x.shape
        sobel_x = self.sobel_x.expand(c, 1, 3, 3)
        sobel_y = self.sobel_y.expand(c, 1, 3, 3)
        gx = F.conv2d(x, sobel_x, padding=1, groups=c)
        gy = F.conv2d(x, sobel_y, padding=1, groups=c)

        # Aggregate channel-wise gradients into one local orientation field.
        gx = gx.mean(dim=1, keepdim=True)
        gy = gy.mean(dim=1, keepdim=True)

        jxx = F.avg_pool2d(gx * gx, kernel_size=5, stride=1, padding=2)
        jxy = F.avg_pool2d(gx * gy, kernel_size=5, stride=1, padding=2)
        jyy = F.avg_pool2d(gy * gy, kernel_size=5, stride=1, padding=2)

        # Principal eigenvector of the 2x2 structure tensor: boundary normal.
        theta = 0.5 * torch.atan2(2.0 * jxy, jxx - jyy + 1e-6)
        normal_x = torch.cos(theta)
        normal_y = torch.sin(theta)

        # Anisotropy / coherence: close to 0 in flat or isotropic regions.
        coherence = torch.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2 + 1e-6)
        coherence = coherence / (jxx + jyy + 1e-6)
        return normal_x, normal_y, coherence.clamp(0.0, 1.0)

    def _sample_pair(self, x, normal_x, normal_y, coherence):
        b, c, h, w = x.shape
        r = F.softplus(self.radius).clamp(0.5, 3.0)

        base_x = (torch.arange(w, device=x.device, dtype=x.dtype) + 0.5) / w * 2 - 1
        base_y = (torch.arange(h, device=x.device, dtype=x.dtype) + 0.5) / h * 2 - 1
        base_x = base_x.view(1, 1, 1, w).expand(b, 1, h, w)
        base_y = base_y.view(1, 1, h, 1).expand(b, 1, h, w)

        # Convert feature-pixel offsets to normalized grid coordinates.
        offset_x = normal_x * coherence * r * 2.0 / max(w - 1, 1)
        offset_y = normal_y * coherence * r * 2.0 / max(h - 1, 1)

        grid_plus = torch.cat([base_x + offset_x, base_y + offset_y], dim=1)
        grid_minus = torch.cat([base_x - offset_x, base_y - offset_y], dim=1)
        grid_plus = grid_plus.permute(0, 2, 3, 1)
        grid_minus = grid_minus.permute(0, 2, 3, 1)

        sample_plus = F.grid_sample(
            x, grid_plus, mode="bilinear", padding_mode="border", align_corners=False
        )
        sample_minus = F.grid_sample(
            x, grid_minus, mode="bilinear", padding_mode="border", align_corners=False
        )
        return sample_plus, sample_minus

    def forward(self, x):
        normal_x, normal_y, coherence = self._structure_tensor(x)
        sample_plus, sample_minus = self._sample_pair(
            x, normal_x, normal_y, coherence
        )

        difference = sample_plus - sample_minus
        contrast = difference.abs().mean(dim=1, keepdim=True)
        contrast = contrast / (contrast.amax(dim=(2, 3), keepdim=True) + 1e-6)
        contrast = contrast * coherence

        evidence = torch.cat([x, difference, contrast, coherence], dim=1)
        gate = torch.sigmoid(
            self.gate(torch.cat([x, contrast, coherence], dim=1))
        )
        residual = self.out(self.fuse(evidence))
        return x + self.gamma * gate * residual


class CrossResolutionLogitCalibration(nn.Module):
    """
    Innovation 3: Cross-Resolution Logit Calibration (CRLC).

    Two heads predict from the same fused feature at 1/4 and 1/8. The coarse
    prediction is the stable semantic anchor; the fine prediction supplies
    detail. Their difference is a residual:

        z = z_c + w * (z_f - z_c),   w in [0, 1]

    w is predicted from the two logits, their difference, and the local edge
    magnitude of the fine prediction. Thus the readout is a learned convex
    combination, not an average of independently trained branches. A single
    final output is used; no auxiliary boundary loss is required.

    When use_crc is False, only the fine head is used.
    """

    def __init__(self, dim, num_classes=1, use_crc=True):
        super().__init__()
        self.use_crc = use_crc
        self.fine_head = nn.Sequential(
            ConvNormAct(dim, dim, kernel_size=3),
            ConvNormAct(dim, dim, kernel_size=3),
            nn.Conv2d(dim, num_classes, kernel_size=1),
        )

        if use_crc:
            self.coarse_head = nn.Sequential(
                ConvNormAct(dim, dim, kernel_size=3),
                ConvNormAct(dim, dim, kernel_size=3),
                nn.Conv2d(dim, num_classes, kernel_size=1),
            )
            self.gate = nn.Sequential(
                ConvNormAct(num_classes * 4, dim, kernel_size=3),
                nn.Conv2d(dim, num_classes, kernel_size=1),
            )
            # Start close to the fine head while remaining learnable.
            nn.init.constant_(self.gate[-1].bias, 2.0)

    @staticmethod
    def _edge(logits):
        prob = torch.sigmoid(logits)
        gx = prob[..., :, 1:] - prob[..., :, :-1]
        gy = prob[..., 1:, :] - prob[..., :-1, :]
        gx = F.pad(gx, (0, 1, 0, 0))
        gy = F.pad(gy, (0, 0, 0, 1))
        edge = gx.abs() + gy.abs()
        edge = edge / (edge.amax(dim=(2, 3), keepdim=True) + 1e-6)
        return edge

    def forward(self, feat, out_size=None):
        fine = self.fine_head(feat)

        if not self.use_crc:
            logits = fine
        else:
            coarse_feat = F.avg_pool2d(feat, kernel_size=2, stride=2)
            coarse = self.coarse_head(coarse_feat)
            coarse = F.interpolate(
                coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False
            )

            difference = fine - coarse
            edge = self._edge(fine)
            weight = torch.sigmoid(
                self.gate(torch.cat([fine, coarse, difference, edge], dim=1)) + edge
            )
            logits = coarse + weight * difference

        if out_size is not None:
            logits = F.interpolate(
                logits, size=out_size, mode="bilinear", align_corners=False
            )
        return torch.sigmoid(logits)


class FBCNet(nn.Module):
    """
    FBC-Net with a shared VMamba-S2L15 encoder.

    Args:
        num_classes: output channels, 1 for binary medical segmentation.
        hidden_dim: decoder width D.
        use_bssf: enable Band-Selective Scale Fusion.
        use_stnr: enable Structure-Tensor Normal Rectification.
        use_crc: enable Cross-Resolution Logit Calibration.
        pretrained: path to the VMamba checkpoint. If None, the checkpoint
            next to this file is used when it exists.

    Ablation:
        FBCNet(use_bssf=False, use_stnr=False, use_crc=False) is the plain
        FPN + single-head baseline.
    """

    def __init__(
        self,
        num_classes=1,
        hidden_dim=96,
        use_bssf=False,
        use_stnr=True,
        use_crc=False,
        pretrained=None,
    ):
        super().__init__()
        self.use_bssf = use_bssf
        self.use_stnr = use_stnr
        self.use_crc = use_crc

        self.conv = nn.Sequential(
            nn.Conv2d(1, 3, kernel_size=1),
            nn.GroupNorm(1, 3),
            nn.GELU(),
        )

        if pretrained is None:
            candidate = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "vssm_base_0229_ckpt_epoch_237.pth",
            )
            pretrained = candidate if os.path.exists(candidate) else None

        self.backbone = vmamba_base_s2l15(pretrained=pretrained)
        channels = [128, 256, 512, 1024]

        self.decoder = BandSelectiveFusion(
            channels=channels, dim=hidden_dim, use_bssf=use_bssf
        )
        self.stnr = (
            StructureTensorNormalRectification(hidden_dim) if use_stnr else None
        )
        self.head = CrossResolutionLogitCalibration(
            hidden_dim, num_classes=num_classes, use_crc=use_crc
        )

    def forward(self, x):
        if x.size(1) == 1:
            x = self.conv(x)

        x1, x2, x3, x4 = self.backbone(x)
        feat = self.decoder(x1, x2, x3, x4)

        if self.stnr is not None:
            feat = self.stnr(feat)

        return self.head(feat, out_size=x.shape[-2:])


if __name__ == "__main__":
    from thop import clever_format, profile

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = FBCNet().to(device)
    x = torch.randn((1, 3, 256, 256), device=device)
    with torch.no_grad():
        y = model(x)
    print("output:", tuple(y.shape))

    try:
        macs, params = profile(model, inputs=(x,), verbose=False)
        flops, params = clever_format([macs * 2, params], "%.2f")
        print(f"FLOPs: {flops}")
        print(f"Params: {params}")
    except Exception as exc:
        print(f"profile skipped: {exc}")
