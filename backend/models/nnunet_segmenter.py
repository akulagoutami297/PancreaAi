"""
nnU-Net Style Segmentation Model for Pancreatic Tumour Segmentation.
Encoder-decoder with skip connections, deep supervision, and instance normalisation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


# ── Building Blocks ───────────────────────────────────────────────────────────

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, groups=groups, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch, out_ch)
        self.conv2 = ConvBNReLU(out_ch, out_ch)
        self.skip  = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return self.conv2(self.conv1(x)) + self.skip(x)


class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.res  = ResidualBlock(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        skip = self.res(x)
        down = self.pool(skip)
        return down, skip


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.res  = ResidualBlock(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # Handle size mismatches from odd dimensions
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.res(x)


# ── nnU-Net ───────────────────────────────────────────────────────────────────

class NNUNet(nn.Module):
    """
    nnU-Net-inspired 2D segmentation network.
    Input:  (B, 1, 256, 256)
    Output: (B, 1, 256, 256) — tumour probability mask
    """

    BASE_CHANNELS = [32, 64, 128, 256, 512]

    def __init__(self, in_channels: int = 1, num_classes: int = 1,
                 deep_supervision: bool = True, channels: Optional[List[int]] = None):
        super().__init__()
        ch = channels or self.BASE_CHANNELS
        self.deep_supervision = deep_supervision

        # Encoder
        self.enc1 = EncoderBlock(in_channels, ch[0])
        self.enc2 = EncoderBlock(ch[0], ch[1])
        self.enc3 = EncoderBlock(ch[1], ch[2])
        self.enc4 = EncoderBlock(ch[2], ch[3])

        # Bottleneck
        self.bottleneck = ResidualBlock(ch[3], ch[4])

        # Decoder
        self.dec4 = DecoderBlock(ch[4], ch[3], ch[3])
        self.dec3 = DecoderBlock(ch[3], ch[2], ch[2])
        self.dec2 = DecoderBlock(ch[2], ch[1], ch[1])
        self.dec1 = DecoderBlock(ch[1], ch[0], ch[0])

        # Output heads
        self.final_conv = nn.Conv2d(ch[0], num_classes, 1)

        if deep_supervision:
            self.ds_heads = nn.ModuleList([
                nn.Conv2d(ch[1], num_classes, 1),
                nn.Conv2d(ch[2], num_classes, 1),
                nn.Conv2d(ch[3], num_classes, 1),
            ])

    def forward(self, x: torch.Tensor):
        # Encoder path
        x1, s1 = self.enc1(x)
        x2, s2 = self.enc2(x1)
        x3, s3 = self.enc3(x2)
        x4, s4 = self.enc4(x3)

        # Bottleneck
        b = self.bottleneck(x4)

        # Decoder path
        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        # Final output
        out = torch.sigmoid(self.final_conv(d1))

        if self.deep_supervision and self.training:
            ds_out = [
                torch.sigmoid(self.ds_heads[0](d2)),
                torch.sigmoid(self.ds_heads[1](d3)),
                torch.sigmoid(self.ds_heads[2](d4)),
            ]
            return out, ds_out

        return out


# ── Loss Functions ────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_flat   = pred.view(-1)
        target_flat = target.view(-1)
        intersection = (pred_flat * target_flat).sum()
        dice = (2. * intersection + self.smooth) / (pred_flat.sum() + target_flat.sum() + self.smooth)
        return 1 - dice


class CombinedSegLoss(nn.Module):
    """Dice + BCE combined loss for stable segmentation training."""

    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5):
        super().__init__()
        self.dice = DiceLoss()
        self.bce  = nn.BCELoss()
        self.dw   = dice_weight
        self.bw   = bce_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.dw * self.dice(pred, target) + self.bw * self.bce(pred, target)


class DeepSupervisionLoss(nn.Module):
    """Weighted loss across deep supervision outputs."""

    def __init__(self, weights: List[float] = None):
        super().__init__()
        self.seg_loss = CombinedSegLoss()
        self.weights  = weights or [1.0, 0.5, 0.25, 0.125]

    def forward(self, outputs, target: torch.Tensor) -> torch.Tensor:
        main_out, ds_outs = outputs
        total = self.weights[0] * self.seg_loss(main_out, target)
        for w, ds_out in zip(self.weights[1:], ds_outs):
            ds_target = F.interpolate(target, size=ds_out.shape[2:], mode='nearest')
            total += w * self.seg_loss(ds_out, ds_target)
        return total


# ── Segmentation Metrics ──────────────────────────────────────────────────────

def dice_score(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    pred_bin = (pred > threshold).float()
    intersection = (pred_bin * target).sum()
    return (2. * intersection / (pred_bin.sum() + target.sum() + 1e-8)).item()


def jaccard_index(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    pred_bin = (pred > threshold).float()
    intersection = (pred_bin * target).sum()
    union = pred_bin.sum() + target.sum() - intersection
    return (intersection / (union + 1e-8)).item()
