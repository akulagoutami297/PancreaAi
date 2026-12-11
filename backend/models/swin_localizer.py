"""
Swin Transformer Tumour Localizer
Uses window-based self-attention to predict bounding box coordinates.
"""

import torch
import torch.nn as nn
import timm
from typing import Tuple


class SwinLocalizer(nn.Module):
    """
    Swin Transformer-based bounding box regressor.
    Input:  (B, 1, 256, 256) CT slice
    Output: (B, 4) → [x_min, y_min, x_max, y_max] normalised [0,1]
    """

    def __init__(self, model_name: str = "swin_base_patch4_window7_224", pretrained: bool = True):
        super(SwinLocalizer, self).__init__()

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,          # remove classification head
            in_chans=1,             # single-channel CT images
            img_size=256,
        )

        feature_dim = self.backbone.num_features  # typically 1024 for swin_base

        self.regressor = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 4),
            nn.Sigmoid(),           # output in [0,1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)           # (B, feature_dim)
        if features.dim() == 3:
            features = features.mean(dim=1)   # global average over sequence
        bbox = self.regressor(features)       # (B, 4)
        return bbox


class SwinLocalizerLite(nn.Module):
    """
    Lightweight Swin-Tiny variant for faster inference.
    """

    def __init__(self, pretrained: bool = True):
        super(SwinLocalizerLite, self).__init__()

        self.backbone = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=pretrained,
            num_classes=0,
            in_chans=1,
            img_size=256,
        )

        feature_dim = self.backbone.num_features  # 768 for swin_tiny

        self.head = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 4),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        if feat.dim() == 3:
            feat = feat.mean(dim=1)
        return self.head(feat)


# ── Bounding Box Utilities ────────────────────────────────────────────────────

def compute_iou(pred_box: torch.Tensor, gt_box: torch.Tensor) -> torch.Tensor:
    """
    Compute Intersection over Union for batched boxes.
    Boxes: [x_min, y_min, x_max, y_max] normalised.
    """
    inter_x1 = torch.max(pred_box[:, 0], gt_box[:, 0])
    inter_y1 = torch.max(pred_box[:, 1], gt_box[:, 1])
    inter_x2 = torch.min(pred_box[:, 2], gt_box[:, 2])
    inter_y2 = torch.min(pred_box[:, 3], gt_box[:, 3])

    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * \
                 torch.clamp(inter_y2 - inter_y1, min=0)

    pred_area = (pred_box[:, 2] - pred_box[:, 0]) * (pred_box[:, 3] - pred_box[:, 1])
    gt_area   = (gt_box[:, 2]  - gt_box[:, 0])  * (gt_box[:, 3]  - gt_box[:, 1])
    union_area = pred_area + gt_area - inter_area + 1e-6

    return inter_area / union_area


def centre_distance_error(pred_box: torch.Tensor, gt_box: torch.Tensor) -> torch.Tensor:
    """Euclidean distance between predicted and GT bounding box centres."""
    pred_cx = (pred_box[:, 0] + pred_box[:, 2]) / 2
    pred_cy = (pred_box[:, 1] + pred_box[:, 3]) / 2
    gt_cx   = (gt_box[:, 0]  + gt_box[:, 2])  / 2
    gt_cy   = (gt_box[:, 1]  + gt_box[:, 3])  / 2
    return torch.sqrt((pred_cx - gt_cx) ** 2 + (pred_cy - gt_cy) ** 2)


class GIoULoss(nn.Module):
    """Generalised IoU loss for bounding box regression."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        iou = compute_iou(pred, target)

        enclosing_x1 = torch.min(pred[:, 0], target[:, 0])
        enclosing_y1 = torch.min(pred[:, 1], target[:, 1])
        enclosing_x2 = torch.max(pred[:, 2], target[:, 2])
        enclosing_y2 = torch.max(pred[:, 3], target[:, 3])
        enclosing_area = (enclosing_x2 - enclosing_x1) * (enclosing_y2 - enclosing_y1) + 1e-6

        pred_area = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
        gt_area   = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
        union     = pred_area + gt_area - compute_iou(pred, target) * (pred_area + gt_area - pred_area) + 1e-6

        giou = iou - (enclosing_area - union) / enclosing_area
        return 1 - giou.mean()
