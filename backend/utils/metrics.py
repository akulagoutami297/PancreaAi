"""
Evaluation Metrics for all three stages of the pipeline.
"""

import numpy as np
from typing import Dict, List, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)


# ── Classification Metrics (CNN) ──────────────────────────────────────────────

def classification_metrics(y_true: np.ndarray,
                            y_prob: np.ndarray,
                            threshold: float = 0.5) -> Dict[str, float]:
    """
    Compute classification metrics from probability outputs.

    Args:
        y_true: Ground truth binary labels (0/1)
        y_prob: Predicted probabilities [0,1]
        threshold: Decision threshold

    Returns:
        Dictionary of metrics
    """
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1_score":  f1_score(y_true, y_pred, zero_division=0),
    }
    try:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
    except ValueError:
        metrics["roc_auc"] = float("nan")
    return metrics


def optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find threshold maximising F1 score using a sweep."""
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.1, 0.9, 0.05):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


# ── Localisation Metrics (Swin) ───────────────────────────────────────────────

def iou_boxes(pred_box: np.ndarray, gt_box: np.ndarray) -> float:
    """
    Compute IoU for a single pair of boxes [x1, y1, x2, y2].
    """
    ix1 = max(pred_box[0], gt_box[0])
    iy1 = max(pred_box[1], gt_box[1])
    ix2 = min(pred_box[2], gt_box[2])
    iy2 = min(pred_box[3], gt_box[3])

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    pred_area = (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1])
    gt_area   = (gt_box[2]  - gt_box[0])  * (gt_box[3]  - gt_box[1])
    union = pred_area + gt_area - inter
    return inter / union if union > 0 else 0.0


def centre_distance(pred_box: np.ndarray, gt_box: np.ndarray) -> float:
    """Euclidean distance between bounding box centres."""
    pred_cx = (pred_box[0] + pred_box[2]) / 2
    pred_cy = (pred_box[1] + pred_box[3]) / 2
    gt_cx   = (gt_box[0]  + gt_box[2])  / 2
    gt_cy   = (gt_box[1]  + gt_box[3])  / 2
    return float(np.sqrt((pred_cx - gt_cx) ** 2 + (pred_cy - gt_cy) ** 2))


def localisation_metrics(pred_boxes: List[np.ndarray],
                          gt_boxes: List[np.ndarray]) -> Dict[str, float]:
    ious = [iou_boxes(p, g) for p, g in zip(pred_boxes, gt_boxes)]
    cds  = [centre_distance(p, g) for p, g in zip(pred_boxes, gt_boxes)]
    return {
        "mean_iou":            float(np.mean(ious)),
        "median_iou":          float(np.median(ious)),
        "mean_centre_dist":    float(np.mean(cds)),
        "median_centre_dist":  float(np.median(cds)),
    }


# ── Segmentation Metrics (nnU-Net) ────────────────────────────────────────────

def dice_score(pred_mask: np.ndarray, gt_mask: np.ndarray,
               threshold: float = 0.5) -> float:
    """Sørensen–Dice coefficient."""
    pred_bin = (pred_mask > threshold).astype(np.float32)
    gt_bin   = gt_mask.astype(np.float32)
    intersection = (pred_bin * gt_bin).sum()
    return (2.0 * intersection) / (pred_bin.sum() + gt_bin.sum() + 1e-8)


def jaccard_index(pred_mask: np.ndarray, gt_mask: np.ndarray,
                  threshold: float = 0.5) -> float:
    """Jaccard Index (IoU for segmentation masks)."""
    pred_bin = (pred_mask > threshold).astype(np.float32)
    gt_bin   = gt_mask.astype(np.float32)
    intersection = (pred_bin * gt_bin).sum()
    union = pred_bin.sum() + gt_bin.sum() - intersection
    return float(intersection / (union + 1e-8))


def hausdorff_distance(pred_mask: np.ndarray, gt_mask: np.ndarray,
                       threshold: float = 0.5) -> float:
    """95th percentile Hausdorff distance between mask boundaries."""
    from scipy.spatial.distance import directed_hausdorff
    pred_pts = np.argwhere(pred_mask > threshold)
    gt_pts   = np.argwhere(gt_mask > 0.5)
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return float("nan")
    d1 = directed_hausdorff(pred_pts, gt_pts)[0]
    d2 = directed_hausdorff(gt_pts, pred_pts)[0]
    return float(max(d1, d2))


def segmentation_metrics(pred_mask: np.ndarray,
                          gt_mask: np.ndarray) -> Dict[str, float]:
    return {
        "dice":     dice_score(pred_mask, gt_mask),
        "jaccard":  jaccard_index(pred_mask, gt_mask),
    }


# ── Tumour Statistics ─────────────────────────────────────────────────────────

def tumour_statistics(mask: np.ndarray,
                      pixel_spacing_mm: float = 1.0,
                      slice_thickness_mm: float = 1.0) -> Dict:
    """
    Compute tumour statistics from a segmentation mask.

    Returns:
        tumour_pixels, estimated_area_mm2, estimated_volume_mm3 (if 3D)
    """
    binary = (mask > 0.5).astype(np.uint8)
    tumour_pixels = int(binary.sum())
    area_mm2      = tumour_pixels * (pixel_spacing_mm ** 2)
    return {
        "tumour_pixels":  tumour_pixels,
        "area_mm2":       round(area_mm2, 2),
        "coverage_pct":   round(100.0 * tumour_pixels / (mask.shape[0] * mask.shape[1]), 2),
    }
