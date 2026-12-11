"""
Visualization Utilities: bounding boxes, segmentation overlays, Grad-CAM heatmaps.
"""

import io
import base64
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Optional, Tuple


# ── Colour Palette ────────────────────────────────────────────────────────────
TUMOUR_COLOUR = (255, 80, 80)      # Red
BOX_COLOUR    = (80, 200, 255)     # Cyan
HEATMAP_ALPHA = 0.5


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Normalise float image to uint8 [0,255]."""
    img = img.astype(np.float32)
    lo, hi = img.min(), img.max()
    if hi - lo < 1e-6:
        return np.zeros_like(img, dtype=np.uint8)
    return ((img - lo) / (hi - lo) * 255).astype(np.uint8)


def to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert grayscale (H,W) or (1,H,W) to RGB (H,W,3) uint8."""
    if img.ndim == 3 and img.shape[0] == 1:
        img = img[0]
    if img.ndim == 2:
        img = to_uint8(img)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return to_uint8(img)


# ── Segmentation Overlay ──────────────────────────────────────────────────────

def overlay_mask(image: np.ndarray,
                 mask: np.ndarray,
                 colour: Tuple[int, int, int] = TUMOUR_COLOUR,
                 alpha: float = 0.45) -> np.ndarray:
    """
    Overlay binary segmentation mask on CT image.

    Args:
        image: (H,W) or (1,H,W) float32
        mask:  (H,W) float32 [0,1]
        colour: RGB tuple for tumour region
        alpha:  Overlay transparency

    Returns: (H,W,3) uint8 RGB
    """
    rgb   = to_rgb(image)
    binary = (mask > 0.5).astype(np.uint8)
    overlay = rgb.copy()
    overlay[binary == 1] = np.array(colour, dtype=np.uint8)
    blended = cv2.addWeighted(rgb, 1 - alpha, overlay, alpha, 0)

    # Draw contour for crisp boundary
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(blended, contours, -1, colour, 2)
    return blended


# ── Bounding Box Overlay ──────────────────────────────────────────────────────

def overlay_bbox(image: np.ndarray,
                 bbox: np.ndarray,
                 label: str = "Tumour",
                 colour: Tuple[int, int, int] = BOX_COLOUR,
                 normalised: bool = True) -> np.ndarray:
    """
    Draw bounding box on image.

    Args:
        image:      (H,W) or (1,H,W)
        bbox:       [x1, y1, x2, y2] — normalised [0,1] or pixel coords
        normalised: Whether bbox is in [0,1] range
    """
    rgb = to_rgb(image)
    h, w = rgb.shape[:2]

    if normalised:
        x1 = int(bbox[0] * w)
        y1 = int(bbox[1] * h)
        x2 = int(bbox[2] * w)
        y2 = int(bbox[3] * h)
    else:
        x1, y1, x2, y2 = [int(v) for v in bbox]

    cv2.rectangle(rgb, (x1, y1), (x2, y2), colour, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(rgb, (x1, y1 - th - 8), (x1 + tw + 4, y1), colour, -1)
    cv2.putText(rgb, label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return rgb


# ── Grad-CAM Heatmap ──────────────────────────────────────────────────────────

def apply_gradcam_heatmap(image: np.ndarray,
                          cam: np.ndarray,
                          alpha: float = HEATMAP_ALPHA) -> np.ndarray:
    """
    Apply Grad-CAM heatmap over CT image.

    Args:
        image: (H,W) float32
        cam:   (H,W) float32 [0,1] — Grad-CAM activation map
        alpha: Overlay strength

    Returns: (H,W,3) uint8
    """
    rgb = to_rgb(image)
    cam_uint8 = (cam * 255).astype(np.uint8)
    heatmap   = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap   = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb, 1 - alpha, heatmap, alpha, 0)


# ── Combined Visualisation Panel ──────────────────────────────────────────────

def create_result_panel(original: np.ndarray,
                        bbox_img: np.ndarray,
                        seg_img: np.ndarray,
                        heatmap_img: Optional[np.ndarray] = None,
                        confidence: float = 0.0,
                        dice: float = 0.0) -> np.ndarray:
    """
    Create a 2×2 (or 1×3) visualisation panel.

    Returns: (H, W, 3) uint8 panel image
    """
    panels = [original if original.ndim == 3 else to_rgb(original),
              bbox_img, seg_img]
    if heatmap_img is not None:
        panels.append(heatmap_img)

    # Resize all panels to same size
    size = (256, 256)
    panels = [cv2.resize(p, size) for p in panels]

    n = len(panels)
    if n <= 3:
        row = np.hstack(panels)
        return row
    else:
        top = np.hstack(panels[:2])
        bot = np.hstack(panels[2:])
        return np.vstack([top, bot])


# ── Matplotlib Figure → base64 ────────────────────────────────────────────────

def fig_to_base64(fig: plt.Figure) -> str:
    """Convert matplotlib figure to base64-encoded PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def array_to_base64(img: np.ndarray) -> str:
    """Convert numpy array (H,W,3 uint8) to base64 PNG."""
    success, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not success:
        raise ValueError("Failed to encode image to PNG.")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


# ── Tumour Statistics Plot ────────────────────────────────────────────────────

def plot_metrics_bar(metrics: dict, title: str = "Model Metrics") -> str:
    """Generate a bar chart of metrics as base64 PNG."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    names  = list(metrics.keys())
    values = list(metrics.values())
    colours = ["#E63946" if v < 0.7 else "#2EC4B6" for v in values]
    bars = ax.barh(names, values, color=colours, edgecolor="white", height=0.55)
    ax.set_xlim(0, 1.05)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Score")
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    b64 = fig_to_base64(fig)
    plt.close(fig)
    return b64
