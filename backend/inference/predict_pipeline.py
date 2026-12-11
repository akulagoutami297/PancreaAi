"""
Pancreatic Tumour Detection — Inference Pipeline
=================================================
Uses calibrated thresholds from thresholds.json if available.
Falls back to safe heuristics if not yet calibrated.
"""

import os, io, sys, json, time, base64, logging, shutil, threading, tempfile
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)

BACKEND_ROOT = Path(__file__).resolve().parent.parent


def _resolve_backend_path(env_key: str, default_path: Path) -> Path:
    raw = os.getenv(env_key, "").strip()
    if not raw:
        return default_path.resolve()
    candidate = Path(raw)
    return candidate.resolve() if candidate.is_absolute() else (BACKEND_ROOT / candidate).resolve()


MODELS_DIR = _resolve_backend_path("TRAINED_MODELS_DIR", BACKEND_ROOT / "datasets" / "trained_models")
THRESHOLDS_FILE = _resolve_backend_path("THRESHOLDS_FILE", BACKEND_ROOT / "datasets" / "thresholds.json")


# ═══════════════════════════════════════════════════════════════════════════════
#  THRESHOLD LOADER
# ═══════════════════════════════════════════════════════════════════════════════

_cached_thresholds = None
_cached_cnn_model  = None   # cached ResNet-18 model
_cached_swin_model = None   # cached Swin-Tiny localizer
_cached_nnunet_model = None # cached nnU-Net segmenter
_MODEL_LOAD_LOCK = threading.RLock()
_MODELS_INITIALIZED = False
_MODEL_INIT_RESULT: dict | None = None

CNN_MODEL_PATH = _resolve_backend_path("CNN_MODEL_PATH", MODELS_DIR / "resnet18_classifier.pth")
SWIN_MODEL_PATH = _resolve_backend_path("SWIN_MODEL_PATH", MODELS_DIR / "swin_localizer.pth")
NNUNET_MODEL_PATH = _resolve_backend_path("NNUNET_MODEL_PATH", MODELS_DIR / "nnunet_segmenter.pth")


def _resolve_model_url(url_env_key: str, filename: str) -> str | None:
    """Resolve optional direct model download URL override."""
    explicit = os.getenv(url_env_key, "").strip()
    return explicit or None


def _download_direct_url(url: str, local_path: Path) -> bool:
    """Download a weight file from a direct HTTP(S) URL into local_path."""
    try:
        import requests
    except ImportError:
        logger.warning("requests is unavailable; cannot download %s from %s", local_path.name, url)
        return False

    timeout = float(os.getenv("MODEL_DOWNLOAD_TIMEOUT_SECONDS", "120"))
    headers = {"User-Agent": "PancreaAI/1.0"}
    hf_token = os.getenv("HF_TOKEN", "").strip()
    if hf_token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {hf_token}"

    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_path.with_name(f"{local_path.name}.download.tmp")
    logger.info("Downloading model weight %s from %s", local_path.name, url)
    try:
        with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as handle:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        if tmp_path.stat().st_size == 0:
            raise ValueError("Downloaded weight file is empty.")
        tmp_path.replace(local_path)
        logger.info("Downloaded %s (%d bytes)", local_path.name, local_path.stat().st_size)
        return True
    except Exception as exc:
        logger.error("Failed to download model weight %s from %s: %s", local_path.name, url, exc)
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        return False


def _ensure_model_file(local_path: Path, url_env_key: str, default_filename: str) -> bool:
    """Ensure a model weight file exists locally, downloading from HF Hub or direct URL if needed."""
    if local_path.exists() and local_path.stat().st_size > 0:
        return True
    if os.getenv("AUTO_DOWNLOAD_MODELS", "true").strip().lower() in ("0", "false", "no"):
        return False

    direct_url = _resolve_model_url(url_env_key, default_filename)
    if direct_url:
        return _download_direct_url(direct_url, local_path)

    repo_id = os.getenv("HF_MODEL_REPO_ID", "").strip().strip("/")
    if not repo_id or repo_id.startswith("your-username/"):
        logger.warning("HF_MODEL_REPO_ID is not configured; cannot auto-download %s", default_filename)
        return False

    revision = os.getenv("HF_MODEL_REVISION", "main").strip() or "main"
    hf_token = os.getenv("HF_TOKEN", "").strip()
    target_dir = local_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s from Hugging Face repo %s (dir=%s)", default_filename, repo_id, target_dir)
    try:
        from huggingface_hub import hf_hub_download

        download_kwargs = {
            "repo_id": repo_id,
            "filename": default_filename,
            "revision": revision,
            "local_dir": str(target_dir),
        }
        if hf_token:
            download_kwargs["token"] = hf_token

        downloaded = Path(hf_hub_download(**download_kwargs))
        if downloaded.exists() and downloaded.resolve() != local_path.resolve():
            shutil.copy2(downloaded, local_path)
        if not local_path.exists() or local_path.stat().st_size == 0:
            raise FileNotFoundError(f"Downloaded weight file missing or empty at {local_path}")
        logger.info("Downloaded %s (%d bytes)", local_path.name, local_path.stat().st_size)
        return True
    except Exception as exc:
        logger.error("Failed to download %s from Hugging Face (%s): %s", default_filename, repo_id, exc)
        return False


def _ensure_model_weights() -> None:
    """Ensure trained weights exist locally before model loading."""
    for path_obj, url_env_key, filename in (
        (CNN_MODEL_PATH, "CNN_MODEL_URL", "resnet18_classifier.pth"),
        (SWIN_MODEL_PATH, "SWIN_MODEL_URL", "swin_localizer.pth"),
        (NNUNET_MODEL_PATH, "NNUNET_MODEL_URL", "nnunet_segmenter.pth"),
    ):
        _ensure_model_file(path_obj, url_env_key, filename)


def _load_cnn_model():
    """Load trained ResNet-18 model if available. Returns None if not trained yet."""
    global _cached_cnn_model
    with _MODEL_LOAD_LOCK:
        if _cached_cnn_model is not None:
            return _cached_cnn_model
        if not CNN_MODEL_PATH.exists():
            return None
        try:
            import torch
            from torchvision import models
            import torch.nn as nn

            model = models.resnet18(weights=None)
            num_features = model.fc.in_features
            model.fc = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(num_features, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 1),
                nn.Sigmoid()
            )
            checkpoint = torch.load(CNN_MODEL_PATH, map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["model_state"])
            model.eval()
            _cached_cnn_model = model
            val_acc = checkpoint.get("val_acc", 0)
            f1      = checkpoint.get("f1", 0)
            logger.info("Loaded ResNet-18 model (val_acc=%.1f%% F1=%.1f%%)", val_acc, f1 * 100)
            return model
        except Exception as e:
            logger.warning("Could not load CNN model: %s", e)
            return None


def initialize_models() -> dict:
    """Ensure external weights are present and load available models once during startup.

    Startup never crashes if model weights are missing or remote download fails;
    missing models are logged explicitly and reflected in /health status.
    """
    global _MODELS_INITIALIZED, _MODEL_INIT_RESULT
    with _MODEL_LOAD_LOCK:
        if _MODELS_INITIALIZED:
            return dict(_MODEL_INIT_RESULT or {})
        started = time.perf_counter()
        try:
            _ensure_model_weights()
        except Exception as exc:
            logger.error("Unexpected error while checking/downloading model weights: %s", exc)

        loaded = {}
        for key, loader in (
            ("cnn", _load_cnn_model),
            ("swin", _load_swin_model),
            ("nnunet", _load_nnunet_model),
        ):
            try:
                loaded[key] = loader() is not None
            except Exception as exc:
                logger.error("Failed to initialize %s model cleanly: %s", key, exc)
                loaded[key] = False

        missing = [k for k, ok in loaded.items() if not ok]
        if missing:
            logger.error(
                "One or more model weights failed to load (%s); backend will run in degraded heuristic mode until available.",
                ", ".join(missing),
            )
        _MODEL_INIT_RESULT = dict(loaded)
        _MODELS_INITIALIZED = True
    logger.info("PERF stage=Model Initialization duration_s=%.3f loaded=%s", time.perf_counter() - started, loaded)
    return loaded


def _prepare_classifier_tensor(img_n: np.ndarray):
    import torch

    resized = cv2.resize(img_n, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32, copy=False)
    img_3ch = np.broadcast_to(resized, (3, 224, 224))
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    normalized = np.ascontiguousarray((img_3ch - mean) / std)
    return torch.from_numpy(normalized).unsqueeze(0)


def _cnn_predict(img_n: np.ndarray, model_input=None) -> Optional[float]:
    """
    Run ResNet-18 inference on preprocessed image.
    Returns probability 0-1, or None if model not available.
    """
    model = _load_cnn_model()
    if model is None:
        return None
    try:
        import torch
        tensor = model_input if model_input is not None else _prepare_classifier_tensor(img_n)
        with torch.inference_mode():
            prob = model(tensor).squeeze().item()
        return float(prob)
    except Exception as e:
        logger.warning(f"CNN inference failed: {e}")
        return None



# SWIN_MODEL_PATH & NNUNET_MODEL_PATH are defined alongside CNN_MODEL_PATH above.


def _load_swin_model():
    """Load trained Swin Transformer localizer if available."""
    global _cached_swin_model
    with _MODEL_LOAD_LOCK:
        if _cached_swin_model is not None:
            return _cached_swin_model
        if not SWIN_MODEL_PATH.exists():
            return None
        try:
            import torch, timm
            import torch.nn as nn

            backbone = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=0)
            feat_dim = backbone.num_features

            class SwinLocalizer(nn.Module):
                def __init__(self, backbone, feat_dim):
                    super().__init__()
                    self.backbone = backbone
                    self.bbox_head = nn.Sequential(
                        nn.LayerNorm(feat_dim), nn.Linear(feat_dim, 256), nn.GELU(),
                        nn.Dropout(0.3), nn.Linear(256, 64), nn.GELU(),
                        nn.Linear(64, 4), nn.Sigmoid()
                    )
                def forward(self, x):
                    return self.bbox_head(self.backbone(x))

            model = SwinLocalizer(backbone, feat_dim)
            ckpt  = torch.load(SWIN_MODEL_PATH, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model_state"])
            model.eval()
            _cached_swin_model = model
            logger.info("Loaded Swin Transformer localizer (IoU=%.3f)", ckpt.get("val_iou", 0))
            return model
        except Exception as e:
            logger.warning("Could not load Swin model: %s", e)
            return None


def _swin_predict_bbox(img_n: np.ndarray, model_input=None):
    """Run Swin Transformer to predict bounding box. Returns [x1,y1,x2,y2] or None."""
    model = _load_swin_model()
    if model is None:
        return None
    try:
        import torch
        tensor = model_input if model_input is not None else _prepare_classifier_tensor(img_n)
        with torch.inference_mode():
            bbox = model(tensor).squeeze().tolist()
        return [round(b, 3) for b in bbox]
    except Exception as e:
        logger.warning(f"Swin inference failed: {e}")
        return None


def _load_nnunet_model():
    """Load trained nnU-Net segmenter if available."""
    global _cached_nnunet_model
    with _MODEL_LOAD_LOCK:
        if _cached_nnunet_model is not None:
            return _cached_nnunet_model
        if not NNUNET_MODEL_PATH.exists():
            return None
        try:
            import torch
            sys.path.insert(0, str(Path(__file__).parent.parent))
            from models.nnunet_segmenter import NNUNet
            model = NNUNet(in_channels=1)
            ckpt  = torch.load(NNUNET_MODEL_PATH, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model_state"])
            model.float().eval()
            _cached_nnunet_model = model
            logger.info("Loaded nnU-Net segmenter (Dice=%.3f)", ckpt.get("val_dice", 0))
            return model
        except Exception as e:
            logger.warning("Could not load nnU-Net model: %s", e)
            return None


def _nnunet_predict_with_probs(img_n: np.ndarray) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Run nnU-Net once to return ((256,256) uint8 mask, (256,256) float32 probability map)."""
    model = _load_nnunet_model()
    if model is None:
        return None, None
    try:
        import torch

        tensor = torch.from_numpy(np.ascontiguousarray(img_n, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
        with torch.inference_mode():
            pred = model(tensor)
            if isinstance(pred, tuple):
                pred = pred[0]
        probs = pred.squeeze().numpy().astype(np.float32, copy=False)
        mask = (probs > 0.5).astype(np.uint8) * 255
        return mask, probs
    except Exception as e:
        logger.warning(f"nnU-Net inference failed: {e}")
        return None, None


def _nnunet_predict_mask(img_n: np.ndarray) -> Optional[np.ndarray]:
    """Run nnU-Net to predict segmentation mask. Returns (256,256) uint8 mask or None."""
    mask, _ = _nnunet_predict_with_probs(img_n)
    return mask


def _nnunet_predict_proba(img_n: np.ndarray) -> Optional[np.ndarray]:
    """Run nnU-Net to predict raw probability map. Returns (256,256) float32 map or None."""
    _, probs = _nnunet_predict_with_probs(img_n)
    return probs


_ORIG_NNUNET_PREDICT_MASK = _nnunet_predict_mask
_ORIG_NNUNET_PREDICT_PROBA = _nnunet_predict_proba


def _load_thresholds() -> Optional[Dict]:
    global _cached_thresholds
    if _cached_thresholds is not None:
        return _cached_thresholds
    if THRESHOLDS_FILE.exists():
        try:
            with open(THRESHOLDS_FILE) as f:
                _cached_thresholds = json.load(f)
            logger.info(f"✅ Loaded calibrated thresholds (F1={_cached_thresholds['calibration_metrics']['f1']*100:.1f}%,"
                        f" threshold={_cached_thresholds['decision_threshold']:.3f})")
        except Exception as e:
            logger.warning(f"Could not load thresholds.json: {e}")
    else:
        logger.warning("⚠️  No thresholds.json found — using heuristic mode. "
                       "Run: python calibrate_and_predict.py --calibrate --data_dir YOUR_DATASET_PATH")
    return _cached_thresholds


# ═══════════════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTOR
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_features(gray_float: np.ndarray) -> Dict:
    """Extract 3 core features from a preprocessed (256,256) float image.
    Kept: bright_pct, roi_std, contrast — minimum efficient set.
    Removed: n_blobs, heterogeneity, intensity_dev, edge_density (overlapping signals).
    """
    img_n = gray_float
    H, W  = img_n.shape
    ry1, ry2 = int(H * 0.32), int(H * 0.72)
    rx1, rx2 = int(W * 0.22), int(W * 0.78)
    roi      = img_n[ry1:ry2, rx1:rx2]
    roi_area = roi.shape[0] * roi.shape[1]

    roi_mean = float(roi.mean())
    roi_std  = float(roi.std())

    thresh = roi_mean + 1.75 * roi_std
    def lv(p, k=9):
        mean = cv2.blur(p, (k, k))
        return cv2.blur(p * p, (k, k)) - mean * mean
    var_map = lv(img_n)

    # Feature 1: Bright Pixel Percentage
    # What fraction of the pancreas ROI has abnormally bright pixels
    bright_pct = float((roi > roi_mean + 2.0 * roi_std).sum() / roi_area)

    # Feature 2: ROI Standard Deviation
    # Overall variation in pixel values across pancreas region
    # roi_std already calculated above

    # Feature 3: Lesion Contrast
    # How much brighter the focal spots are vs surrounding tissue
    bright_pixels = roi[roi > thresh]
    lm       = float(bright_pixels.mean()) if len(bright_pixels) > 5 else float(roi_mean)
    contrast = float((lm - roi_mean) / (roi_std + 1e-8)) if roi_std > 0.001 else 0.0

    return {
        "bright_pct": bright_pct,
        "roi_std":    roi_std,
        "contrast":   contrast,
        # internals needed for visualisation and segmentation fallback
        "_roi":   (ry1, ry2, rx1, rx2),
        "_var":   var_map,
        "_img":   img_n,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  SCORING ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

def _score(feat: Dict) -> tuple:
    """Returns (score 0-1, is_tumour bool, confidence 0-1, mode str)
    Uses 3 core features: bright_pct, roi_std, contrast.
    """
    th = _load_thresholds()

    if th:
        # ── Calibrated mode — only use features that exist in feat ────────────
        fs      = th["feature_stats"]
        weights = th["weights"]
        dt      = th["decision_threshold"]
        score   = 0.0
        total_w = 0.0
        for fn, w in weights.items():
            if fn not in feat:
                continue   # skip removed features
            if fn not in fs:
                continue
            p_mean = fs[fn]["positive"]["mean"]
            n_mean = fs[fn]["negative"]["mean"]
            p_std  = fs[fn]["positive"]["std"] + 1e-8
            n_std  = fs[fn]["negative"]["std"] + 1e-8
            val    = feat.get(fn, 0)
            d_pos  = abs(val - p_mean) / p_std
            d_neg  = abs(val - n_mean) / n_std
            score  += w * max(1.0 / (1.0 + d_pos) - 0.5 / (1.0 + d_neg), 0)
            total_w += w
        if total_w > 0:
            score = score / total_w  # renormalise for fewer features
        score = float(np.clip(score, 0, 1))
        return score, score >= dt, round(score, 4), "calibrated"

    else:
        # ── Heuristic fallback ───────────────────────────────────────────────
        # Normal CT:  bp~0.02-0.05, rs~0.14-0.22, co~1.0-1.8
        # Tumour CT:  bp~0.08-0.15, rs~0.25-0.40, co~2.2-4.0
        score = 0.0
        bp = feat.get("bright_pct", 0)
        rs = feat.get("roi_std", 0)
        co = feat.get("contrast", 0)

        # Bright pixel percentage
        if   bp > 0.10: score += 0.40
        elif bp > 0.07: score += 0.20
        elif bp > 0.04: score += 0.05

        # ROI standard deviation
        if   rs > 0.30: score += 0.35
        elif rs > 0.24: score += 0.15
        elif rs > 0.18: score += 0.03

        # Lesion contrast
        if   co > 2.8: score += 0.25
        elif co > 2.2: score += 0.10
        elif co > 1.6: score += 0.02

        # All three must be clearly elevated
        n_hi = sum([bp > 0.07, rs > 0.24, co > 2.2])
        if   n_hi == 0: score *= 0.05
        elif n_hi == 1: score *= 0.25
        elif n_hi == 2: score *= 0.70

        confidence = float(np.clip(score, 0, 1))
        return score, score >= 0.55, round(confidence, 4), "heuristic"


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUALISATION
# ═══════════════════════════════════════════════════════════════════════════════

def _to_rgb(gray: np.ndarray) -> np.ndarray:
    """Convert 256x256 gray to 512x512 RGB for crisp display."""
    if gray.dtype != np.uint8:
        lo, hi = gray.min(), gray.max()
        gray = ((gray - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR)

def _b64(img_rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(
        ".jpg",
        cv2.cvtColor(img_rgb.astype(np.uint8), cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 88],
    )
    return base64.b64encode(buf.tobytes()).decode("utf-8")

def _vis_bbox(gray, bbox_norm, colour, label):
    rgb = _to_rgb(gray)            # always 512x512
    if not bbox_norm or len(bbox_norm) != 4:
        return _b64(rgb)
    h, w = rgb.shape[:2]           # 512, 512
    x1 = max(0, min(w, int(bbox_norm[0] * w)))
    y1 = max(0, min(h, int(bbox_norm[1] * h)))
    x2 = max(0, min(w, int(bbox_norm[2] * w)))
    y2 = max(0, min(h, int(bbox_norm[3] * h)))
    if x2 <= x1 or y2 <= y1:
        return _b64(rgb)
    cv2.rectangle(rgb, (x1, y1), (x2, y2), colour, 3)
    (tw, th2), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    lbl_y = max(y1, th2 + 12)
    cv2.rectangle(rgb, (x1, lbl_y - th2 - 10), (x1 + tw + 6, lbl_y), colour, -1)
    cv2.putText(rgb, label, (x1 + 3, lbl_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return _b64(rgb)


def _vis_seg(gray, mask_256, colour, alpha=0.45):
    """Draw real segmentation overlay from mask_256; never invent a synthetic ellipse."""
    rgb = _to_rgb(gray)            # 512x512
    if mask_256 is None:
        return _b64(rgb)
    H, W = rgb.shape[:2]

    mask_r = cv2.resize(mask_256, (W, H), interpolation=cv2.INTER_NEAREST)
    binary = (mask_r > 127).astype(np.uint8)
    if binary.sum() == 0:
        return _b64(rgb)

    overlay = rgb.copy()
    overlay[binary == 1] = np.array(colour, dtype=np.uint8)
    blended = cv2.addWeighted(rgb, 1 - alpha, overlay, alpha, 0)
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(blended, cnts, -1, colour, 3)
    return _b64(blended)


def _extract_valid_segmentation(
    nnunet_mask: Optional[np.ndarray],
    nnunet_probs: Optional[np.ndarray],
    roi_bounds: tuple[int, int, int, int],
    is_tumour: bool,
    max_roi_coverage: float = 0.08,
    min_mean_prob: float = 0.60,
) -> tuple[Optional[np.ndarray], int, float, float, bool, str]:
    """Restrict real nnU-Net mask to pancreas ROI and largest connected component with plausibility checks."""
    if nnunet_mask is None:
        return None, 0, 0.0, 0.0, False, "model_unavailable"
    if not is_tumour:
        return None, 0, 0.0, 0.0, False, "no_tumour_predicted"

    ry1, ry2, rx1, rx2 = roi_bounds
    roi_area = max(0, ry2 - ry1) * max(0, rx2 - rx1)
    if roi_area <= 0:
        return None, 0, 0.0, 0.0, False, "empty_roi_mask"

    roi_mask = np.zeros((256, 256), dtype=np.uint8)
    roi_mask[ry1:ry2, rx1:rx2] = (nnunet_mask[ry1:ry2, rx1:rx2] > 127).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(roi_mask, connectivity=8)
    if num_labels <= 1:
        return None, 0, 0.0, 0.0, False, "empty_roi_mask"

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    lcc = labels == largest_label
    tumour_px = int(lcc.sum())
    if tumour_px <= 0:
        return None, 0, 0.0, 0.0, False, "empty_roi_mask"

    roi_fraction = tumour_px / roi_area
    if roi_fraction > max_roi_coverage:
        return None, 0, 0.0, 0.0, False, f"exceeds_8pct_roi ({roi_fraction * 100:.2f}%)"

    if nnunet_probs is not None:
        mean_prob = float(nnunet_probs[lcc].mean())
        if mean_prob < min_mean_prob:
            return None, 0, 0.0, 0.0, False, f"low_mean_prob ({mean_prob:.3f})"

    seg_mask = np.zeros((256, 256), dtype=np.uint8)
    seg_mask[lcc] = 255
    area_mm2 = round(tumour_px * 0.49, 2)
    coverage = min(round((tumour_px / roi_area) * 100, 2), 100.0)
    return seg_mask, tumour_px, area_mm2, coverage, True, "ok"

def _vis_heatmap(img_n, var_map):
    """Side-by-side heatmap — output is 512x512 square to match other panels."""
    g8      = (img_n * 255).astype(np.uint8)
    ct      = cv2.cvtColor(g8, cv2.COLOR_GRAY2BGR)
    vm      = var_map.copy().astype(np.float32)
    vm      = (vm - vm.min()) / (vm.max() - vm.min() + 1e-8)
    vm8     = (vm * 255).astype(np.uint8)
    jet     = cv2.applyColorMap(vm8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(ct, 0.45, jet, 0.55, 0)
    # Each sub-panel = 253x470 → stacked = 512x470 → pad to 512x512
    W2 = 253; H2 = 470
    ct_s  = cv2.resize(ct,      (W2, H2), interpolation=cv2.INTER_LINEAR)
    ov_s  = cv2.resize(overlay, (W2, H2), interpolation=cv2.INTER_LINEAR)
    TH = 22
    def panel(img, title):
        p = np.zeros((img.shape[0]+TH, img.shape[1], 3), dtype=np.uint8)
        p[TH:,:] = img
        cv2.putText(p, title, (6,16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (190,190,210), 1, cv2.LINE_AA)
        return p
    left     = panel(ct_s,  "Processed CT")
    right    = panel(ov_s,  "Heterogeneity Heatmap")
    div      = np.zeros((left.shape[0], 6, 3), dtype=np.uint8)
    combined = np.hstack([left, div, right])   # 512 x (492+22) = 512x514
    # Crop/pad to exactly 512x512
    combined = cv2.resize(combined, (512, 512), interpolation=cv2.INTER_LINEAR)

    # Pad to square (make height = width/2 * aspect so it fills panel)
    # Target: same aspect ratio as other panels which are ~square
    # Other panels show 256×256 image in a ~350×350 display box
    # Make heatmap 404×220 which has similar aspect to 256×256 when width:100%
    ok, buf = cv2.imencode(".jpg", combined, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(buf.tobytes()).decode("utf-8")


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN PREDICT FUNCTION
# ═══════════════════════════════════════════════════════════════════════════════

def predict(file_bytes: bytes, filename: str, progress_callback=None) -> Dict:
    t0 = time.perf_counter()
    timings = {}

    def report_progress(stage: str, status: str = "started", duration: float | None = None) -> None:
        if progress_callback:
            try:
                progress_callback(stage, status, duration)
            except Exception as exc:
                logger.debug("Progress callback failed for %s: %s", stage, exc)

    def record_timing(stage: str, stage_started: float) -> None:
        duration = time.perf_counter() - stage_started
        timings[stage] = round(duration, 4)
        logger.info("PERF stage=%s duration_s=%.4f", stage, duration)
        report_progress(stage, "completed", timings[stage])

    # ── Load image ────────────────────────────────────────────────────────────
    report_progress("File Loading")
    load_started = time.perf_counter()
    ext = Path(filename).suffix.lower()
    if ext == ".dcm":
        report_progress("DICOM Parsing")
        parse_started = time.perf_counter()
        try:
            import pydicom, io as _io
            ds = pydicom.dcmread(_io.BytesIO(file_bytes), defer_size="1 MB")
            frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
            if frames > 1:
                try:
                    from pydicom.pixels import pixel_array
                    raw = pixel_array(_io.BytesIO(file_bytes), index=frames // 2).astype(np.float32)
                except (ImportError, TypeError):
                    pixels = ds.pixel_array
                    raw = pixels[frames // 2].astype(np.float32)
            else:
                raw = ds.pixel_array.astype(np.float32)
            s   = float(getattr(ds,"RescaleSlope",1))
            i   = float(getattr(ds,"RescaleIntercept",0))
            raw = np.clip(raw*s+i,-200,250)
            gray = ((raw+200)/450*255).astype(np.uint8)
        except Exception as e:
            raise ValueError(f"DICOM load failed: {e}")
        record_timing("DICOM Parsing", parse_started)
    elif ext in (".nii",".gz"):
        report_progress("NIfTI Parsing")
        parse_started = time.perf_counter()
        tmp_path = None
        try:
            import nibabel as nib
            suffix = ".nii.gz" if filename.lower().endswith(".nii.gz") else ".nii"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name
            nii = nib.load(tmp_path, mmap=True)
            if len(nii.shape) >= 3:
                data = np.asarray(nii.dataobj[:, :, nii.shape[2] // 2], dtype=np.float32)
            else:
                data = np.asarray(nii.dataobj, dtype=np.float32)
            data = (data-data.min())/(data.max()-data.min()+1e-8)*255
            gray = data.astype(np.uint8)
        except Exception as e:
            raise ValueError(f"NIfTI load failed: {e}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)
        record_timing("NIfTI Parsing", parse_started)
    else:
        arr  = np.frombuffer(file_bytes, dtype=np.uint8)
        gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("Cannot decode image")
    record_timing("File Loading", load_started)

    # ── Preprocess ────────────────────────────────────────────────────────────
    report_progress("Image Preprocessing")
    preprocess_started = time.perf_counter()
    img = cv2.resize(gray.astype(np.float32), (256, 256), interpolation=cv2.INTER_LINEAR)
    valid = img[img>10]
    if len(valid)<100: raise ValueError("Image appears mostly black")
    p2,p98 = np.percentile(valid,[2,98])
    img_n = np.clip(img, p2, p98)
    img_n = ((img_n - p2) / (p98 - p2 + 1e-8)).astype(np.float32, copy=False)
    record_timing("Image Preprocessing", preprocess_started)

    # ── Features ──────────────────────────────────────────────────────────────
    report_progress("Feature Analysis")
    feature_started = time.perf_counter()
    feat = _extract_features(img_n)
    ry1,ry2,rx1,rx2 = feat["_roi"]
    var_map  = feat["_var"]
    record_timing("Feature Analysis", feature_started)

    # ── Score — All 3 Models + Feature Engine ────────────────────────────────
    report_progress("Feature Scoring")
    score_started = time.perf_counter()
    feature_score, feat_is_tumour, feat_confidence, feat_mode = _score(feat)
    record_timing("Feature Scoring", score_started)

    tensor_started = time.perf_counter()
    classifier_input = _prepare_classifier_tensor(img_n) if _cached_cnn_model is not None or _cached_swin_model is not None else None
    record_timing("Model Input Preparation", tensor_started)

    report_progress("CNN Classification")
    model_started = time.perf_counter()
    cnn_prob = _cnn_predict(img_n, classifier_input)
    record_timing("CNN Classification", model_started)
    report_progress("Swin Transformer Localisation")
    model_started = time.perf_counter()
    swin_bbox = _swin_predict_bbox(img_n, classifier_input)
    record_timing("Swin Transformer Localisation", model_started)
    report_progress("nnU-Net Segmentation")
    model_started = time.perf_counter()
    if _nnunet_predict_mask is _ORIG_NNUNET_PREDICT_MASK:
        nnunet_mask, nnunet_probs = _nnunet_predict_with_probs(img_n)
    else:
        nnunet_mask = _nnunet_predict_mask(img_n)
        nnunet_probs = _nnunet_predict_proba(img_n) if _nnunet_predict_proba is not _ORIG_NNUNET_PREDICT_PROBA else None
    record_timing("nnU-Net Segmentation", model_started)

    # ── Decision: weighted combination of available models ────────────────────
    active_models = []
    weighted_score = 0.0
    total_weight   = 0.0

    if cnn_prob is not None:
        weighted_score += 0.65 * cnn_prob
        total_weight   += 0.65
        active_models.append(f'ResNet={cnn_prob*100:.0f}%')

    # Swin is used for localisation only — NOT for tumour/normal decision
    # Bbox area is not a reliable tumour indicator so excluded from scoring
    if swin_bbox is not None:
        x1,y1,x2,y2 = swin_bbox
        bbox_area = (x2-x1)*(y2-y1)
        active_models.append(f'Swin=box({bbox_area*100:.0f}%area)')

    if nnunet_mask is not None:
        mask_ratio = float((nnunet_mask > 127).sum()) / (256*256)
        # Only count nnU-Net if it predicts a COMPACT localised region (0.5%-6%)
        # If too small (<0.5%) = noise. If too large (>6%) = whole-organ, not tumour.
        if 0.005 <= mask_ratio <= 0.06:
            nnunet_conf = float(np.clip((mask_ratio - 0.005) / 0.055, 0, 1))
            weighted_score += 0.20 * nnunet_conf
            total_weight   += 0.20
            active_models.append(f'nnUNet={mask_ratio*100:.1f}%px(valid)')
        else:
            active_models.append(f'nnUNet={mask_ratio*100:.1f}%px(ignored)')

    # Feature engine always contributes
    weighted_score += 0.15 * feature_score
    total_weight   += 0.15
    active_models.append(f'FE={feature_score*100:.0f}%')

    # Normalise by actual total weight
    if total_weight > 0:
        combined_score = weighted_score / total_weight
    else:
        combined_score = feature_score

    th = _load_thresholds()
    if cnn_prob is not None:
        # CNN is available — use it as primary decision maker
        # CNN alone: threshold 0.60 (conservative to avoid false positives)
        # With calibrated thresholds: use calibrated value × 0.8
        if th:
            decision_threshold = th['decision_threshold'] * 0.80
        else:
            decision_threshold = 0.60
        mode = 'models: ' + ' | '.join(active_models)
        is_tumour  = combined_score >= decision_threshold
        confidence = combined_score
        score      = combined_score
    else:
        # No CNN available — feature engine only (very conservative)
        score, is_tumour, confidence, mode = feature_score, feat_is_tumour, feat_confidence, feat_mode

    score      = float(np.clip(score, 0, 1))
    confidence = float(np.clip(confidence, 0, 1))

    logger.info(f'Pipeline: {" | ".join(active_models)} → {score:.3f}')

    # ── Pancreas ROI extraction, real nnU-Net mask & Swin localisation ────────
    report_progress("ROI Extraction")
    roi_started = time.perf_counter()
    seg_mask, tumour_px, area_mm2, coverage, segmentation_available, seg_reason = _extract_valid_segmentation(
        nnunet_mask=nnunet_mask,
        nnunet_probs=nnunet_probs,
        roi_bounds=(ry1, ry2, rx1, rx2),
        is_tumour=is_tumour,
    )

    bbox = None
    if isinstance(swin_bbox, (list, tuple)) and len(swin_bbox) == 4:
        try:
            bx1, by1, bx2, by2 = [max(0.0, min(1.0, float(v))) for v in swin_bbox]
            if bx2 > bx1 and by2 > by1:
                bbox = [round(bx1, 3), round(by1, 3), round(bx2, 3), round(by2, 3)]
        except (TypeError, ValueError):
            bbox = None
    record_timing("ROI Extraction", roi_started)

    prediction = "Tumour Present" if is_tumour else "No Tumour Detected"
    colour     = (230,57,70) if is_tumour else (46,196,182)

    # ── Visuals — real masks and real Swin box only ───────────────────────────
    img256 = np.clip(img, 0, 255).astype(np.uint8, copy=False)
    orig_rgb = _to_rgb(img256)
    lbl      = f"{'Tumour' if is_tumour else 'ROI'} ({confidence*100:.1f}%)"

    pub_feat = {k: v for k, v in feat.items() if not k.startswith("_")}

    visual_started = time.perf_counter()
    original_b64 = _b64(orig_rgb)
    bbox_b64 = _vis_bbox(img256, bbox, colour, lbl)
    seg_b64 = _vis_seg(img256, seg_mask, colour)
    heatmap_b64 = _vis_heatmap(img_n, var_map)
    record_timing("Visualization Generation", visual_started)
    elapsed = round(time.perf_counter() - t0, 4)
    timings["Total Inference"] = elapsed
    logger.info("PERF stage=Total Inference duration_s=%.4f", elapsed)
    slowest = sorted(
        ((stage, duration) for stage, duration in timings.items() if stage != "Total Inference"),
        key=lambda item: item[1],
        reverse=True,
    )[:5]
    function_names = {
        "File Loading": "predict.load_input",
        "Image Preprocessing": "predict.preprocess_image",
        "Feature Analysis": "_extract_features",
        "Feature Scoring": "_score",
        "CNN Classification": "_cnn_predict",
        "Swin Transformer Localisation": "_swin_predict_bbox",
        "nnU-Net Segmentation": "_nnunet_predict_mask",
        "ROI Extraction": "predict.extract_roi",
        "Visualization Generation": "predict.render_visualizations",
    }
    slowest_functions = [(function_names.get(stage, stage), duration) for stage, duration in slowest]
    logger.info("PERF summary total_s=%.4f slowest_functions=%s", elapsed, slowest_functions)
    return {
        "prediction":             prediction,
        "confidence":             confidence,
        "confidence_pct":         round(confidence*100,1),
        "is_tumour":              is_tumour,
        "mode":                   mode,
        "tumour_pixels":          tumour_px,
        "area_mm2":               area_mm2,
        "coverage_pct":           coverage,
        "segmentation_available": segmentation_available,
        "segmentation_reason":    seg_reason,
        "bbox":                   bbox,
        "elapsed_s":              elapsed,
        "features":               pub_feat,
        "original_b64":           original_b64,
        "bbox_b64":               bbox_b64,
        "seg_b64":                seg_b64,
        "heatmap_b64":            heatmap_b64,
        "timings":                timings,
    }


def predict_from_path(image_path: str) -> Dict:
    with open(image_path,"rb") as f:
        return predict(f.read(), os.path.basename(image_path))


# Legacy wrapper
class PancreaticPipeline:
    def __init__(self,*a,**kw):
        default_out = os.getenv("RESULTS_DIR", str(BACKEND_ROOT / "results"))
        self.output_dir=Path(kw.get("output_dir", default_out))
        self.output_dir.mkdir(parents=True,exist_ok=True)
    def predict(self,image_path,filename=None):
        r=predict_from_path(image_path)
        r["has_tumour"]=r["is_tumour"]; r["confidence"]=r["confidence_pct"]
        r["overlay_path"]=""; r["figure_path"]=""
        return r