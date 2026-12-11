"""
Train nnU-Net Style Segmenter for Pixel-Level Tumour Segmentation
=================================================================
Since we have no pixel-level mask labels in our main dataset, we use
SELF-SUPERVISED segmentation — generating pseudo masks from:
  1. ResNet-18 CAM (class activation maps) for tumour regions
  2. Otsu thresholding + morphology for tissue boundaries

Run from project root:
    python pancreatic_tumor_detection/train_nnunet.py
"""

import os, sys, json, logging, random, time
import numpy as np
import cv2
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT        = Path(__file__).parent
DATASET_DIR = ROOT / "datasets" / "DATASET"
MODELS_DIR  = ROOT / "datasets" / "trained_models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CNN_MODEL_PATH   = MODELS_DIR / "resnet18_classifier.pth"
NNUNET_MODEL_PATH = MODELS_DIR / "nnunet_segmenter.pth"
METRICS_PATH     = MODELS_DIR / "nnunet_metrics.json"

SUPPORTED = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}

CONFIG = {
    "img_size":      256,   # nnU-Net works at 256x256
    "batch_size":    4,
    "epochs":        15,
    "lr":            0.0003,
    "max_images":    150,   # total images (pos only — we need tumour masks)
    "val_split":     0.2,
    "patience":      4,
    "num_workers":   0,
    "seed":          42,
}

POS_NAMES    = {"pancreatic_tumor","pancreatic_tumour","tumor","tumour",
                "positive","pos","cancer","malignant"}
MASK_FOLDERS = {"masks","mask","labels","label","seg","segmentation","gt"}


# ── Pseudo mask generator ─────────────────────────────────────────────────────
def generate_pseudo_mask(img_path, resnet_model, img_size=256):
    """
    Generate pixel-level pseudo mask for a tumour image using:
    1. ResNet CAM → finds approximate tumour region
    2. Adaptive thresholding → refines to actual tissue boundaries
    3. Morphological operations → clean up the mask
    """
    import torch

    # Load raw image (before normalisation) for thresholding
    raw = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError(f"Cannot load {img_path}")
    raw = cv2.resize(raw, (img_size, img_size))

    # Soft tissue windowing
    valid = raw[raw > 10]
    if len(valid) > 100:
        p2, p98 = np.percentile(valid, [2, 98])
        norm = np.clip(raw.astype(np.float32), p2, p98)
        norm = ((norm - p2) / (p98 - p2 + 1e-8) * 255).astype(np.uint8)
    else:
        norm = raw.copy()

    # ── Step 1: Get ResNet CAM to find tumour region ──────────────────────────
    img_3ch = np.stack([norm/255.0, norm/255.0, norm/255.0], axis=0).astype(np.float32)
    mean = np.array([0.485,0.456,0.406]).reshape(3,1,1)
    std  = np.array([0.229,0.224,0.225]).reshape(3,1,1)
    img_3ch = (img_3ch - mean) / std
    # Resize to 224 for ResNet
    img_224 = np.stack([cv2.resize(img_3ch[i], (224,224)) for i in range(3)], axis=0)
    tensor  = torch.tensor(img_224).unsqueeze(0).float()

    features = {}
    def hook_fn(m, i, o): features['feat'] = o.detach()
    hook = resnet_model.layer4.register_forward_hook(hook_fn)
    with torch.no_grad():
        resnet_model(tensor)
    hook.remove()

    # Build CAM
    if 'feat' in features:
        feat_map = features['feat'].squeeze(0).mean(dim=0).numpy()
        cam = (feat_map - feat_map.min()) / (feat_map.max() - feat_map.min() + 1e-8)
        cam_resized = cv2.resize(cam, (img_size, img_size))
    else:
        # Fallback: use pancreas ROI as cam
        cam_resized = np.zeros((img_size, img_size), dtype=np.float32)
        ry1,ry2 = int(img_size*0.32), int(img_size*0.72)
        rx1,rx2 = int(img_size*0.22), int(img_size*0.78)
        cam_resized[ry1:ry2, rx1:rx2] = 0.8

    # ── Step 2: Combine CAM with intensity thresholding ───────────────────────
    # Only look inside the CAM-highlighted region
    cam_binary = (cam_resized > 0.35).astype(np.uint8)

    # Apply adaptive threshold to find bright focal regions
    blur = cv2.GaussianBlur(norm, (5,5), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Combine: must be bright AND in CAM region
    combined = cv2.bitwise_and(otsu, otsu, mask=cam_binary)

    # ── Step 3: Morphological cleanup ────────────────────────────────────────
    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned,  cv2.MORPH_OPEN,  kernel)

    # Keep only the largest connected component
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned)
    if n_labels > 1:
        sizes = stats[1:, cv2.CC_STAT_AREA]
        largest = np.argmax(sizes) + 1
        cleaned = (labels == largest).astype(np.uint8) * 255
    else:
        cleaned = combined  # fallback

    # If mask is too small (<1% of image) or too large (>60%), use CAM-based mask
    mask_ratio = cleaned.sum() / 255 / (img_size * img_size)
    if mask_ratio < 0.01 or mask_ratio > 0.60:
        # Use dilated CAM region as fallback mask
        cam_mask = (cam_resized > 0.5).astype(np.uint8) * 255
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15,15))
        cleaned = cv2.dilate(cam_mask, k2)

    return cleaned.astype(np.uint8), norm


def load_image_for_seg(path, img_size):
    """Load and normalise image for nnU-Net input (single channel)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot load {path}")
    valid = img[img > 10]
    if len(valid) > 100:
        p2, p98 = np.percentile(valid, [2, 98])
        img = np.clip(img.astype(np.float32), p2, p98)
        img = (img - p2) / (p98 - p2 + 1e-8)
    else:
        img = img.astype(np.float32) / 255.0
    img = cv2.resize(img, (img_size, img_size))
    return img.astype(np.float32)


# ── Build nnU-Net ─────────────────────────────────────────────────────────────
def build_nnunet():
    """Import and instantiate the existing nnU-Net architecture."""
    sys.path.insert(0, str(ROOT))
    try:
        from models.nnunet_segmenter import NNUNet
        model = NNUNet(in_channels=1)
        total = sum(p.numel() for p in model.parameters())
        logger.info(f"✅ nnU-Net loaded | Parameters: {total:,}")
        return model
    except Exception as e:
        logger.error(f"❌ Could not load nnU-Net: {e}")
        sys.exit(1)


# ── Dice + BCE Combined Loss ──────────────────────────────────────────────────
def combined_loss(pred, target, bce_w=0.5, dice_w=0.5):
    import torch
    import torch.nn.functional as F
    # BCE
    bce = F.binary_cross_entropy(pred, target.float())
    # Dice
    pred_f = pred.reshape(-1); tgt_f = target.float().reshape(-1)
    inter = (pred_f * tgt_f).sum()
    dice = 1 - (2*inter + 1) / (pred_f.sum() + tgt_f.sum() + 1)
    return bce_w*bce + dice_w*dice

def dice_score(pred, target, threshold=0.5):
    import torch
    pred_b = (pred > threshold).float()
    inter  = (pred_b * target.float()).sum()
    return (2*inter / (pred_b.sum() + target.float().sum() + 1e-6)).item()


# ── Scan positives ────────────────────────────────────────────────────────────
def scan_pos_files(data_dir):
    pos_files = []
    seen = set()
    for d in sorted(data_dir.rglob("*")):
        if not d.is_dir(): continue
        if d.name.lower() in MASK_FOLDERS: continue
        if any(p.lower() in MASK_FOLDERS for p in d.parts): continue
        if d.name.lower() in POS_NAMES and str(d) not in seen:
            seen.add(str(d))
            files = [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED]
            pos_files.extend(files)
            logger.info(f"  ✅ POSITIVE: '{d.relative_to(data_dir)}' → {len(files)} images")
    return pos_files


# ── Main training ─────────────────────────────────────────────────────────────
def train():
    try:
        import torch
    except ImportError:
        logger.error("❌ PyTorch not installed! Run: pip install torch torchvision")
        sys.exit(1)

    if not CNN_MODEL_PATH.exists():
        logger.error("❌ ResNet-18 model not found! Train it first:")
        logger.error("   python pancreatic_tumor_detection/train_models.py")
        sys.exit(1)

    torch.manual_seed(CONFIG["seed"])
    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])

    # ── Load ResNet for pseudo mask generation ────────────────────────────────
    from torchvision import models
    import torch.nn as nn
    resnet = models.resnet18(weights=None)
    resnet.fc = nn.Sequential(
        nn.Dropout(0.4), nn.Linear(512,128),
        nn.ReLU(), nn.Dropout(0.3), nn.Linear(128,1), nn.Sigmoid()
    )
    ckpt = torch.load(CNN_MODEL_PATH, map_location="cpu")
    resnet.load_state_dict(ckpt["model_state"])
    resnet.eval()
    logger.info("✅ Loaded ResNet-18 for pseudo mask generation")

    # ── Scan dataset ──────────────────────────────────────────────────────────
    logger.info(f"\n{'='*55}\nSCANNING POSITIVE IMAGES\n{'='*55}\n")
    pos_files = scan_pos_files(DATASET_DIR)

    if not pos_files:
        logger.error("❌ No positive images found!")
        sys.exit(1)

    n = min(len(pos_files), CONFIG["max_images"])
    pos_files = random.sample(pos_files, n)
    logger.info(f"\nGenerating pseudo segmentation masks for {n} images...")

    # ── Generate pseudo masks ─────────────────────────────────────────────────
    samples = []  # (img_array, mask_array)
    for i, path in enumerate(pos_files):
        try:
            mask, _ = generate_pseudo_mask(path, resnet, CONFIG["img_size"])
            img_arr = load_image_for_seg(path, CONFIG["img_size"])
            samples.append((img_arr, mask))
            if (i+1) % 30 == 0:
                logger.info(f"  Processed {i+1}/{n} images...")
        except Exception as e:
            logger.warning(f"  Skipping {path.name}: {e}")

    logger.info(f"✅ Generated {len(samples)} pseudo masks")

    if len(samples) < 10:
        logger.error("Too few samples. Exiting.")
        sys.exit(1)

    # ── PyTorch Dataset ───────────────────────────────────────────────────────
    from torch.utils.data import Dataset, DataLoader

    class SegDataset(Dataset):
        def __init__(self, samples, augment=False):
            self.samples = samples
            self.augment = augment

        def __len__(self): return len(self.samples)

        def __getitem__(self, idx):
            import torch
            img, mask = self.samples[idx]
            img  = img.copy()
            mask = mask.copy().astype(np.float32) / 255.0

            if self.augment:
                if random.random() > 0.5:
                    img  = np.fliplr(img).copy()
                    mask = np.fliplr(mask).copy()
                if random.random() > 0.5:
                    img  = np.flipud(img).copy()
                    mask = np.flipud(mask).copy()
                if random.random() > 0.5:
                    factor = random.uniform(0.85, 1.15)
                    img = np.clip(img * factor, 0, 1)

            img_t  = torch.tensor(img.copy()).unsqueeze(0).float()   # (1,H,W)
            mask_t = torch.tensor(mask.copy()).unsqueeze(0).float()  # (1,H,W)
            return img_t, mask_t

    random.shuffle(samples)
    val_n   = max(1, int(len(samples) * CONFIG["val_split"]))
    train_s = samples[val_n:]
    val_s   = samples[:val_n]

    train_ds = SegDataset(train_s, augment=True)
    val_ds   = SegDataset(val_s,   augment=False)

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)

    logger.info(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    # ── Build model ───────────────────────────────────────────────────────────
    model = build_nnunet()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"], weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    logger.info(f"\n{'='*55}\nSTARTING nnU-Net TRAINING\n{'='*55}")
    logger.info(f"Epochs: {CONFIG['epochs']} | Batch: {CONFIG['batch_size']}")
    logger.info(f"Estimated time: 20-35 minutes on CPU\n")

    best_dice      = 0.0
    patience_count = 0
    history        = []

    for epoch in range(1, CONFIG["epochs"] + 1):
        t0 = time.time()

        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        train_loss, train_dice = 0.0, 0.0

        for batch_idx, (imgs, masks) in enumerate(train_loader):
            optimizer.zero_grad()
            output = model(imgs)

            # Model returns (out, ds1, ds2) during training
            if isinstance(output, tuple):
                pred = output[0]
                ds1  = output[1] if len(output) > 1 else None
                ds2  = output[2] if len(output) > 2 else None
            else:
                pred = output
                ds1  = None
                ds2  = None

            loss = combined_loss(pred, masks)
            if ds1 is not None and hasattr(ds1, 'shape'):
                loss += 0.4 * combined_loss(ds1, torch.nn.functional.interpolate(masks, size=ds1.shape[2:]))
            if ds2 is not None and hasattr(ds2, 'shape'):
                loss += 0.2 * combined_loss(ds2, torch.nn.functional.interpolate(masks, size=ds2.shape[2:]))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            train_dice += dice_score(pred.detach(), masks)

            if (batch_idx+1) % 5 == 0:
                logger.info(f"  Epoch {epoch} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}")

        avg_train_loss = train_loss / len(train_loader)
        avg_train_dice = train_dice / len(train_loader)

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        val_loss, val_dice = 0.0, 0.0

        with torch.no_grad():
            for imgs, masks in val_loader:
                pred = model(imgs)
                if isinstance(pred, tuple): pred = pred[0]
                val_loss += combined_loss(pred, masks).item()
                val_dice += dice_score(pred, masks)

        avg_val_loss = val_loss / len(val_loader) if val_loader else 0
        avg_val_dice = val_dice / len(val_loader) if val_loader else 0

        scheduler.step(avg_val_dice)
        elapsed = time.time() - t0

        logger.info(
            f"\nEpoch {epoch}/{CONFIG['epochs']} ({elapsed:.0f}s)\n"
            f"  Train Loss: {avg_train_loss:.4f} | Train Dice: {avg_train_dice:.3f}\n"
            f"  Val   Loss: {avg_val_loss:.4f} | Val   Dice: {avg_val_dice:.3f}\n"
        )

        history.append({"epoch":epoch,"train_dice":round(avg_train_dice,4),
                        "val_dice":round(avg_val_dice,4),"val_loss":round(avg_val_loss,4)})

        if avg_val_dice > best_dice:
            best_dice      = avg_val_dice
            patience_count = 0
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_dice":    avg_val_dice,
                "config":      CONFIG,
            }, NNUNET_MODEL_PATH)
            logger.info(f"  ✅ Best model saved (Dice={avg_val_dice:.3f})")
        else:
            patience_count += 1
            logger.info(f"  No improvement ({patience_count}/{CONFIG['patience']})")

        if patience_count >= CONFIG["patience"]:
            logger.info(f"\n⏹  Early stopping at epoch {epoch}")
            break

    best = max(history, key=lambda x: x["val_dice"])
    metrics = {"model":"nnU-Net Segmenter","best_epoch":best["epoch"],
               "best_val_dice":best["val_dice"],"history":history,"config":CONFIG}
    with open(METRICS_PATH,"w") as f: json.dump(metrics,f,indent=2)

    logger.info(f"\n{'='*55}")
    logger.info(f"nnU-NET TRAINING COMPLETE")
    logger.info(f"  Best Val Dice: {best_dice:.3f} ({best_dice*100:.1f}%)")
    logger.info(f"  Model saved  : {NNUNET_MODEL_PATH}")
    logger.info(f"\nAll 3 models now trained! Restart the web app:")
    logger.info(f"  python -m pancreatic_tumor_detection.webapp.app")


if __name__ == "__main__":
    train()
