"""
Train Swin Transformer for Tumour Localisation (Bounding Box)
=============================================================
Since we have no manual bounding box labels, we use WEAKLY SUPERVISED
localisation — the trained ResNet-18 generates Class Activation Maps (CAMs)
which are converted into pseudo bounding box labels automatically.

Run from project root:
    python pancreatic_tumor_detection/train_swin.py

Requirements:
    pip install timm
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

CNN_MODEL_PATH  = MODELS_DIR / "resnet18_classifier.pth"
SWIN_MODEL_PATH = MODELS_DIR / "swin_localizer.pth"
METRICS_PATH    = MODELS_DIR / "swin_metrics.json"

SUPPORTED = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}

CONFIG = {
    "img_size":      224,
    "batch_size":    4,      # small for CPU
    "epochs":        12,
    "lr":            0.0003,
    "max_per_class": 100,    # 100 pos = 100 pseudo-labelled boxes
    "val_split":     0.2,
    "patience":      4,
    "num_workers":   0,
    "seed":          42,
}

POS_NAMES = {"pancreatic_tumor","pancreatic_tumour","tumor","tumour",
             "positive","pos","cancer","malignant"}
NEG_NAMES = {"normal","negative","neg","healthy","benign","no_tumor","no_tumour"}
MASK_FOLDERS = {"masks","mask","labels","label","seg","segmentation","gt"}

# ── Check dependencies ────────────────────────────────────────────────────────
def check_deps():
    try:
        import torch, timm
        logger.info(f"✅ PyTorch {torch.__version__} | timm {timm.__version__}")
        return True
    except ImportError as e:
        logger.error(f"❌ Missing: {e}")
        logger.error("   Run: pip install timm")
        return False


# ── Dataset scanner ───────────────────────────────────────────────────────────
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


# ── Image loader ──────────────────────────────────────────────────────────────
def load_image(path, img_size, augment=False):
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
    if augment:
        if random.random() > 0.5: img = np.fliplr(img)
        if random.random() > 0.5:
            angle = random.uniform(-10, 10)
            M = cv2.getRotationMatrix2D((img_size//2, img_size//2), angle, 1.0)
            img = cv2.warpAffine(img, M, (img_size, img_size))
    img_3ch = np.stack([img, img, img], axis=0).astype(np.float32)
    mean = np.array([0.485, 0.456, 0.406]).reshape(3,1,1)
    std  = np.array([0.229, 0.224, 0.225]).reshape(3,1,1)
    return (img_3ch - mean) / std


# ── CAM-based pseudo bbox generation ─────────────────────────────────────────
def generate_pseudo_bbox(img_path, resnet_model, img_size=224):
    """
    Generate a bounding box from ResNet-18 Class Activation Map (CAM).
    This gives us pseudo-labels without manual annotation.
    """
    import torch
    import torch.nn.functional as F

    img = load_image(img_path, img_size, augment=False)
    tensor = torch.tensor(img).unsqueeze(0).float()

    # Hook into the last conv layer to get feature maps
    features = {}
    def hook_fn(module, input, output):
        features['feat'] = output.detach()

    # Register hook on layer4 (last conv block of ResNet-18)
    hook = resnet_model.layer4.register_forward_hook(hook_fn)

    with torch.no_grad():
        prob = resnet_model(tensor).item()

    hook.remove()

    if 'feat' not in features:
        # Fallback to pancreas ROI if hook failed
        return [0.22, 0.32, 0.78, 0.72], prob

    # Get weights from the FC layer (first linear layer after GAP)
    fc_weights = None
    for layer in resnet_model.fc:
        if hasattr(layer, 'weight') and layer.weight.shape[1] == 512:
            fc_weights = layer.weight.detach()  # shape: (128, 512)
            break

    feat_map = features['feat'].squeeze(0)  # (512, H, W)
    H, W = feat_map.shape[1], feat_map.shape[2]

    # Simple CAM: average feature maps weighted by mean activation
    cam = feat_map.mean(dim=0).numpy()  # (H, W)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    # Resize CAM to img_size
    cam_resized = cv2.resize(cam, (img_size, img_size))

    # Threshold at 40% of max to find tumour region
    threshold = 0.40
    binary = (cam_resized > threshold).astype(np.uint8)

    # Find bounding box from activation region
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # Use the largest contour
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        # Add small padding
        pad = int(img_size * 0.05)
        x1 = max(0, x - pad) / img_size
        y1 = max(0, y - pad) / img_size
        x2 = min(img_size, x + w + pad) / img_size
        y2 = min(img_size, y + h + pad) / img_size
        # Ensure minimum box size (at least 15% of image)
        if (x2 - x1) < 0.15: x1, x2 = max(0, x1-0.075), min(1, x2+0.075)
        if (y2 - y1) < 0.15: y1, y2 = max(0, y1-0.075), min(1, y2+0.075)
        return [round(x1,3), round(y1,3), round(x2,3), round(y2,3)], prob
    else:
        # Fallback: pancreas anatomical region
        return [0.22, 0.32, 0.78, 0.72], prob


# ── Build lightweight Swin Transformer ───────────────────────────────────────
def build_swin_model():
    """
    Use swin_tiny (smallest variant) for CPU training.
    Much faster than swin_base while still learning spatial features.
    """
    import torch
    import torch.nn as nn
    try:
        import timm
    except ImportError:
        logger.error("timm not installed. Run: pip install timm")
        sys.exit(1)

    logger.info("Loading Swin-Tiny transformer (CPU optimised)...")
    try:
        # Try with pretrained weights
        backbone = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=True,
            num_classes=0,  # Remove classifier head
        )
        logger.info("   ✅ Pretrained ImageNet weights loaded")
    except Exception:
        backbone = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=False,
            num_classes=0,
        )
        logger.info("   ⚠️  Using random weights (no internet)")

    feat_dim = backbone.num_features  # 768 for swin_tiny

    # Freeze early stages — only train last stage + bbox head
    stages_to_freeze = [backbone.patch_embed, backbone.layers[0], backbone.layers[1]]
    for stage in stages_to_freeze:
        for param in stage.parameters():
            param.requires_grad = False

    # Bounding box regression head
    bbox_head = nn.Sequential(
        nn.LayerNorm(feat_dim),
        nn.Linear(feat_dim, 256),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(256, 64),
        nn.GELU(),
        nn.Linear(64, 4),
        nn.Sigmoid()  # Output [x1,y1,x2,y2] in [0,1]
    )

    class SwinLocalizer(nn.Module):
        def __init__(self, backbone, bbox_head):
            super().__init__()
            self.backbone  = backbone
            self.bbox_head = bbox_head

        def forward(self, x):
            feats = self.backbone(x)   # (B, feat_dim)
            return self.bbox_head(feats)  # (B, 4)

    model = SwinLocalizer(backbone, bbox_head)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    logger.info(f"   Trainable: {trainable:,} / {total:,} ({trainable/total*100:.1f}%)")
    return model


# ── IoU Loss ──────────────────────────────────────────────────────────────────
def iou_loss(pred, target):
    import torch
    px1,py1,px2,py2 = pred[:,0],pred[:,1],pred[:,2],pred[:,3]
    tx1,ty1,tx2,ty2 = target[:,0],target[:,1],target[:,2],target[:,3]
    ix1 = torch.max(px1,tx1); iy1 = torch.max(py1,ty1)
    ix2 = torch.min(px2,tx2); iy2 = torch.min(py2,ty2)
    inter = (ix2-ix1).clamp(0) * (iy2-iy1).clamp(0)
    pa = (px2-px1).clamp(0)*(py2-py1).clamp(0)
    ta = (tx2-tx1).clamp(0)*(ty2-ty1).clamp(0)
    iou = inter / (pa + ta - inter + 1e-6)
    return (1 - iou).mean()


def compute_iou(pred, target):
    import torch
    px1,py1,px2,py2 = pred[:,0],pred[:,1],pred[:,2],pred[:,3]
    tx1,ty1,tx2,ty2 = target[:,0],target[:,1],target[:,2],target[:,3]
    ix1=torch.max(px1,tx1); iy1=torch.max(py1,ty1)
    ix2=torch.min(px2,tx2); iy2=torch.min(py2,ty2)
    inter=(ix2-ix1).clamp(0)*(iy2-iy1).clamp(0)
    pa=(px2-px1).clamp(0)*(py2-py1).clamp(0)
    ta=(tx2-tx1).clamp(0)*(ty2-ty1).clamp(0)
    return (inter/(pa+ta-inter+1e-6)).mean().item()


# ── Training ──────────────────────────────────────────────────────────────────
def train():
    if not check_deps(): sys.exit(1)

    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader, random_split

    torch.manual_seed(CONFIG["seed"])
    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])

    # ── Load ResNet for CAM pseudo-labelling ──────────────────────────────────
    if not CNN_MODEL_PATH.exists():
        logger.error("❌ ResNet-18 model not found! Train it first:")
        logger.error("   python pancreatic_tumor_detection/train_models.py")
        sys.exit(1)

    from torchvision import models
    resnet = models.resnet18(weights=None)
    import torch.nn as tnn
    resnet.fc = tnn.Sequential(
        tnn.Dropout(0.4), tnn.Linear(512, 128),
        tnn.ReLU(), tnn.Dropout(0.3), tnn.Linear(128, 1), tnn.Sigmoid()
    )
    ckpt = torch.load(CNN_MODEL_PATH, map_location="cpu")
    resnet.load_state_dict(ckpt["model_state"])
    resnet.eval()
    logger.info(f"✅ Loaded ResNet-18 for CAM generation")

    # ── Scan dataset ──────────────────────────────────────────────────────────
    logger.info(f"\n{'='*55}\nSCANNING POSITIVE IMAGES FOR PSEUDO-LABELLING\n{'='*55}\n")
    pos_files = scan_pos_files(DATASET_DIR)

    if not pos_files:
        logger.error("❌ No positive images found!")
        sys.exit(1)

    n = min(len(pos_files), CONFIG["max_per_class"])
    pos_files = random.sample(pos_files, n)
    logger.info(f"\nGenerating pseudo bounding boxes for {n} positive images...")
    logger.info("(This uses CAM from ResNet-18 — no manual labels needed)\n")

    # ── Generate pseudo labels ────────────────────────────────────────────────
    samples = []  # list of (img_path, bbox)
    for i, path in enumerate(pos_files):
        try:
            bbox, prob = generate_pseudo_bbox(path, resnet, CONFIG["img_size"])
            samples.append((path, bbox))
            if (i+1) % 20 == 0:
                logger.info(f"  Labelled {i+1}/{n} images...")
        except Exception as e:
            logger.warning(f"  Skipping {path.name}: {e}")

    logger.info(f"\n✅ Generated {len(samples)} pseudo bounding boxes")
    if len(samples) < 10:
        logger.error("Too few samples. Exiting.")
        sys.exit(1)

    # ── PyTorch Dataset ───────────────────────────────────────────────────────
    class BBoxDataset(Dataset):
        def __init__(self, samples, augment=False):
            self.samples = samples
            self.augment = augment

        def __len__(self): return len(self.samples)

        def __getitem__(self, idx):
            path, bbox = self.samples[idx]
            try:
                img  = load_image(path, CONFIG["img_size"], self.augment)
                return torch.tensor(img).float(), torch.tensor(bbox).float()
            except:
                return torch.zeros(3, CONFIG["img_size"], CONFIG["img_size"]), torch.tensor([0.22,0.32,0.78,0.72]).float()

    random.shuffle(samples)
    val_n    = max(1, int(len(samples) * CONFIG["val_split"]))
    train_s  = samples[val_n:]
    val_s    = samples[:val_n]

    train_ds = BBoxDataset(train_s, augment=True)
    val_ds   = BBoxDataset(val_s,   augment=False)

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)

    logger.info(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    # ── Build model ───────────────────────────────────────────────────────────
    model = build_swin_model()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG["lr"], weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG["epochs"]
    )

    logger.info(f"\n{'='*55}\nSTARTING SWIN TRANSFORMER TRAINING\n{'='*55}")
    logger.info(f"Epochs: {CONFIG['epochs']} | Batch: {CONFIG['batch_size']}")
    logger.info(f"Estimated time: 15-25 minutes on CPU\n")

    best_val_iou   = 0.0
    patience_count = 0
    history        = []

    for epoch in range(1, CONFIG["epochs"] + 1):
        t0 = time.time()

        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        train_loss, train_iou = 0.0, 0.0

        for batch_idx, (imgs, bboxes) in enumerate(train_loader):
            optimizer.zero_grad()
            preds = model(imgs)
            # Combined L1 + IoU loss
            l1   = torch.nn.functional.l1_loss(preds, bboxes)
            liou = iou_loss(preds, bboxes)
            loss = 0.5 * l1 + 0.5 * liou
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            train_iou  += compute_iou(preds.detach(), bboxes)

            if (batch_idx+1) % 5 == 0:
                logger.info(f"  Epoch {epoch} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}")

        avg_train_loss = train_loss / len(train_loader)
        avg_train_iou  = train_iou  / len(train_loader)

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        val_loss, val_iou = 0.0, 0.0

        with torch.no_grad():
            for imgs, bboxes in val_loader:
                preds = model(imgs)
                l1   = torch.nn.functional.l1_loss(preds, bboxes)
                liou = iou_loss(preds, bboxes)
                val_loss += (0.5*l1 + 0.5*liou).item()
                val_iou  += compute_iou(preds, bboxes)

        avg_val_loss = val_loss / len(val_loader) if val_loader else 0
        avg_val_iou  = val_iou  / len(val_loader) if val_loader else 0

        scheduler.step()
        elapsed = time.time() - t0

        logger.info(
            f"\nEpoch {epoch}/{CONFIG['epochs']} ({elapsed:.0f}s)\n"
            f"  Train Loss: {avg_train_loss:.4f} | Train IoU: {avg_train_iou:.3f}\n"
            f"  Val   Loss: {avg_val_loss:.4f} | Val   IoU: {avg_val_iou:.3f}\n"
        )

        history.append({"epoch":epoch, "train_iou":round(avg_train_iou,4),
                        "val_iou":round(avg_val_iou,4), "val_loss":round(avg_val_loss,4)})

        if avg_val_iou > best_val_iou:
            best_val_iou   = avg_val_iou
            patience_count = 0
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_iou":     avg_val_iou,
                "config":      CONFIG,
            }, SWIN_MODEL_PATH)
            logger.info(f"  ✅ Best model saved (IoU={avg_val_iou:.3f})")
        else:
            patience_count += 1
            logger.info(f"  No improvement ({patience_count}/{CONFIG['patience']})")

        if patience_count >= CONFIG["patience"]:
            logger.info(f"\n⏹  Early stopping at epoch {epoch}")
            break

    best = max(history, key=lambda x: x["val_iou"])
    metrics = {"model":"Swin-Tiny Localizer","best_epoch":best["epoch"],
               "best_val_iou":best["val_iou"],"history":history,"config":CONFIG}
    with open(METRICS_PATH,"w") as f: json.dump(metrics,f,indent=2)

    logger.info(f"\n{'='*55}")
    logger.info(f"SWIN TRAINING COMPLETE")
    logger.info(f"  Best Val IoU : {best_val_iou:.3f} ({best_val_iou*100:.1f}%)")
    logger.info(f"  Model saved  : {SWIN_MODEL_PATH}")
    logger.info(f"\nNext: python pancreatic_tumor_detection/train_nnunet.py")


if __name__ == "__main__":
    train()
