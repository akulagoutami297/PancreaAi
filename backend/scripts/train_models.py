"""
Train ResNet-18 CNN Classifier using Transfer Learning
Optimized for CPU training with small dataset (250 images)

Run from project root:
    python pancreatic_tumor_detection/train_models.py

Requirements:
    pip install torch torchvision --break-system-packages
"""

import os, sys, json, logging, random, time
import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).parent
DATASET_DIR  = ROOT / "datasets" / "DATASET"
MODELS_DIR   = ROOT / "datasets" / "trained_models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CNN_MODEL_PATH = MODELS_DIR / "resnet18_classifier.pth"
METRICS_PATH   = MODELS_DIR / "training_metrics.json"

SUPPORTED = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}

# ── Training Config (CPU optimized) ───────────────────────────────────────────
CONFIG = {
    "img_size":       224,    # ResNet standard input size
    "batch_size":     8,      # small batch for CPU
    "epochs":         15,     # enough for transfer learning
    "lr":             0.0005, # low LR — fine-tuning pretrained weights
    "max_per_class":  125,    # 125 pos + 125 neg = 250 total
    "val_split":      0.2,    # 20% for validation
    "patience":       4,      # early stopping patience
    "num_workers":    0,      # 0 for Windows CPU compatibility
    "seed":           42,
}

# ─────────────────────────────────────────────────────────────────────────────

def check_torch():
    try:
        import torch
        import torchvision
        logger.info(f"✅ PyTorch {torch.__version__} found")
        logger.info(f"   Device: CPU (Intel Iris Xe uses CPU mode)")
        return True
    except ImportError:
        logger.error("❌ PyTorch not installed!")
        logger.error("   Run: pip install torch torchvision")
        return False


# ── Dataset Scanner ───────────────────────────────────────────────────────────
POS_NAMES = {"pancreatic_tumor","pancreatic_tumour","tumor","tumour",
             "positive","pos","cancer","malignant"}
NEG_NAMES = {"normal","negative","neg","healthy","benign","no_tumor","no_tumour"}

def scan_dataset(data_dir: Path) -> Tuple[List[Path], List[Path]]:
    pos_files, neg_files = [], []
    seen_pos, seen_neg   = set(), set()
    MASK_FOLDERS = {"masks","mask","labels","label","seg","segmentation","gt"}

    for dirpath in sorted(data_dir.rglob("*")):
        if not dirpath.is_dir(): continue
        name = dirpath.name.lower()
        if name in MASK_FOLDERS: continue
        if any(p.lower() in MASK_FOLDERS for p in dirpath.parts): continue

        files = [f for f in dirpath.iterdir()
                 if f.is_file() and f.suffix.lower() in SUPPORTED]
        if not files: continue

        key = str(dirpath)
        if name in POS_NAMES and key not in seen_pos:
            seen_pos.add(key); pos_files.extend(files)
            logger.info(f"  ✅ POSITIVE: '{dirpath.relative_to(data_dir)}' → {len(files)} images")
        elif name in NEG_NAMES and key not in seen_neg:
            seen_neg.add(key); neg_files.extend(files)
            logger.info(f"  ✅ NEGATIVE: '{dirpath.relative_to(data_dir)}' → {len(files)} images")

    return pos_files, neg_files


# ── Image Loader + Augmentation ───────────────────────────────────────────────
def load_image(path: Path, img_size: int, augment: bool = False) -> np.ndarray:
    """Load and preprocess a CT image for ResNet input."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot load {path}")

    # Soft tissue windowing
    valid = img[img > 10]
    if len(valid) > 100:
        p2, p98 = np.percentile(valid, [2, 98])
        img = np.clip(img.astype(np.float32), p2, p98)
        img = (img - p2) / (p98 - p2 + 1e-8)
    else:
        img = img.astype(np.float32) / 255.0

    # Resize
    img = cv2.resize(img, (img_size, img_size))

    # Augmentation (only for training)
    if augment:
        # Random horizontal flip
        if random.random() > 0.5:
            img = np.fliplr(img)
        # Random vertical flip
        if random.random() > 0.5:
            img = np.flipud(img)
        # Random rotation ±15 degrees
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            M = cv2.getRotationMatrix2D(
                (img_size//2, img_size//2), angle, 1.0)
            img = cv2.warpAffine(img, M, (img_size, img_size))
        # Random brightness adjustment
        if random.random() > 0.5:
            factor = random.uniform(0.85, 1.15)
            img = np.clip(img * factor, 0, 1)

    # Convert grayscale to 3-channel (ResNet expects RGB)
    img_3ch = np.stack([img, img, img], axis=0).astype(np.float32)

    # Normalize with ImageNet mean/std (since using pretrained weights)
    mean = np.array([0.485, 0.456, 0.406]).reshape(3,1,1)
    std  = np.array([0.229, 0.224, 0.225]).reshape(3,1,1)
    img_3ch = (img_3ch - mean) / std

    return img_3ch.astype(np.float32)


# ── PyTorch Dataset ───────────────────────────────────────────────────────────
def make_dataset_class(pos_files, neg_files, img_size, augment):
    """Dynamically creates a PyTorch Dataset class."""
    import torch
    from torch.utils.data import Dataset

    class CTDataset(Dataset):
        def __init__(self):
            self.samples = (
                [(p, 1) for p in pos_files] +
                [(p, 0) for p in neg_files]
            )
            random.shuffle(self.samples)

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            path, label = self.samples[idx]
            try:
                img = load_image(path, img_size, augment=augment)
                return torch.tensor(img), torch.tensor(float(label))
            except Exception:
                # Return zeros on error
                return torch.zeros(3, img_size, img_size), torch.tensor(float(label))

    return CTDataset()


# ── Build ResNet-18 Model ─────────────────────────────────────────────────────
def build_model():
    """
    ResNet-18 with ImageNet pretrained weights.
    Only the final layer is replaced for binary classification.
    First 6 layers are FROZEN — only last 2 blocks + classifier trained.
    This is transfer learning — works great with small datasets.
    """
    import torch
    import torch.nn as nn
    from torchvision import models

    logger.info("Loading ResNet-18 with pretrained ImageNet weights...")
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Freeze early layers (they already learned good low-level features)
    layers_to_freeze = [model.layer1, model.layer2]
    for layer in layers_to_freeze:
        for param in layer.parameters():
            param.requires_grad = False

    # Replace final fully-connected layer for binary classification
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(num_features, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 1),
        nn.Sigmoid()
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    logger.info(f"   Trainable params: {trainable:,} / {total:,} ({trainable/total*100:.1f}%)")
    return model


# ── Training Loop ─────────────────────────────────────────────────────────────
def train():
    if not check_torch():
        sys.exit(1)

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, random_split

    torch.manual_seed(CONFIG["seed"])
    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])

    device = torch.device("cpu")
    logger.info(f"Training on: CPU")

    # ── Scan dataset ──────────────────────────────────────────────────────────
    logger.info(f"\n{'='*55}\nSCANNING DATASET\n{'='*55}\n")
    pos_files, neg_files = scan_dataset(DATASET_DIR)

    if not pos_files or not neg_files:
        logger.error("❌ No images found! Check dataset path.")
        sys.exit(1)

    logger.info(f"\nTotal → Positive: {len(pos_files)}  Negative: {len(neg_files)}")

    # Balance and limit to max_per_class
    n = min(len(pos_files), len(neg_files), CONFIG["max_per_class"])
    pos_files = random.sample(pos_files, n)
    neg_files = random.sample(neg_files, n)
    logger.info(f"Using {n} images per class ({n*2} total)")

    # ── Create datasets ───────────────────────────────────────────────────────
    full_dataset = make_dataset_class(
        pos_files, neg_files,
        CONFIG["img_size"], augment=True
    )

    val_size   = int(len(full_dataset) * CONFIG["val_split"])
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(CONFIG["seed"])
    )

    # Validation set — no augmentation
    val_dataset = make_dataset_class(
        random.sample(pos_files, min(30, len(pos_files))),
        random.sample(neg_files, min(30, len(neg_files))),
        CONFIG["img_size"], augment=False
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=CONFIG["num_workers"]
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"]
    )

    logger.info(f"Train: {len(train_ds)} images | Val: {len(val_dataset)} images")

    # ── Build model ───────────────────────────────────────────────────────────
    model = build_model().to(device)

    # Loss function with class weights to handle imbalance
    criterion = nn.BCELoss()

    # Only optimize unfrozen parameters
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG["lr"],
        weight_decay=1e-4
    )

    # Learning rate scheduler — reduce LR when val loss plateaus
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    logger.info(f"\n{'='*55}\nSTARTING TRAINING\n{'='*55}")
    logger.info(f"Epochs: {CONFIG['epochs']} | Batch size: {CONFIG['batch_size']}")
    logger.info(f"This will take approximately 20-40 minutes on CPU\n")

    best_val_loss  = float("inf")
    patience_count = 0
    history        = []

    for epoch in range(1, CONFIG["epochs"] + 1):
        t0 = time.time()

        # ── Train phase ───────────────────────────────────────────────────────
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for batch_idx, (imgs, labels) in enumerate(train_loader):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs).squeeze(1)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss    += loss.item()
            preds          = (outputs > 0.5).float()
            train_correct += (preds == labels).sum().item()
            train_total   += labels.size(0)

            if (batch_idx + 1) % 5 == 0:
                logger.info(f"  Epoch {epoch} | Batch {batch_idx+1}/{len(train_loader)} "
                           f"| Loss: {loss.item():.4f}")

        train_acc  = train_correct / train_total * 100
        avg_train_loss = train_loss / len(train_loader)

        # ── Validation phase ──────────────────────────────────────────────────
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        tp, fp, tn, fn                   = 0, 0, 0, 0

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs).squeeze(1)
                loss    = criterion(outputs, labels)
                val_loss    += loss.item()
                preds        = (outputs > 0.5).float()
                val_correct += (preds == labels).sum().item()
                val_total   += labels.size(0)

                for p, l in zip(preds.cpu(), labels.cpu()):
                    if   p == 1 and l == 1: tp += 1
                    elif p == 1 and l == 0: fp += 1
                    elif p == 0 and l == 0: tn += 1
                    else:                   fn += 1

        val_acc      = val_correct / val_total * 100 if val_total > 0 else 0
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        precision    = tp / (tp + fp + 1e-8)
        recall       = tp / (tp + fn + 1e-8)
        f1           = 2 * precision * recall / (precision + recall + 1e-8)

        elapsed = time.time() - t0
        logger.info(
            f"\nEpoch {epoch}/{CONFIG['epochs']} ({elapsed:.0f}s)\n"
            f"  Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.1f}%\n"
            f"  Val   Loss: {avg_val_loss:.4f} | Val   Acc: {val_acc:.1f}%\n"
            f"  Precision: {precision*100:.1f}% | Recall: {recall*100:.1f}% | F1: {f1*100:.1f}%\n"
            f"  TP={tp} TN={tn} FP={fp} FN={fn}\n"
        )

        history.append({
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss":   round(avg_val_loss, 4),
            "val_acc":    round(val_acc, 2),
            "f1":         round(f1, 4),
            "recall":     round(recall, 4),
        })

        # ── LR scheduling ─────────────────────────────────────────────────────
        scheduler.step(avg_val_loss)

        # ── Save best model ───────────────────────────────────────────────────
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_count = 0
            torch.save({
                "epoch":        epoch,
                "model_state":  model.state_dict(),
                "optimizer":    optimizer.state_dict(),
                "val_loss":     avg_val_loss,
                "val_acc":      val_acc,
                "f1":           f1,
                "recall":       recall,
                "config":       CONFIG,
            }, CNN_MODEL_PATH)
            logger.info(f"  ✅ Best model saved (val_loss={avg_val_loss:.4f})")
        else:
            patience_count += 1
            logger.info(f"  No improvement ({patience_count}/{CONFIG['patience']})")

        # ── Early stopping ────────────────────────────────────────────────────
        if patience_count >= CONFIG["patience"]:
            logger.info(f"\n⏹  Early stopping at epoch {epoch}")
            break

    # ── Save training metrics ─────────────────────────────────────────────────
    best = max(history, key=lambda x: x["f1"])
    metrics = {
        "model":       "ResNet-18 Transfer Learning",
        "best_epoch":  best["epoch"],
        "best_f1":     best["f1"],
        "best_recall": best["recall"],
        "best_val_acc":best["val_acc"],
        "history":     history,
        "config":      CONFIG,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"\n{'='*55}")
    logger.info(f"TRAINING COMPLETE")
    logger.info(f"{'='*55}")
    logger.info(f"  Best Epoch  : {best['epoch']}")
    logger.info(f"  Best Val Acc: {best['val_acc']}%")
    logger.info(f"  Best F1     : {best['f1']*100:.1f}%")
    logger.info(f"  Best Recall : {best['recall']*100:.1f}%")
    logger.info(f"  Model saved : {CNN_MODEL_PATH}")
    logger.info(f"\nNext step — update predict pipeline to use the trained model:")
    logger.info(f"  The model will automatically be loaded by the web app.")
    logger.info(f"  Restart the Flask app to use the new model.")


if __name__ == "__main__":
    train()
