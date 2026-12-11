"""
Training Script: CNN Tumour Classifier
Usage: python -m pancreatic_tumor_detection.training.train_cnn
"""

import os
import argparse
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from models.cnn_classifier import TumourCNN, ResNetClassifier
from utils.metrics import classification_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "..", "datasets", "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)


# ── Synthetic Dataset (replace with real CT data) ─────────────────────────────

class SyntheticCTDataset(Dataset):
    """
    Synthetic dataset for demonstration.
    Replace __getitem__ with real DICOM/NIfTI loading in production.
    """

    def __init__(self, n_samples: int = 500, img_size: int = 256):
        self.n = n_samples
        self.s = img_size
        np.random.seed(42)
        self.labels = np.random.randint(0, 2, n_samples).astype(np.float32)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        label = self.labels[idx]
        img = np.random.randn(1, self.s, self.s).astype(np.float32) * 0.1
        if label == 1:
            # Add a bright circular region (simulated tumour)
            cx = np.random.randint(60, 196)
            cy = np.random.randint(60, 196)
            r  = np.random.randint(15, 35)
            Y, X = np.ogrid[:self.s, :self.s]
            mask = (X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2
            img[0][mask] += 0.6
        img = np.clip(img, 0, 1)
        return torch.tensor(img), torch.tensor([label])


# ── Training Loop ─────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimiser):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimiser.zero_grad()
        preds = model(imgs)
        loss = criterion(preds, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        total_loss += loss.item() * imgs.size(0)
        correct += ((preds >= 0.5).float() == labels).sum().item()
        total += imgs.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    all_probs, all_labels = [], []
    total_loss, total = 0.0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        preds = model(imgs)
        loss = criterion(preds, labels)
        total_loss += loss.item() * imgs.size(0)
        total += imgs.size(0)
        all_probs.extend(preds.cpu().numpy().flatten())
        all_labels.extend(labels.cpu().numpy().flatten())
    metrics = classification_metrics(np.array(all_labels), np.array(all_probs))
    return total_loss / total, metrics


def train(args):
    logger.info(f"Training on device: {DEVICE}")

    dataset = SyntheticCTDataset(n_samples=args.samples)
    val_size = int(0.2 * len(dataset))
    train_ds, val_ds = random_split(dataset, [len(dataset) - val_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = TumourCNN().to(DEVICE) if args.model == "cnn" else ResNetClassifier().to(DEVICE)
    criterion = nn.BCELoss()
    optimiser = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimiser, T_max=args.epochs)

    best_f1 = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimiser)
        val_loss, val_metrics = evaluate(model, val_loader, criterion)
        scheduler.step()

        f1 = val_metrics["f1_score"]
        logger.info(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={tr_loss:.4f} acc={tr_acc:.3f} | "
            f"val_loss={val_loss:.4f} F1={f1:.3f} AUC={val_metrics['roc_auc']:.3f}"
        )

        if f1 > best_f1:
            best_f1 = f1
            save_path = os.path.join(WEIGHTS_DIR, "cnn_classifier.pth")
            torch.save(model.state_dict(), save_path)
            logger.info(f"  ✓ Best model saved (F1={f1:.4f})")

    logger.info(f"Training complete. Best F1: {best_f1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CNN Tumour Classifier")
    parser.add_argument("--epochs",     type=int,   default=30)
    parser.add_argument("--batch_size", type=int,   default=16)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--samples",    type=int,   default=1000)
    parser.add_argument("--model",      type=str,   default="cnn", choices=["cnn", "resnet"])
    args = parser.parse_args()
    train(args)
