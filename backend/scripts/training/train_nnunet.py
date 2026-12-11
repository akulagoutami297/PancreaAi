"""
Training Script: nnU-Net Segmentation
Usage: python -m pancreatic_tumor_detection.training.train_nnunet
"""

import os
import argparse
import logging
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import PolynomialLR

from models.nnunet_segmenter import (
    NNUNet, CombinedSegLoss, DeepSupervisionLoss, dice_score, jaccard_index
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "..", "datasets", "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)


class SyntheticSegDataset(Dataset):
    """Synthetic segmentation dataset for demo/testing."""

    def __init__(self, n: int = 400, size: int = 256):
        self.n, self.size = n, size

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        size = self.size
        img  = np.random.randn(1, size, size).astype(np.float32) * 0.1
        mask = np.zeros((1, size, size), dtype=np.float32)

        # Random elliptical tumour region
        if np.random.rand() > 0.3:
            cx, cy = np.random.randint(60, size - 60, 2)
            ry, rx = np.random.randint(10, 40), np.random.randint(10, 40)
            Y, X = np.ogrid[:size, :size]
            region = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 <= 1
            img[0][region] += np.random.uniform(0.4, 0.8)
            mask[0][region] = 1.0

        img = np.clip(img, 0, 1)
        return torch.tensor(img), torch.tensor(mask)


def train_one_epoch(model, loader, criterion, optimiser, deep_supervision):
    model.train()
    total_loss = 0.0
    for imgs, masks in loader:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        optimiser.zero_grad()
        outputs = model(imgs)
        if deep_supervision:
            loss = criterion(outputs, masks)
        else:
            loss = criterion(outputs, masks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        total_loss += loss.item() * imgs.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    dices, jaccards = [], []
    for imgs, masks in loader:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        preds = model(imgs)
        if isinstance(preds, tuple):
            preds = preds[0]
        for p, m in zip(preds.cpu().numpy(), masks.cpu().numpy()):
            dices.append(dice_score(p[0], m[0]))
            jaccards.append(jaccard_index(p[0], m[0]))
    return np.mean(dices), np.mean(jaccards)


def train(args):
    logger.info(f"Training nnU-Net on {DEVICE}")

    ds = SyntheticSegDataset(n=args.samples)
    val_n = int(0.2 * len(ds))
    train_ds, val_ds = random_split(ds, [len(ds) - val_n, val_n])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = NNUNet(deep_supervision=args.deep_supervision).to(DEVICE)

    if args.deep_supervision:
        criterion = DeepSupervisionLoss()
    else:
        from pancreatic_tumor_detection.models.nnunet_segmenter import CombinedSegLoss
        criterion = CombinedSegLoss()

    optimiser = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = PolynomialLR(optimiser, total_iters=args.epochs, power=0.9)

    best_dice = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, criterion, optimiser, args.deep_supervision)
        val_dice, val_jaccard = evaluate(model, val_loader)
        scheduler.step()

        logger.info(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"loss={tr_loss:.4f} | Dice={val_dice:.4f} Jaccard={val_jaccard:.4f}"
        )

        if val_dice > best_dice:
            best_dice = val_dice
            # Save without deep supervision heads for inference
            model.deep_supervision = False
            save_path = os.path.join(WEIGHTS_DIR, "nnunet_segmenter.pth")
            torch.save(model.state_dict(), save_path)
            model.deep_supervision = args.deep_supervision
            logger.info(f"  ✓ Best model saved (Dice={val_dice:.4f})")

    logger.info(f"Training complete. Best Dice: {best_dice:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train nnU-Net Segmentation Model")
    parser.add_argument("--epochs",           type=int,   default=50)
    parser.add_argument("--batch_size",       type=int,   default=8)
    parser.add_argument("--lr",               type=float, default=1e-4)
    parser.add_argument("--samples",          type=int,   default=800)
    parser.add_argument("--deep_supervision", action="store_true", default=True)
    args = parser.parse_args()
    train(args)
