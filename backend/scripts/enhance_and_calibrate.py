"""
Step 1: Enhance contrast of new dataset images
Step 2: Re-calibrate with both datasets combined

Run from project root:
  python enhance_and_calibrate.py
"""

import cv2, numpy as np, logging, shutil
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT  = Path("pancreatic_tumor_detection")
NEW_DATA = PROJECT / "datasets" / "DATASET" / "images"
ENHANCED = PROJECT / "datasets" / "DATASET" / "enhanced_dataset"

SUPPORTED = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}


# ═══════════════════════════════════════════════════════════════════════════════
#  CONTRAST ENHANCER
# ═══════════════════════════════════════════════════════════════════════════════

def enhance_image(img: np.ndarray) -> np.ndarray:
    """
    Enhance CT image contrast using CLAHE + histogram stretching.
    Makes dark low-contrast images compatible with the feature extractor.
    """
    # Step 1: CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # Best method for CT scans — enhances local contrast without oversaturation
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(img)

    # Step 2: Stretch histogram to use full 0-255 range
    p2  = np.percentile(enhanced, 2)
    p98 = np.percentile(enhanced, 98)
    stretched = np.clip(enhanced, p2, p98)
    stretched = ((stretched - p2) / (p98 - p2 + 1e-8) * 255).astype(np.uint8)

    return stretched


def process_folder(src: Path, dst: Path, label: str):
    """Process all images in src folder, save enhanced to dst."""
    dst.mkdir(parents=True, exist_ok=True)
    files = [f for f in src.iterdir()
             if f.is_file() and f.suffix.lower() in SUPPORTED]

    if not files:
        logger.warning(f"No images found in {src}")
        return 0

    logger.info(f"Enhancing {len(files)} {label} images...")
    done = 0
    for i, f in enumerate(files):
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        enhanced = enhance_image(img)
        out_path  = dst / f.name
        cv2.imwrite(str(out_path), enhanced)
        done += 1
        if (i + 1) % 500 == 0 or (i + 1) == len(files):
            logger.info(f"  {label}: {i+1}/{len(files)} done")

    logger.info(f"  ✅ {label}: {done} images enhanced → {dst}\n")
    return done


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    logger.info("\n" + "="*55)
    logger.info("CONTRAST ENHANCEMENT + RE-CALIBRATION")
    logger.info("="*55 + "\n")

    # Check source folders exist
    pos_src = NEW_DATA / "pancreatic_tumor"
    neg_src = NEW_DATA / "normal"

    if not pos_src.exists():
        # Try original names
        pos_src = NEW_DATA / "positive"
        neg_src = NEW_DATA / "negative"

    if not pos_src.exists():
        logger.error(f"❌ Cannot find new dataset at {NEW_DATA}")
        logger.error("   Expected folders: pancreatic_tumor/ and normal/")
        return

    logger.info(f"Source: {NEW_DATA}")
    logger.info(f"Output: {ENHANCED}\n")

    # ── Enhance both classes ──────────────────────────────────────────────────
    pos_done = process_folder(
        pos_src,
        ENHANCED / "pancreatic_tumor",
        "POSITIVE"
    )
    neg_done = process_folder(
        neg_src,
        ENHANCED / "normal",
        "NEGATIVE"
    )

    logger.info(f"Enhancement complete!")
    logger.info(f"  Positive: {pos_done} images")
    logger.info(f"  Negative: {neg_done} images")

    # ── Verify enhancement worked ─────────────────────────────────────────────
    logger.info("\nVerifying enhancement quality...")
    def sample_mean(folder, n=20):
        files = [f for f in folder.iterdir()
                 if f.suffix.lower() in SUPPORTED][:n]
        means = []
        for f in files:
            img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                means.append(img.mean())
        return round(np.mean(means), 1) if means else 0

    orig_pos_mean = sample_mean(pos_src)
    orig_neg_mean = sample_mean(neg_src)
    enh_pos_mean  = sample_mean(ENHANCED / "pancreatic_tumor")
    enh_neg_mean  = sample_mean(ENHANCED / "normal")

    logger.info(f"  Original  → POS mean: {orig_pos_mean}  NEG mean: {orig_neg_mean}")
    logger.info(f"  Enhanced  → POS mean: {enh_pos_mean}  NEG mean: {enh_neg_mean}")

    if enh_pos_mean > orig_pos_mean + 5:
        logger.info("  ✅ Contrast successfully boosted!\n")
    else:
        logger.info("  ⚠️  Minimal change — images may already be enhanced\n")

    # ── Now re-calibrate ──────────────────────────────────────────────────────
    logger.info("="*55)
    logger.info("Now run calibration with ALL datasets combined:")
    logger.info("="*55)
    logger.info("\n  python pancreatic_tumor_detection/calibrate_and_predict.py --calibrate\n")
    logger.info("The calibrator will now find:")
    logger.info("  ✅ DATASET/train/train/pancreatic_tumor  (original)")
    logger.info("  ✅ DATASET/train/train/normal            (original)")
    logger.info("  ✅ DATASET/test/test/pancreatic_tumor    (original)")
    logger.info("  ✅ DATASET/test/test/normal              (original)")
    logger.info("  ✅ DATASET/enhanced_dataset/pancreatic_tumor  (NEW enhanced)")
    logger.info("  ✅ DATASET/enhanced_dataset/normal            (NEW enhanced)")


if __name__ == "__main__":
    main()