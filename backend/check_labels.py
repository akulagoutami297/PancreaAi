"""
Checks if your dataset labels might be swapped.
Compares pixel statistics of positive vs negative folders.
Run from project root.
"""
import os
import cv2, numpy as np
from pathlib import Path

base = Path(os.getenv("DATASET_IMAGES_DIR", str(Path(__file__).resolve().parent / "datasets" / "DATASET" / "PancreatictumorImages" / "images")))

def analyze(folder, n=50):
    files = [f for f in folder.iterdir()
             if f.suffix.lower() in {".png",".jpg",".jpeg"} and f.is_file()][:n]
    stats = []
    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        # Count bright focal regions (potential tumour mass)
        norm = img.astype(np.float32)
        p2,p98 = np.percentile(norm[norm>10],[2,98]) if (norm>10).sum()>100 else (0,255)
        n_img = np.clip(norm,p2,p98); n_img=(n_img-p2)/(p98-p2+1e-8)
        roi = n_img[int(n_img.shape[0]*0.32):int(n_img.shape[0]*0.72),
                    int(n_img.shape[1]*0.22):int(n_img.shape[1]*0.78)]
        bright = (roi > roi.mean() + 2*roi.std()).sum() / roi.size
        stats.append({
            "mean": img.mean(),
            "std":  img.std(),
            "bright_pct": bright,
        })
    return {
        "mean_pixel":   round(np.mean([s["mean"] for s in stats]),2),
        "mean_std":     round(np.mean([s["std"]  for s in stats]),2),
        "bright_pct":   round(np.mean([s["bright_pct"] for s in stats])*100,3),
        "n":            len(stats)
    }

print("\n" + "="*55)
print("LABEL VERIFICATION CHECK")
print("="*55)

pos = analyze(base / "pancreatic_tumor")
neg = analyze(base / "normal")

print(f"\n  pancreatic_tumor/ (should be BRIGHTER, more focal regions)")
print(f"    Mean pixel  : {pos['mean_pixel']}")
print(f"    Std         : {pos['mean_std']}")
print(f"    Bright pct  : {pos['bright_pct']}%")
print(f"    Images checked: {pos['n']}")

print(f"\n  normal/ (should be DARKER, more uniform)")
print(f"    Mean pixel  : {neg['mean_pixel']}")
print(f"    Std         : {neg['mean_std']}")
print(f"    Bright pct  : {neg['bright_pct']}%")
print(f"    Images checked: {neg['n']}")

print("\n" + "="*55)
if neg['mean_std'] > pos['mean_std'] and neg['bright_pct'] > pos['bright_pct']:
    print("⚠️  LABELS ARE SWAPPED!")
    print("   'normal' folder has MORE texture than 'pancreatic_tumor'")
    print("   Fix: swap the folder names")
    print("\n   Run in terminal:")
    print('   ren "pancreatic_tumor_detection\\datasets\\DATASET\\PancreatictumorImages\\images\\pancreatic_tumor" "temp_swap"')
    print('   ren "pancreatic_tumor_detection\\datasets\\DATASET\\PancreatictumorImages\\images\\normal" "pancreatic_tumor"')
    print('   ren "pancreatic_tumor_detection\\datasets\\DATASET\\PancreatictumorImages\\images\\temp_swap" "normal"')
else:
    print("✅ Labels look correct")
    print("   The dataset itself has weak feature separation")
    print("   These images may be pre-processed differently")
print("="*55)