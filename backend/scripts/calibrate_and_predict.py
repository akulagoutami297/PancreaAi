"""
Self-Calibrating Pancreatic Tumour Detector
Weights tuned for your dataset (pancreatic_tumor / normal folders)
"""

import os, sys, json, cv2, argparse, logging
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT    = Path(__file__).parent
DATASET_ROOT    = PROJECT_ROOT / "datasets" / "DATASET"
THRESHOLDS_FILE = PROJECT_ROOT / "datasets" / "thresholds.json"
THRESHOLDS_FILE.parent.mkdir(parents=True, exist_ok=True)

SUPPORTED = {".png", ".jpg", ".jpeg", ".dcm", ".nii", ".gz", ".bmp", ".tiff", ".tif"}
POS_NAMES = {"positive","tumor_present","tumour_present","1","yes",
             "cancerous","malignant","tumor","pancreatic_tumor","pancreatic_tumour"}
NEG_NAMES = {"negative","tumor_absent","tumour_absent","0","no",
             "normal","healthy","benign","no_tumor","no_tumour"}

# Features where LOWER value = more likely tumour (inverted features)
INVERTED_FEATURES = {"intensity_dev"}


def load_gray(path: Path):
    ext = path.suffix.lower()
    try:
        if ext == ".dcm":
            import pydicom
            ds  = pydicom.dcmread(str(path))
            raw = ds.pixel_array.astype(np.float32)
            s   = float(getattr(ds,"RescaleSlope",1))
            i   = float(getattr(ds,"RescaleIntercept",0))
            raw = np.clip(raw*s+i,-200,250)
            return ((raw+200)/450*255).astype(np.uint8)
        elif ext in (".nii",".gz"):
            import nibabel as nib
            data = nib.load(str(path)).get_fdata().astype(np.float32)
            if data.ndim==3: data=data[:,:,data.shape[2]//2]
            data=(data-data.min())/(data.max()-data.min()+1e-8)*255
            return data.astype(np.uint8)
        else:
            return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    except Exception as e:
        logger.warning(f"Load failed {path.name}: {e}")
        return None


def extract_features(path: Path) -> Dict:
    gray = load_gray(path)
    if gray is None or gray.size==0: return None
    img   = cv2.resize(gray.astype(np.float32),(256,256))
    valid = img[img>10]
    if len(valid)<100: return None
    p2,p98 = np.percentile(valid,[2,98])
    img_n  = np.clip(img,p2,p98); img_n=(img_n-p2)/(p98-p2+1e-8)
    H,W    = img_n.shape
    ry1,ry2= int(H*0.32),int(H*0.72)
    rx1,rx2= int(W*0.22),int(W*0.78)
    roi    = img_n[ry1:ry2,rx1:rx2]
    roi_area=roi.shape[0]*roi.shape[1]
    roi_mean=float(roi.mean()); roi_std=float(roi.std())
    global_mean=float(img_n.mean()); global_std=float(img_n.std())

    thresh=roi_mean+1.75*roi_std
    _,bm=cv2.threshold((roi*255).astype(np.uint8),int(thresh*255),255,cv2.THRESH_BINARY)
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    cl=cv2.morphologyEx(cv2.morphologyEx(bm,cv2.MORPH_OPEN,k),cv2.MORPH_CLOSE,k)
    cnts,_=cv2.findContours(cl,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    blobs=[c for c in cnts if roi_area*0.0015<cv2.contourArea(c)<roi_area*0.40]

    def lv(p,k=9):
        m=cv2.blur(p,(k,k)); return cv2.blur(p**2,(k,k))-m**2
    var_map=lv(img_n); roi_var=var_map[ry1:ry2,rx1:rx2]
    het=float((roi_var>roi_var.mean()+roi_var.std()).sum()/roi_area)
    int_dev=abs(roi_mean-global_mean)/(global_std+1e-8)
    bright_pct=float((roi>roi_mean+2.0*roi_std).sum()/roi_area)
    edges=cv2.Canny((roi*255).astype(np.uint8),50,150)
    edge_den=float(edges.sum()/255/roi_area)
    lm=float(roi[roi>thresh].mean()) if (roi>thresh).sum()>0 else roi_mean
    contrast=(lm-roi_mean)/(roi_std+1e-8)

    return {"n_blobs":len(blobs),"heterogeneity":het,"intensity_dev":int_dev,
            "bright_pct":bright_pct,"edge_density":edge_den,
            "contrast":contrast,"roi_std":roi_std}


# Folder names that contain masks — always skip these
MASK_FOLDER_NAMES = {"masks","mask","labels","label","seg","segmentation","gt"}


def is_under_mask_folder(path: Path) -> bool:
    """Return True if this path is inside a masks/labels/seg folder anywhere."""
    return any(p.lower() in MASK_FOLDER_NAMES for p in path.parts)


def is_mask_file(path: Path) -> bool:
    """Return True if file is a mask by name suffix."""
    stem = path.stem.lower()
    return any(stem.endswith(s) for s in ("_mask","_seg","_label","_segmentation","_gt"))


def get_class_from_path(dirpath: Path) -> str:
    """
    Determine class label from the DEEPEST matching folder name only.
    This prevents a parent folder with tumor in its name from
    misclassifying all children as positive.

    Returns: "positive", "negative", or None
    """
    # Walk from deepest folder upward, return first class match
    for part in reversed(dirpath.parts):
        name = part.lower()
        if name in POS_NAMES:
            return "positive"
        if name in NEG_NAMES:
            return "negative"
    return None


def scan_dataset(data_dir: Path) -> Tuple[List[Path],List[Path]]:
    """
    Handles ALL dataset structures:
      - Flat:             positive/img.png
      - Nested:           train/train/pancreatic_tumor/img.png
      - Images subfolder: PancreatictumourImages/images/positive/img.png
      - Masks skipped:    PancreatictumourImages/masks/positive/  <- SKIPPED

    Key rule: class is determined by the DEEPEST folder named
    positive/negative/normal/pancreatic_tumor etc — not by parent
    folders that happen to contain the word "tumor".
    """
    pos_files, neg_files = [], []
    seen_pos,  seen_neg  = set(), set()

    for dirpath in sorted(data_dir.rglob("*")):
        if not dirpath.is_dir(): continue
        name = dirpath.name.lower()

        # Skip mask/label folders and anything inside them
        if name in MASK_FOLDER_NAMES or is_under_mask_folder(dirpath):
            continue

        # Only collect from LEAF-level class folders
        # (folders whose name is directly a class label)
        if name not in POS_NAMES and name not in NEG_NAMES:
            continue

        # Collect CT images only
        files = [f for f in dirpath.iterdir()
                 if f.is_file()
                 and f.suffix.lower() in SUPPORTED
                 and not is_mask_file(f)]
        if not files: continue

        key = str(dirpath)
        if name in POS_NAMES and key not in seen_pos:
            seen_pos.add(key); pos_files.extend(files)
            logger.info(f"  ✅ POSITIVE: '{dirpath.relative_to(data_dir)}' → {len(files)} CT images")
        elif name in NEG_NAMES and key not in seen_neg:
            seen_neg.add(key); neg_files.extend(files)
            logger.info(f"  ✅ NEGATIVE: '{dirpath.relative_to(data_dir)}' → {len(files)} CT images")

    return pos_files, neg_files


def compute_score(feat: Dict, fs: Dict, weights: Dict) -> float:
    """
    Score a feature dict against calibrated stats.
    Handles inverted features (where lower value = more likely tumour).
    """
    score = 0.0
    for fn, w in weights.items():
        pm = fs[fn]["positive"]["mean"]; ps = fs[fn]["positive"]["std"] + 1e-8
        nm = fs[fn]["negative"]["mean"]; ns = fs[fn]["negative"]["std"] + 1e-8
        v  = feat[fn]

        if fn in INVERTED_FEATURES:
            # Swap: closer to negative mean = tumour signal
            d_pos = abs(v - nm) / ns
            d_neg = abs(v - pm) / ps
        else:
            d_pos = abs(v - pm) / ps
            d_neg = abs(v - nm) / ns

        score += w * max(1.0/(1.0+d_pos) - 0.5/(1.0+d_neg), 0)

    return float(np.clip(score, 0, 1))


def calibrate(data_dir: Path, max_per_class: int = 500):
    logger.info(f"\n{'='*55}\nCALIBRATION MODE\nDataset: {data_dir}\n{'='*55}\n")
    pos_files,neg_files = scan_dataset(data_dir)
    if not pos_files: logger.error("❌ No positive images found"); sys.exit(1)
    if not neg_files: logger.error("❌ No negative images found"); sys.exit(1)
    logger.info(f"\nTotal → Positive: {len(pos_files)}  Negative: {len(neg_files)}")

    import random; random.seed(42)
    # Always balance classes — sample same number from each
    # This prevents a large negative set from dominating calibration
    n = min(len(pos_files), len(neg_files), max_per_class)
    pos_files = random.sample(pos_files, n)
    neg_files = random.sample(neg_files, n)
    logger.info(f"Balanced sampling: {n} images per class")

    def batch(files,label):
        out,failed=[],0
        for i,f in enumerate(files):
            feat=extract_features(f)
            if feat: out.append(feat)
            else:    failed+=1
            if (i+1)%50==0 or (i+1)==len(files):
                logger.info(f"  {label}: {i+1}/{len(files)} done ({failed} failed)")
        logger.info(f"  {label} complete: {len(out)} usable\n")
        return out

    logger.info(f"Extracting POSITIVE features ({len(pos_files)} images)...")
    pos_feats = batch(pos_files,"POSITIVE")
    logger.info(f"Extracting NEGATIVE features ({len(neg_files)} images)...")
    neg_feats = batch(neg_files,"NEGATIVE")
    if len(pos_feats)<5 or len(neg_feats)<5:
        logger.error("Too few usable images."); sys.exit(1)

    feat_names=["n_blobs","heterogeneity","intensity_dev",
                "bright_pct","edge_density","contrast","roi_std"]

    def stats(feats,key):
        vals=[f[key] for f in feats]
        return {"mean":float(np.mean(vals)),"std":float(np.std(vals)),
                "p25":float(np.percentile(vals,25)),"p50":float(np.percentile(vals,50)),
                "p75":float(np.percentile(vals,75)),"p90":float(np.percentile(vals,90)),
                "min":float(np.min(vals)),"max":float(np.max(vals))}

    logger.info(f"\n{'─'*65}")
    logger.info(f"{'Feature':<18} {'POS mean':>10} {'NEG mean':>10} {'Sep':>8} {'Inverted':>10}")
    logger.info(f"{'─'*65}")

    feature_stats={}
    raw_seps={}
    for fn in feat_names:
        ps=stats(pos_feats,fn); ns=stats(neg_feats,fn)
        sep=abs(ps["mean"]-ns["mean"])/(ps["std"]+ns["std"]+1e-8)
        feature_stats[fn]={"positive":ps,"negative":ns,"separation":round(sep,4)}
        raw_seps[fn]=sep
        inv="YES" if fn in INVERTED_FEATURES else ""
        logger.info(f"{fn:<18} {ps['mean']:>10.4f} {ns['mean']:>10.4f} {sep:>8.4f} {inv:>10}")

    # ── Auto-detect inverted features from data ───────────────────────────────
    auto_inverted = set()
    for fn in feat_names:
        pm=feature_stats[fn]["positive"]["mean"]
        nm=feature_stats[fn]["negative"]["mean"]
        if nm > pm:
            auto_inverted.add(fn)
            logger.info(f"  ⚠️  '{fn}' is inverted (NEG mean {nm:.4f} > POS mean {pm:.4f})")

    # ── Use fixed reliable weights based on your original dataset ─────────────
    # n_blobs and contrast are the most reliable features across datasets.
    # heterogeneity and roi_std flip between datasets so get low weight.
    WEIGHTS = {
        "contrast":      0.30,   # strongest: tumour tissue is denser
        "n_blobs":       0.25,   # strong: focal hyperdense regions
        "bright_pct":    0.15,   # bright focal pixels
        "edge_density":  0.12,   # irregular tissue boundaries
        "intensity_dev": 0.10,   # intensity deviation
        "heterogeneity": 0.05,   # unreliable across datasets
        "roi_std":       0.03,   # unreliable across datasets
    }
    logger.info(f"\nWeights (fixed reliable): {WEIGHTS}")

    # ── Find optimal threshold with auto-inverted features ────────────────────
    def score_with_inv(feat, inv_set):
        s=0.0
        for fn,w in WEIGHTS.items():
            pm=feature_stats[fn]["positive"]["mean"]; ps2=feature_stats[fn]["positive"]["std"]+1e-8
            nm=feature_stats[fn]["negative"]["mean"]; ns2=feature_stats[fn]["negative"]["std"]+1e-8
            v=feat[fn]
            if fn in inv_set:
                d_pos=abs(v-nm)/ns2; d_neg=abs(v-pm)/ps2
            else:
                d_pos=abs(v-pm)/ps2; d_neg=abs(v-nm)/ns2
            s+=w*max(1/(1+d_pos)-0.5/(1+d_neg),0)
        return float(np.clip(s,0,1))

    pos_scores=[score_with_inv(f,auto_inverted) for f in pos_feats]
    neg_scores=[score_with_inv(f,auto_inverted) for f in neg_feats]

    best_t,best_f1,best_m=0.5,0.0,{}
    for t in np.arange(0.02,0.98,0.005):
        tp=sum(1 for s in pos_scores if s>=t)
        fn2=sum(1 for s in pos_scores if s<t)
        fp=sum(1 for s in neg_scores if s>=t)
        tn=sum(1 for s in neg_scores if s<t)
        pr=tp/(tp+fp+1e-8); re=tp/(tp+fn2+1e-8)
        f1=2*pr*re/(pr+re+1e-8); ac=(tp+tn)/(tp+tn+fp+fn2+1e-8)
        if f1>best_f1:
            best_f1,best_t=f1,float(t)
            best_m={"accuracy":ac,"precision":pr,"recall":re,"f1":f1,
                    "tp":tp,"tn":tn,"fp":fp,"fn":fn2}

    logger.info(f"\n{'─'*55}")
    logger.info(f"✅ Optimal Threshold : {best_t:.3f}")
    logger.info(f"   Accuracy          : {best_m['accuracy']*100:.1f}%")
    logger.info(f"   Precision         : {best_m['precision']*100:.1f}%")
    logger.info(f"   Recall            : {best_m['recall']*100:.1f}%")
    logger.info(f"   F1 Score          : {best_m['f1']*100:.1f}%")
    logger.info(f"   TP={best_m['tp']}  TN={best_m['tn']}  FP={best_m['fp']}  FN={best_m['fn']}")
    logger.info(f"{'─'*55}")

    payload={
        "decision_threshold":  best_t,
        "feature_stats":       feature_stats,
        "calibration_metrics": best_m,
        "n_positive":          len(pos_feats),
        "n_negative":          len(neg_feats),
        "weights":             WEIGHTS,
        "inverted_features":   list(auto_inverted),
    }
    with open(THRESHOLDS_FILE,"w") as f:
        json.dump(payload,f,indent=2)
    logger.info(f"\n✅ Saved → {THRESHOLDS_FILE}")
    logger.info("   Restart Flask app — thresholds loaded automatically.\n")
    return payload


def validate(data_dir: Path):
    logger.info("\nVALIDATION MODE")
    if not THRESHOLDS_FILE.exists():
        logger.error("Run --calibrate first."); sys.exit(1)
    with open(THRESHOLDS_FILE) as f: th=json.load(f)
    fs=th["feature_stats"]; w=th["weights"]
    dt=th["decision_threshold"]
    inv_set=set(th.get("inverted_features",[]))

    pos_files,neg_files=scan_dataset(data_dir)
    import random; random.seed(99)
    if len(pos_files)>200: pos_files=random.sample(pos_files,200)
    if len(neg_files)>200: neg_files=random.sample(neg_files,200)

    def score(feat):
        s=0.0
        for fn,wt in w.items():
            pm=fs[fn]["positive"]["mean"]; ps=fs[fn]["positive"]["std"]+1e-8
            nm=fs[fn]["negative"]["mean"]; ns=fs[fn]["negative"]["std"]+1e-8
            v=feat[fn]
            if fn in inv_set: d_pos=abs(v-nm)/ns; d_neg=abs(v-pm)/ps
            else:              d_pos=abs(v-pm)/ps; d_neg=abs(v-nm)/ns
            s+=wt*max(1/(1+d_pos)-0.5/(1+d_neg),0)
        return float(np.clip(s,0,1))

    tp=tn=fp=fn2=0; fp_list=[]; fn_list=[]
    for f in pos_files:
        feat=extract_features(f)
        if feat is None: continue
        if score(feat)>=dt: tp+=1
        else: fn2+=1; fn_list.append(f.name)
    for f in neg_files:
        feat=extract_features(f)
        if feat is None: continue
        if score(feat)<dt: tn+=1
        else: fp+=1; fp_list.append(f.name)

    total=tp+tn+fp+fn2
    acc=(tp+tn)/total*100 if total else 0
    logger.info(f"\n{'─'*50}")
    logger.info(f"✅ Accuracy : {acc:.1f}%  ({tp+tn}/{total})")
    logger.info(f"   TP={tp}  TN={tn}  FP={fp}  FN={fn2}")
    if fp_list[:5]: logger.info(f"   False Positives: {fp_list[:5]}")
    if fn_list[:5]: logger.info(f"   False Negatives: {fn_list[:5]}")
    logger.info(f"{'─'*50}\n")


def test_image(image_path: str):
    feat=extract_features(Path(image_path))
    if feat is None: print("❌ Could not load image."); return
    if THRESHOLDS_FILE.exists():
        with open(THRESHOLDS_FILE) as f: th=json.load(f)
        fs=th["feature_stats"]; w=th["weights"]
        dt=th["decision_threshold"]
        inv_set=set(th.get("inverted_features",[]))
        s=0.0
        for fn,wt in w.items():
            pm=fs[fn]["positive"]["mean"]; ps=fs[fn]["positive"]["std"]+1e-8
            nm=fs[fn]["negative"]["mean"]; ns=fs[fn]["negative"]["std"]+1e-8
            v=feat[fn]
            if fn in inv_set: d_pos=abs(v-nm)/ns; d_neg=abs(v-pm)/ps
            else:              d_pos=abs(v-pm)/ps; d_neg=abs(v-nm)/ns
            s+=wt*max(1/(1+d_pos)-0.5/(1+d_neg),0)
        score=float(np.clip(s,0,1)); mode="calibrated"
    else:
        score=0.3; dt=0.38; mode="heuristic (run --calibrate first)"

    is_tumour  = score>=dt
    prediction = "Tumour Present" if is_tumour else "No Tumour Detected"
    icon       = "🔴" if is_tumour else "🟢"
    print(f"\n{'='*50}")
    print(f"  {icon} Prediction : {prediction}")
    print(f"     Confidence : {score*100:.1f}%")
    print(f"     Score      : {score:.4f}  (threshold={dt:.3f})")
    print(f"     Mode       : {mode}")
    print(f"{'='*50}")
    print("  Features:")
    for k,v in feat.items():
        print(f"    {k:<18} {v:.4f}")
    print()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description="Pancreatic Tumour Detector")
    parser.add_argument("--calibrate",     action="store_true")
    parser.add_argument("--validate",      action="store_true")
    parser.add_argument("--test",          action="store_true")
    parser.add_argument("--data_dir",      type=str, default=str(DATASET_ROOT))
    parser.add_argument("--image",         type=str, default="")
    parser.add_argument("--max_per_class", type=int, default=500)
    args=parser.parse_args()
    data_dir=Path(args.data_dir)

    if args.calibrate:   calibrate(data_dir,args.max_per_class)
    elif args.validate:  validate(data_dir)
    elif args.test:
        if not args.image: print("ERROR: --image required"); sys.exit(1)
        test_image(args.image)
    else:
        parser.print_help()
        print("\nQuick start:")
        print("  python pancreatic_tumor_detection/calibrate_and_predict.py --calibrate")
        print("  python pancreatic_tumor_detection/calibrate_and_predict.py --validate")
        print("  python pancreatic_tumor_detection/calibrate_and_predict.py --test --image path/to/scan.png")
