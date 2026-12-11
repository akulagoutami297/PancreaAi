"""
Preprocessing Pipeline for CT Scan Images.
Supports DICOM, NIfTI, PNG, JPG inputs.
"""

import os
import io
import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import cv2

logger = logging.getLogger(__name__)

# Optional heavy imports — handled gracefully
try:
    import pydicom
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False
    logger.warning("pydicom not installed — DICOM support disabled.")

try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False
    logger.warning("SimpleITK not installed — NIfTI support disabled.")

try:
    import nibabel as nib
    HAS_NIBABEL = True
except ImportError:
    HAS_NIBABEL = False
    logger.warning("nibabel not installed — NIfTI support via nibabel disabled.")


# ── Constants ─────────────────────────────────────────────────────────────────
HU_MIN   = -200   # Soft tissue lower bound
HU_MAX   =  250   # Soft tissue upper bound
IMG_SIZE = (256, 256)
GAUSSIAN_SIGMA = 1.0


# ── Format Loaders ────────────────────────────────────────────────────────────

def load_dicom(path: str) -> np.ndarray:
    """Load a DICOM file and return the pixel array in HU."""
    if not HAS_PYDICOM:
        raise RuntimeError("pydicom is required to read DICOM files.")
    ds = pydicom.dcmread(path)
    image = ds.pixel_array.astype(np.float32)
    # Apply rescale slope/intercept to get HU values
    slope     = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))
    return image * slope + intercept


def load_nifti(path: str) -> np.ndarray:
    """Load a NIfTI volume and return the first 2D slice (or middle slice)."""
    if HAS_SITK:
        img   = sitk.ReadImage(path)
        array = sitk.GetArrayFromImage(img).astype(np.float32)
    elif HAS_NIBABEL:
        nii   = nib.load(path)
        array = nii.get_fdata().astype(np.float32)
    else:
        raise RuntimeError("Install SimpleITK or nibabel for NIfTI support.")
    # Return middle axial slice for 3D volumes
    if array.ndim == 3:
        mid = array.shape[0] // 2
        return array[mid]
    return array


def load_standard_image(path: str) -> np.ndarray:
    """Load PNG or JPG as grayscale float array."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image at: {path}")
    return img.astype(np.float32)


def load_image(path: str) -> np.ndarray:
    """Auto-detect format and load image."""
    ext = Path(path).suffix.lower()
    if ext == ".dcm":
        return load_dicom(path)
    elif ext in (".nii", ".gz"):
        return load_nifti(path)
    elif ext in (".png", ".jpg", ".jpeg"):
        return load_standard_image(path)
    else:
        # Try OpenCV as fallback
        return load_standard_image(path)


# ── Preprocessing Steps ───────────────────────────────────────────────────────

def clip_hounsfield(image: np.ndarray,
                    hu_min: float = HU_MIN,
                    hu_max: float = HU_MAX) -> np.ndarray:
    """Clip pixel values to the soft-tissue HU window."""
    return np.clip(image, hu_min, hu_max)


def normalize(image: np.ndarray,
              vmin: Optional[float] = None,
              vmax: Optional[float] = None) -> np.ndarray:
    """Normalise to [0, 1]."""
    lo = vmin if vmin is not None else image.min()
    hi = vmax if vmax is not None else image.max()
    if hi - lo < 1e-8:
        return np.zeros_like(image)
    return (image - lo) / (hi - lo)


def remove_noise(image: np.ndarray, sigma: float = GAUSSIAN_SIGMA) -> np.ndarray:
    """Apply Gaussian blur for noise suppression."""
    ksize = max(3, int(sigma * 6) | 1)  # ensure odd kernel
    return cv2.GaussianBlur(image, (ksize, ksize), sigma)


def crop_roi(image: np.ndarray,
             roi_fraction: float = 0.6) -> Tuple[np.ndarray, Tuple]:
    """
    Crop the central region of interest (approximate pancreas area).
    Returns cropped image and (y1, y2, x1, x2) coordinates.
    """
    h, w = image.shape[:2]
    # Pancreas is roughly central-left in axial CT slices
    y1 = int(h * 0.3)
    y2 = int(h * 0.85)
    x1 = int(w * 0.2)
    x2 = int(w * 0.8)
    return image[y1:y2, x1:x2], (y1, y2, x1, x2)


def resize(image: np.ndarray, size: Tuple[int, int] = IMG_SIZE) -> np.ndarray:
    """Resize to target size using INTER_LINEAR."""
    return cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)


def to_tensor_format(image: np.ndarray) -> np.ndarray:
    """Add channel dimension → (1, H, W) float32 in [0,1]."""
    if image.ndim == 2:
        image = image[np.newaxis, ...]
    return image.astype(np.float32)


# ── Full Pipeline ─────────────────────────────────────────────────────────────

def preprocess(path: str,
               apply_roi_crop: bool = True,
               target_size: Tuple[int, int] = IMG_SIZE) -> np.ndarray:
    """
    End-to-end preprocessing pipeline.

    Steps:
      1. Load image (auto-detect format)
      2. Clip HU values
      3. Gaussian noise removal
      4. Optional ROI crop
      5. Resize to 256×256
      6. Normalise to [0,1]
      7. Add channel dim → (1, H, W)

    Returns: np.ndarray shape (1, H, W) float32
    """
    img = load_image(path)

    # HU clipping (only meaningful for CT; doesn't hurt PNG/JPG)
    img = clip_hounsfield(img)

    # Noise removal
    img = remove_noise(img)

    # ROI crop
    if apply_roi_crop:
        img, _ = crop_roi(img)

    # Resize
    img = resize(img, target_size)

    # Normalise
    img = normalize(img, vmin=HU_MIN, vmax=HU_MAX)

    # Tensor shape
    return to_tensor_format(img)


def preprocess_bytes(file_bytes: bytes,
                     filename: str,
                     apply_roi_crop: bool = True) -> np.ndarray:
    """Preprocess from raw bytes (for Flask file uploads)."""
    ext = Path(filename).suffix.lower()
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not decode uploaded image.")
    img = img.astype(np.float32)
    img = clip_hounsfield(img)
    img = remove_noise(img)
    if apply_roi_crop:
        img, _ = crop_roi(img)
    img = resize(img)
    img = normalize(img)
    return to_tensor_format(img)
