"""
Data Augmentation Pipeline for CT Scan Images.
All augmentations operate on (H, W) numpy arrays.
"""

import random
import numpy as np
import cv2
from typing import Tuple, Optional


class Augmentor:
    """Composable augmentation pipeline for CT slices."""

    def __init__(self,
                 rotation_range: float = 15.0,
                 flip_horizontal: bool = True,
                 flip_vertical: bool = False,
                 shift_range: float = 0.1,
                 scale_range: Tuple[float, float] = (0.9, 1.1),
                 brightness_range: float = 0.1,
                 noise_std: float = 0.02,
                 elastic_alpha: float = 40.0,
                 elastic_sigma: float = 4.0,
                 p: float = 0.5):
        self.rotation_range  = rotation_range
        self.flip_horizontal = flip_horizontal
        self.flip_vertical   = flip_vertical
        self.shift_range     = shift_range
        self.scale_range     = scale_range
        self.brightness_range = brightness_range
        self.noise_std       = noise_std
        self.elastic_alpha   = elastic_alpha
        self.elastic_sigma   = elastic_sigma
        self.p               = p   # probability of applying each transform

    def _maybe(self) -> bool:
        return random.random() < self.p

    # ── Individual Transforms ─────────────────────────────────────────────

    def rotate(self, img: np.ndarray, mask: Optional[np.ndarray] = None):
        angle = random.uniform(-self.rotation_range, self.rotation_range)
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img_out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT_101)
        if mask is not None:
            mask_out = cv2.warpAffine(mask.astype(np.float32), M, (w, h),
                                       flags=cv2.INTER_NEAREST,
                                       borderMode=cv2.BORDER_CONSTANT)
            return img_out, mask_out.astype(mask.dtype)
        return img_out

    def flip(self, img: np.ndarray, mask: Optional[np.ndarray] = None):
        code = None
        if self.flip_horizontal and self._maybe():
            code = 1
        if self.flip_vertical and self._maybe():
            code = 0 if code is None else -1
        if code is None:
            return (img, mask) if mask is not None else img
        img_out  = cv2.flip(img, code)
        if mask is not None:
            return img_out, cv2.flip(mask, code)
        return img_out

    def shift(self, img: np.ndarray, mask: Optional[np.ndarray] = None):
        h, w = img.shape[:2]
        tx = random.uniform(-self.shift_range, self.shift_range) * w
        ty = random.uniform(-self.shift_range, self.shift_range) * h
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        img_out = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        if mask is not None:
            mask_out = cv2.warpAffine(mask.astype(np.float32), M, (w, h),
                                       flags=cv2.INTER_NEAREST,
                                       borderMode=cv2.BORDER_CONSTANT)
            return img_out, mask_out.astype(mask.dtype)
        return img_out

    def scale(self, img: np.ndarray, mask: Optional[np.ndarray] = None):
        factor = random.uniform(*self.scale_range)
        h, w = img.shape[:2]
        nh, nw = int(h * factor), int(w * factor)
        scaled = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        # Centre crop or pad back to original size
        img_out = _centre_crop_or_pad(scaled, h, w)
        if mask is not None:
            scaled_m = cv2.resize(mask.astype(np.float32), (nw, nh),
                                   interpolation=cv2.INTER_NEAREST)
            mask_out = _centre_crop_or_pad(scaled_m, h, w).astype(mask.dtype)
            return img_out, mask_out
        return img_out

    def brightness_jitter(self, img: np.ndarray):
        delta = random.uniform(-self.brightness_range, self.brightness_range)
        return np.clip(img + delta, 0.0, 1.0)

    def add_noise(self, img: np.ndarray):
        noise = np.random.normal(0, self.noise_std, img.shape).astype(np.float32)
        return np.clip(img + noise, 0.0, 1.0)

    def elastic_deformation(self, img: np.ndarray, mask: Optional[np.ndarray] = None):
        """Elastic deformation for improved generalisation."""
        h, w = img.shape[:2]
        dx = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1).astype(np.float32),
                               (0, 0), self.elastic_sigma) * self.elastic_alpha
        dy = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1).astype(np.float32),
                               (0, 0), self.elastic_sigma) * self.elastic_alpha
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (x + dx).astype(np.float32)
        map_y = (y + dy).astype(np.float32)
        img_out = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
        if mask is not None:
            mask_out = cv2.remap(mask.astype(np.float32), map_x, map_y,
                                  interpolation=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT).astype(mask.dtype)
            return img_out, mask_out
        return img_out

    # ── Full Pipeline ─────────────────────────────────────────────────────

    def __call__(self, img: np.ndarray,
                 mask: Optional[np.ndarray] = None):
        """
        Apply random augmentations.

        Args:
            img:  (H, W) float32 normalised image
            mask: (H, W) optional binary segmentation mask

        Returns:
            Augmented (img, mask) or just img if mask is None.
        """
        has_mask = mask is not None

        if self._maybe():
            result = self.rotate(img, mask)
            img, mask = result if has_mask else (result, None)

        if self._maybe():
            result = self.flip(img, mask)
            img, mask = result if has_mask else (result, None)

        if self._maybe():
            result = self.shift(img, mask)
            img, mask = result if has_mask else (result, None)

        if self._maybe():
            result = self.scale(img, mask)
            img, mask = result if has_mask else (result, None)

        if self._maybe():
            img = self.brightness_jitter(img)

        if self._maybe():
            img = self.add_noise(img)

        if self._maybe():
            result = self.elastic_deformation(img, mask)
            img, mask = result if has_mask else (result, None)

        if has_mask:
            return img, mask
        return img


# ── Helpers ───────────────────────────────────────────────────────────────────

def _centre_crop_or_pad(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    h, w = img.shape[:2]
    # Crop if larger
    if h > target_h:
        start = (h - target_h) // 2
        img = img[start: start + target_h, :]
    if w > target_w:
        start = (w - target_w) // 2
        img = img[:, start: start + target_w]
    # Pad if smaller
    pad_h = max(0, target_h - img.shape[0])
    pad_w = max(0, target_w - img.shape[1])
    if pad_h or pad_w:
        img = np.pad(img,
                     ((pad_h // 2, pad_h - pad_h // 2),
                      (pad_w // 2, pad_w - pad_w // 2)),
                     mode='reflect')
    return img
