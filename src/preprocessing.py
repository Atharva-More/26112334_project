"""
Image loading and enhancement.

* load_image: robust reading of phone/scanner output - JPEG/PNG, phone 'MPO' JPEGs, EXIF rotation
  (OpenCV applies it), falls back to Pillow for formats OpenCV cannot decode; greyscale -> 3 channels.
  Very large photos are downscaled (long side <= MAX_SIDE): registration works at ~1800 px and the
  template frame is ~300 dpi, so extra pixels only cost time and memory.
* normalise_illumination: divide by a heavily blurred background so shadows and lighting gradients
  vanish (paper -> ~240); used by registration and bubble reading.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MAX_SIDE = 4000


def load_image(path: str | Path, max_side: int = MAX_SIDE) -> np.ndarray | None:
    path = str(path)
    img = cv2.imread(path, cv2.IMREAD_COLOR)  # applies EXIF orientation
    if img is None:
        try:
            from PIL import Image, ImageOps
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                img = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        except Exception:
            return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    s = max_side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def normalise_illumination(gray: np.ndarray, sigma: float = 25) -> np.ndarray:
    g = gray.astype(np.float32) + 1
    bg = cv2.GaussianBlur(g, (0, 0), sigma)
    return np.clip(g / bg * 240, 0, 255).astype(np.uint8)
