"""Colour overlays, per-class statistics and PNG encoding for results."""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

CLASS_NAMES = {1: "kidney", 2: "tumor", 3: "cyst"}
CLASS_COLORS = {1: (31, 181, 232), 2: (255, 212, 0), 3: (232, 33, 42)}  # blue, yellow, red


def overlay(image01: np.ndarray, pred: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Blend the predicted classes over the grayscale slice. Returns uint8 HxWx3."""
    base = (np.stack([image01] * 3, axis=-1) * 255.0).astype(np.float32)
    out = base.copy()
    for class_id, color in CLASS_COLORS.items():
        mask = pred == class_id
        out[mask] = (1 - alpha) * base[mask] + alpha * np.asarray(color, dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def class_stats(pred: np.ndarray) -> dict[str, dict]:
    """Pixel count, share of the slice and found/not-found for each foreground class."""
    total = int(pred.size)
    stats: dict[str, dict] = {}
    for class_id, name in CLASS_NAMES.items():
        pixels = int((pred == class_id).sum())
        stats[name] = {
            "pixels": pixels,
            "percent_of_slice": round(100.0 * pixels / total, 2) if total else 0.0,
            "found": pixels > 0,
        }
    return stats


def encode_png_base64(array: np.ndarray) -> str:
    """Encode a uint8 2D or HxWx3 array as a base64 PNG string."""
    buffer = io.BytesIO()
    Image.fromarray(array.astype(np.uint8)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")
