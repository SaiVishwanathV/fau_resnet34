"""Turn an uploaded image into the 256x256 grayscale input the model was trained on.

The model expects a CT slice that was already windowed to the soft-tissue range
(-100 to 300 HU) and scaled to 0..1. Uploads must therefore be windowed PNG/JPG
slices; raw DICOM and un-windowed CT are not handled here.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

MAX_PIXELS = 50_000_000  # reject absurdly large uploads before decoding them fully


def decode_gray(content: bytes) -> np.ndarray:
    """Decode image bytes to a 2D uint8 grayscale array. Raises ValueError if unreadable."""
    try:
        image = Image.open(io.BytesIO(content))
        width, height = image.size
        if width * height > MAX_PIXELS:
            raise ValueError("The uploaded image is too large.")
        image.load()
        if image.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            values = np.asarray(image).astype(np.float64)
            top = 65535.0 if values.max() > 255 else 255.0
            return np.clip(values / top * 255.0, 0, 255).astype(np.uint8)
        return np.asarray(image.convert("L"), dtype=np.uint8)
    except ValueError:
        raise
    except Exception as error:  # PIL raises several different error types
        raise ValueError("The uploaded file is not a readable image.") from error


def to_model_input(gray: np.ndarray, size: int = 256) -> np.ndarray:
    """Resize to size x size and scale to float32 in 0..1."""
    if gray.ndim != 2:
        raise ValueError("Expected a single-channel image.")
    resized = Image.fromarray(gray.astype(np.uint8)).resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0
