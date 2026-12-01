"""Tests for the image handling that does not need PyTorch."""
import base64
import io

import numpy as np
import pytest
from PIL import Image

from app.inference.postprocessing import class_stats, encode_png_base64, overlay
from app.inference.preprocessing import decode_gray, to_model_input


def png_bytes(array: np.ndarray, mode: str | None = None) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array, mode=mode).save(buffer, format="PNG")
    return buffer.getvalue()


def test_decode_gray_reads_rgb_png_as_2d() -> None:
    rgb = np.random.RandomState(0).randint(0, 255, (40, 50, 3), dtype=np.uint8)
    gray = decode_gray(png_bytes(rgb))
    assert gray.shape == (40, 50)
    assert gray.dtype == np.uint8


def test_decode_gray_scales_16_bit_png_to_8_bit() -> None:
    sixteen = np.full((10, 10), 65535, dtype=np.uint16)
    gray = decode_gray(png_bytes(sixteen))
    assert gray.max() == 255


def test_decode_gray_rejects_unreadable_bytes() -> None:
    with pytest.raises(ValueError):
        decode_gray(b"this is not an image")


def test_to_model_input_shape_and_range() -> None:
    gray = np.random.RandomState(1).randint(0, 255, (100, 80), dtype=np.uint8)
    x = to_model_input(gray, 256)
    assert x.shape == (256, 256)
    assert x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0


def test_overlay_colors_only_predicted_pixels() -> None:
    image = np.zeros((4, 4), dtype=np.float32)
    pred = np.zeros((4, 4), dtype=np.uint8)
    pred[0, 0] = 2  # tumor
    out = overlay(image, pred, alpha=1.0)
    assert tuple(out[0, 0]) == (255, 212, 0)
    assert tuple(out[3, 3]) == (0, 0, 0)


def test_class_stats_counts_pixels() -> None:
    pred = np.zeros((10, 10), dtype=np.uint8)
    pred[:5, :] = 1   # 50 kidney pixels
    pred[5, :2] = 3   # 2 cyst pixels
    stats = class_stats(pred)
    assert stats["kidney"]["pixels"] == 50 and stats["kidney"]["found"]
    assert stats["cyst"]["pixels"] == 2
    assert stats["tumor"]["found"] is False
    assert stats["kidney"]["percent_of_slice"] == 50.0


def test_encode_png_base64_round_trip() -> None:
    mask = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    decoded = np.asarray(Image.open(io.BytesIO(base64.b64decode(encode_png_base64(mask)))))
    assert (decoded == mask).all()
