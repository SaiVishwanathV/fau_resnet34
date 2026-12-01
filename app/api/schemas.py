"""Public API response schemas."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from app.constants import DISCLAIMER  # noqa: F401


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    status: str
    models_loaded: list[str]
    default_model: str | None = None
    detail: str | None = None


class ModelsResponse(BaseModel):
    models: list[str]
    default: str | None = None


class ClassStat(BaseModel):
    pixels: int
    percent_of_slice: float
    found: bool


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    prediction: str
    model_name: str
    image_size: int
    classes: dict[str, ClassStat]
    overlay_png: str   # base64 PNG: the CT slice with kidney/tumor/cyst coloured on it
    mask_png: str      # base64 PNG: class ids per pixel (0 background, 1 kidney, 2 tumor, 3 cyst)
    processing_time: str
    disclaimer: str
