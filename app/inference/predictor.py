"""Prediction facade: holds the loaded models and runs a slice through one of them."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from app.config.settings import Settings
from app.model.load_model import IMAGE_SIZE, ModelLoadError, ModelRegistry

from .postprocessing import class_stats
from .preprocessing import decode_gray, to_model_input


class UnknownModelError(ValueError):
    """The requested model name is not loaded."""


@dataclass(frozen=True)
class PredictionResult:
    model_name: str
    image: np.ndarray      # float32 HxW in 0..1 (the 256x256 slice the model saw)
    pred: np.ndarray       # uint8 HxW class ids: 0 background, 1 kidney, 2 tumor, 3 cyst
    stats: dict
    seconds: float


class Predictor:
    """Loads all available weights exactly once and keeps them in memory."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.registry: ModelRegistry | None = None
        self.load_error: str | None = None

    def start(self) -> None:
        try:
            registry = ModelRegistry(self.settings.weights_dir, self.settings.device)
            registry.load_all()
        except ModelLoadError as error:
            self.registry = None
            self.load_error = str(error)
            return
        self.registry = registry
        if registry.models:
            self.load_error = None
        else:
            details = "; ".join(f"{name}: {msg}" for name, msg in registry.errors.items())
            self.load_error = (
                f"No model weights could be loaded from {self.settings.weights_dir}. {details}"
            )

    @property
    def available(self) -> bool:
        return bool(self.registry and self.registry.models)

    @property
    def models(self) -> list[str]:
        return self.registry.names if self.registry else []

    @property
    def default_model(self) -> str | None:
        if not self.models:
            return None
        if self.settings.default_model in self.models:
            return self.settings.default_model
        return self.models[0]

    def predict(self, content: bytes, model_name: str | None = None) -> PredictionResult:
        return self.predict_array(decode_gray(content), model_name)

    def predict_array(self, gray: np.ndarray, model_name: str | None = None) -> PredictionResult:
        if not self.available or self.registry is None:
            raise ModelLoadError(self.load_error or "No model is loaded.")
        name = model_name or self.default_model
        if name not in self.registry.models:
            raise UnknownModelError(f"Model '{name}' is not available. Available: {', '.join(self.models)}")
        started = time.perf_counter()
        image = to_model_input(gray, IMAGE_SIZE)
        tensor = torch.from_numpy(image)[None, None].to(self.registry.device)
        net = self.registry.models[name]
        with torch.inference_mode():
            # Flip averaging: the prediction for the slice and for its mirror image are averaged.
            probs = torch.softmax(net(tensor), 1)
            probs = (probs + torch.softmax(net(tensor.flip(-1)), 1).flip(-1)) / 2
        pred = probs.argmax(1)[0].cpu().numpy().astype(np.uint8)
        return PredictionResult(
            model_name=name,
            image=image,
            pred=pred,
            stats=class_stats(pred),
            seconds=time.perf_counter() - started,
        )
