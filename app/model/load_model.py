"""Build the FAU-Net variants and load their trained weights once at startup."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .model import FAUNet
from .fau_resnet import FAUResNet34
from .resunet import ResNet34UNet

logger = logging.getLogger(__name__)

IMAGE_SIZE = 256
N_CLASSES = 4

# Which paper modules each trained run was built with. The weights only load into
# a model built with the same switches, because disabled modules are nn.Identity().
VARIANTS: dict[str, dict[str, bool]] = {
    "full_v2": dict(use_cca=True, use_mff=True, use_sam=True),   # retrained: augmentation + Dice loss
    "full_cos": dict(use_cca=True, use_mff=True, use_sam=True),
    "baseline_cos": dict(use_cca=False, use_mff=False, use_sam=False),
    "cca_cos": dict(use_cca=True, use_mff=False, use_sam=False),
    "cca_mff_cos": dict(use_cca=True, use_mff=True, use_sam=False),
}


# Order shown to the user.
#   fau_resnet34 : FAU-Net modules (CCA, MFF, SAM) on a pretrained ResNet34 encoder (default)
#   v3           : the same backbone without the FAU modules
#   the rest     : the FAU-Net replication variants
MODEL_ORDER: list[str] = ["fau_resnet34", "v3", "full_v2", "full_cos", "baseline_cos", "cca_cos", "cca_mff_cos"]


class ModelLoadError(RuntimeError):
    """Raised when a model or its weights cannot be loaded safely."""


def resolve_device(requested: str) -> torch.device:
    requested = (requested or "cpu").lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ModelLoadError("DEVICE=cuda was requested but CUDA is not available.")
    return torch.device(requested)


def build_model(name: str) -> nn.Module:
    if name == "fau_resnet34":
        return FAUResNet34(n_classes=N_CLASSES)
    if name == "v3":
        return ResNet34UNet(n_classes=N_CLASSES)
    if name not in VARIANTS:
        raise ModelLoadError(f"Unknown model '{name}'. Known models: {', '.join(MODEL_ORDER)}")
    return FAUNet(in_ch=1, n_classes=N_CLASSES, base=32, **VARIANTS[name])


def _extract_state_dict(checkpoint: Any) -> dict:
    """Accept a plain state_dict (our best.pt) or a dict that wraps one."""
    if isinstance(checkpoint, dict):
        for key in ("model_state", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    return checkpoint


def load_weights(name: str, path: Path, device: torch.device) -> nn.Module:
    model = build_model(name).to(device)
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # very old torch without weights_only
        checkpoint = torch.load(path, map_location=device)
    except Exception as error:
        raise ModelLoadError(f"{name}: could not read '{path.name}': {error}") from error
    try:
        model.load_state_dict(_extract_state_dict(checkpoint))
    except (RuntimeError, ValueError, TypeError, AttributeError) as error:
        raise ModelLoadError(f"{name}: weights do not match this architecture: {error}") from error
    model.eval()
    return model


class ModelRegistry:
    """Loads every available `<name>.pt` found in the weights folder, once."""

    def __init__(self, weights_dir: Path, device_name: str) -> None:
        self.weights_dir = Path(weights_dir)
        self.device = resolve_device(device_name)
        self.models: dict[str, nn.Module] = {}
        self.errors: dict[str, str] = {}

    def load_all(self) -> None:
        for name in MODEL_ORDER:
            path = self.weights_dir / f"{name}.pt"
            if not path.is_file():
                self.errors[name] = f"file not found: {path.name}"
                continue
            try:
                self.models[name] = load_weights(name, path, self.device)
                logger.info("model_loaded name=%s path=%s device=%s", name, path, self.device)
            except ModelLoadError as error:
                self.errors[name] = str(error)
                logger.error("model_failed %s", error)

    @property
    def names(self) -> list[str]:
        return [name for name in MODEL_ORDER if name in self.models]
