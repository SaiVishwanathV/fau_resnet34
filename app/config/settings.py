"""Runtime configuration read from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _flag(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    weights_dir: Path
    default_model: str
    device: str
    log_level: str
    max_upload_bytes: int
    enable_ui: bool = True

    @classmethod
    def from_environment(cls) -> "Settings":
        try:
            from dotenv import load_dotenv

            load_dotenv(PROJECT_ROOT / ".env")
        except ImportError:  # python-dotenv is optional
            pass
        weights_dir = Path(os.getenv("WEIGHTS_DIR", "app/model/weights")).expanduser()
        if not weights_dir.is_absolute():
            weights_dir = PROJECT_ROOT / weights_dir
        return cls(
            weights_dir=weights_dir,
            default_model=os.getenv("DEFAULT_MODEL", "fau_resnet34"),
            device=os.getenv("DEVICE", "cpu").lower(),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            max_upload_bytes=int(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024,
            enable_ui=_flag("ENABLE_UI", True),
        )
