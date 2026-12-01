"""Health response construction."""
from __future__ import annotations

from app.inference.predictor import Predictor

from .schemas import HealthResponse


def health_response(predictor: Predictor) -> HealthResponse:
    if predictor.available:
        return HealthResponse(
            status="healthy",
            models_loaded=predictor.models,
            default_model=predictor.default_model,
        )
    return HealthResponse(
        status="degraded",
        models_loaded=[],
        detail=predictor.load_error or "Models have not been loaded.",
    )
