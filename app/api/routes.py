"""REST endpoints: health, model list and one-slice prediction."""
from __future__ import annotations

import logging

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.inference.postprocessing import encode_png_base64, overlay
from app.inference.predictor import PredictionResult, Predictor
from app.model.load_model import IMAGE_SIZE, ModelLoadError

from .health import health_response
from .schemas import DISCLAIMER, HealthResponse, ModelsResponse, PredictionResponse

logger = logging.getLogger(__name__)
router = APIRouter()


def _predictor(request: Request) -> Predictor:
    return request.app.state.predictor


def to_response(result: PredictionResult) -> PredictionResponse:
    return PredictionResponse(
        prediction="kidney_tumor_cyst_segmentation",
        model_name=result.model_name,
        image_size=IMAGE_SIZE,
        classes=result.stats,
        overlay_png=encode_png_base64(overlay(result.image, result.pred)),
        mask_png=encode_png_base64(result.pred),
        processing_time=f"{result.seconds:.3f} sec",
        disclaimer=DISCLAIMER,
    )


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    return health_response(_predictor(request))


@router.get("/models", response_model=ModelsResponse)
def models(request: Request) -> ModelsResponse:
    predictor = _predictor(request)
    return ModelsResponse(models=predictor.models, default=predictor.default_model)


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    request: Request,
    image: UploadFile = File(...),
    model: str | None = Form(None),
) -> PredictionResponse:
    predictor = _predictor(request)
    if not predictor.available:
        raise HTTPException(status_code=503, detail=predictor.load_error or "No model is loaded.")
    content = await image.read()
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(content) > predictor.settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="The uploaded image exceeds the size limit.")
    try:
        result = await run_in_threadpool(predictor.predict, content, model)
    except ValueError as error:  # unreadable image or unknown model name
        raise HTTPException(status_code=400, detail=str(error)) from error
    except ModelLoadError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        logger.exception("prediction_failed")
        raise HTTPException(status_code=500, detail="Prediction failed. See the service logs.") from error
    return to_response(result)
