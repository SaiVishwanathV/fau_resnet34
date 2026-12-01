"""Application factory: builds the FastAPI app, loads the models, serves the page."""
from __future__ import annotations

import logging

from fastapi import FastAPI

from app.api.routes import router
from app.config import Settings
from app.inference.predictor import Predictor
from app.utils.logging import configure_logging


def create_app(settings: Settings | None = None) -> FastAPI:
    runtime = settings or Settings.from_environment()
    configure_logging(runtime.log_level)
    logger = logging.getLogger(__name__)

    # Weights are loaded once, here, and kept in memory for every request.
    predictor = Predictor(runtime)
    predictor.start()
    if predictor.available:
        logger.info("models_ready names=%s default=%s", predictor.models, predictor.default_model)
    else:
        logger.error("no_models_loaded detail=%s", predictor.load_error)

    application = FastAPI(title="FAU-Net Kidney CT Segmentation Service", version="1.0.0")
    application.state.predictor = predictor
    application.include_router(router)

    if runtime.enable_ui:
        from fastapi.responses import HTMLResponse

        from app.ui.page import render_index

        @application.get("/", response_class=HTMLResponse, include_in_schema=False)
        def index_page() -> str:
            return render_index()

    else:

        @application.get("/")
        def index() -> dict:
            return {"service": "faunet-kidney-segmentation", "docs": "/docs", "health": "/health"}

    return application
