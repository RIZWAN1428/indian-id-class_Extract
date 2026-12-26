"""FastAPI ASGI application factory and lifespan wiring."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import Settings
from .exceptions import IndianIDValidatorError
from .jobs import JobManager
from .routers import (
    batch_router,
    classification_router,
    extraction_router,
    system_router,
)
from .schemas import ErrorResponse
from .service import IDValidatorService

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    service: IDValidatorService | None = None,
) -> FastAPI:
    """Create and configure a modular FastAPI ASGI application."""
    resolved_settings = settings or Settings.from_env()
    owns_service = service is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(
            level=getattr(logging, resolved_settings.log_level, logging.INFO),
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
        active_service = service or IDValidatorService(settings=resolved_settings)
        job_manager = JobManager(active_service)

        app.state.settings = resolved_settings
        app.state.service = active_service
        app.state.job_manager = job_manager

        if resolved_settings.preload_models or resolved_settings.preload_ocr:
            logger.info(
                "Preloading configured components: models=%s, ocr=%s",
                resolved_settings.preload_models,
                resolved_settings.preload_ocr,
            )
            await active_service.preload(
                resolved_settings.preload_models,
                include_ocr=resolved_settings.preload_ocr,
            )

        try:
            yield
        finally:
            await job_manager.shutdown()
            if owns_service:
                active_service.close()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Modular FastAPI + ASGI async service for classifying, detecting, "
            "extracting OCR text, and validating Indian ID documents "
            "(Aadhaar, PAN Card, Passport, Voter ID, Driving License)."
        ),
        lifespan=lifespan,
        responses={
            400: {"model": ErrorResponse},
            404: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = req_id
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response

    @app.exception_handler(IndianIDValidatorError)
    async def domain_error_handler(_request: Request, exc: IndianIDValidatorError) -> JSONResponse:
        payload = ErrorResponse(
            error_code=exc.error_code,
            message=exc.message,
            details=exc.details,
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.get("/", tags=["System & Models"], summary="API entry point")
    async def root() -> dict[str, object]:
        return {
            "service": resolved_settings.app_name,
            "version": resolved_settings.app_version,
            "docs": "/docs",
            "redoc": "/redoc",
            "health": "/health",
            "models": "/api/v1/models",
        }

    app.include_router(system_router)
    app.include_router(classification_router)
    app.include_router(extraction_router)
    app.include_router(batch_router)

    return app
