"""System, health, and model registry inspection/preload endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..config import Settings
from ..dependencies import get_registry, get_service, get_settings
from ..models_registry import ModelRegistry
from ..schemas import (
    HealthResponse,
    ModelsListResponse,
    PreloadRequest,
    PreloadResponse,
)
from ..service import IDValidatorService

router = APIRouter(tags=["System & Models"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
async def health_check(
    settings: Settings = Depends(get_settings),
    registry: ModelRegistry = Depends(get_registry),
) -> HealthResponse:
    status = registry.status()
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        configured_models=status["configured_models"],
        loaded_models=status["loaded_models"],
        ocr_loaded=status["ocr_loaded"],
    )


@router.get("/ready", summary="Readiness probe")
async def readiness_check(registry: ModelRegistry = Depends(get_registry)) -> dict[str, object]:
    status = registry.status()
    return {
        "ready": True,
        "loaded_models": status["loaded_models"],
        "ocr_loaded": status["ocr_loaded"],
    }


@router.get(
    "/api/v1/models",
    response_model=ModelsListResponse,
    summary="List configured YOLO models and document mappings",
)
async def list_models(registry: ModelRegistry = Depends(get_registry)) -> ModelsListResponse:
    return ModelsListResponse(
        models=registry.list_models(),
        doc_type_to_model=registry.doc_type_to_model,
    )


@router.post(
    "/api/v1/models/preload",
    response_model=PreloadResponse,
    summary="Warm up YOLO models and/or PaddleOCR into memory asynchronously",
)
async def preload_models(
    payload: PreloadRequest,
    service: IDValidatorService = Depends(get_service),
) -> PreloadResponse:
    result = await service.preload(payload.models, include_ocr=payload.include_ocr)
    return PreloadResponse(**result)
