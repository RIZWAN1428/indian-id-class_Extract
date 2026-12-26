"""Document classification endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from ..config import Settings
from ..dependencies import get_service, get_settings, read_upload_bytes
from ..preprocessing import decode_base64_image
from ..schemas import Base64ClassifyRequest, ClassifyResponse
from ..service import IDValidatorService

router = APIRouter(prefix="/api/v1", tags=["Classification"])


@router.post(
    "/classify",
    response_model=ClassifyResponse,
    summary="Classify Indian ID document type from uploaded image",
)
async def classify_upload(
    image_bytes: bytes = Depends(read_upload_bytes),
    top_k: int = Query(default=5, ge=1, le=10),
    service: IDValidatorService = Depends(get_service),
) -> ClassifyResponse:
    result = await service.classify(image_bytes, top_k=top_k)
    return ClassifyResponse(**result)


@router.post(
    "/classify/base64",
    response_model=ClassifyResponse,
    summary="Classify Indian ID document type from base64 JSON payload",
)
async def classify_base64(
    payload: Base64ClassifyRequest,
    settings: Settings = Depends(get_settings),
    service: IDValidatorService = Depends(get_service),
) -> ClassifyResponse:
    image = decode_base64_image(payload.image_base64, max_bytes=settings.max_upload_bytes)
    result = await service.classify(image, top_k=payload.top_k)
    return ClassifyResponse(**result)
