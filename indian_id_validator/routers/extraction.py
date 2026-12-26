"""Field detection, OCR, and end-to-end ID extraction endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request

from ..config import Settings
from ..dependencies import ProcessOptions, get_service, get_settings, read_upload_bytes
from ..preprocessing import decode_base64_image
from ..schemas import (
    Base64ProcessRequest,
    DetectionModelName,
    DetectResponse,
    OCRRegionResponse,
    ProcessResponse,
)
from ..service import IDValidatorService

router = APIRouter(prefix="/api/v1", tags=["Extraction & OCR"])


@router.post(
    "/process",
    response_model=ProcessResponse,
    summary="Auto-classify, detect fields, extract OCR text, and validate",
)
async def process_upload(
    request: Request,
    image_bytes: bytes = Depends(read_upload_bytes),
    model_name: DetectionModelName | None = Query(
        default=None,
        description="Optional explicit model name; skips Id_Classifier when provided.",
    ),
    options: ProcessOptions = Depends(),
    service: IDValidatorService = Depends(get_service),
) -> ProcessResponse:
    result = await service.process(
        image_bytes,
        model_name=model_name.value if model_name else None,
        conf_threshold=options.conf_threshold,
        preprocess=options.preprocess,
        validate_fields=options.validate_fields,
        include_boxes=options.include_boxes,
        include_annotated_image=options.include_annotated_image,
        request_id=getattr(request.state, "request_id", None),
    )
    return ProcessResponse(**result)


@router.post(
    "/process/base64",
    response_model=ProcessResponse,
    summary="Process a base64-encoded ID image JSON payload",
)
async def process_base64(
    request: Request,
    payload: Base64ProcessRequest,
    settings: Settings = Depends(get_settings),
    service: IDValidatorService = Depends(get_service),
) -> ProcessResponse:
    image = decode_base64_image(payload.image_base64, max_bytes=settings.max_upload_bytes)
    result = await service.process(
        image,
        model_name=payload.model_name.value if payload.model_name else None,
        conf_threshold=payload.conf_threshold,
        preprocess=payload.preprocess,
        validate_fields=payload.validate_fields,
        include_boxes=payload.include_boxes,
        include_annotated_image=payload.include_annotated_image,
        request_id=getattr(request.state, "request_id", None),
    )
    return ProcessResponse(**result)


@router.post(
    "/process/{doc_model}",
    response_model=ProcessResponse,
    summary="Process an ID image with an explicit document model",
)
async def process_specific_model(
    request: Request,
    doc_model: DetectionModelName,
    image_bytes: bytes = Depends(read_upload_bytes),
    options: ProcessOptions = Depends(),
    service: IDValidatorService = Depends(get_service),
) -> ProcessResponse:
    result = await service.process(
        image_bytes,
        model_name=doc_model.value,
        conf_threshold=options.conf_threshold,
        preprocess=options.preprocess,
        validate_fields=options.validate_fields,
        include_boxes=options.include_boxes,
        include_annotated_image=options.include_annotated_image,
        request_id=getattr(request.state, "request_id", None),
    )
    return ProcessResponse(**result)


@router.post(
    "/detect",
    response_model=DetectResponse,
    summary="Detect ID field bounding boxes only (without OCR)",
)
async def detect_fields_only(
    image_bytes: bytes = Depends(read_upload_bytes),
    model_name: DetectionModelName | None = Query(
        default=None,
        description="Optional explicit model name; auto-classifies when omitted.",
    ),
    conf_threshold: float | None = Query(default=None, ge=0.01, le=1.0),
    service: IDValidatorService = Depends(get_service),
) -> DetectResponse:
    result = await service.detect(
        image_bytes,
        model_name=model_name.value if model_name else None,
        conf_threshold=conf_threshold,
    )
    return DetectResponse(**result)


@router.post(
    "/ocr",
    response_model=OCRRegionResponse,
    summary="Run standalone preprocessing and PaddleOCR on a cropped ID field or image",
)
async def ocr_region(
    image_bytes: bytes = Depends(read_upload_bytes),
    preprocess: bool = Query(default=True),
    scale: int = Query(default=2, ge=1, le=4),
    service: IDValidatorService = Depends(get_service),
) -> OCRRegionResponse:
    result = await service.extract_text(image_bytes, preprocess=preprocess, scale=scale)
    return OCRRegionResponse(**result)
