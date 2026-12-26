"""FastAPI dependency providers for settings, services, and upload validation."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Depends, File, Query, Request, UploadFile

from .config import Settings
from .exceptions import InvalidImageError, PayloadTooLargeError
from .jobs import JobManager
from .models_registry import ModelRegistry
from .service import IDValidatorService


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_service(request: Request) -> IDValidatorService:
    return request.app.state.service


def get_registry(service: IDValidatorService = Depends(get_service)) -> ModelRegistry:
    return service.registry


def get_job_manager(request: Request) -> JobManager:
    return request.app.state.job_manager


@dataclass
class ProcessOptions:
    """Shared query parameters for end-to-end ID processing endpoints."""

    conf_threshold: float | None = Query(
        default=None,
        ge=0.01,
        le=1.0,
        description="YOLO detection confidence threshold override (default from settings).",
    )
    preprocess: bool = Query(
        default=True,
        description="Apply upscaling, sharpening, denoising, and CLAHE before OCR.",
    )
    validate_fields: bool = Query(
        default=True,
        description="Run Indian ID format/checksum validators (e.g. Aadhaar Verhoeff, PAN).",
    )
    include_boxes: bool = Query(
        default=True,
        description="Include bounding box coordinates in detailed field detections.",
    )
    include_annotated_image: bool = Query(
        default=False,
        description="Include base64-encoded JPEG image with bounding boxes and OCR labels.",
    )


async def read_upload_bytes(
    file: UploadFile = File(..., description="Indian ID image file (JPEG, PNG, WEBP, etc.)."),
    settings: Settings = Depends(get_settings),
) -> bytes:
    """Read an uploaded image file safely up to `settings.max_upload_bytes`."""
    try:
        data = await file.read(settings.max_upload_bytes + 1)
    finally:
        await file.close()
    if not data:
        raise InvalidImageError(f"Uploaded file '{file.filename or 'unknown'}' is empty.")
    if len(data) > settings.max_upload_bytes:
        raise PayloadTooLargeError(
            f"Uploaded file exceeds max allowed size of {settings.max_upload_bytes} bytes."
        )
    return data


async def read_multiple_upload_bytes(
    files: list[UploadFile] = File(..., description="One or more Indian ID image files."),
    settings: Settings = Depends(get_settings),
) -> list[tuple[str, bytes]]:
    """Read multiple uploaded image files safely with per-file size limits."""
    if not files:
        raise InvalidImageError("At least one image file must be provided.")
    items: list[tuple[str, bytes]] = []
    for idx, upload in enumerate(files):
        name = upload.filename or f"image_{idx + 1}.jpg"
        try:
            data = await upload.read(settings.max_upload_bytes + 1)
        finally:
            await upload.close()
        if not data:
            raise InvalidImageError(f"Uploaded file '{name}' is empty.")
        if len(data) > settings.max_upload_bytes:
            raise PayloadTooLargeError(
                f"Uploaded file '{name}' exceeds max size of {settings.max_upload_bytes} bytes."
            )
        items.append((name, data))
    return items
