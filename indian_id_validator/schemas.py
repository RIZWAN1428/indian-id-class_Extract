"""Pydantic v2 request and response schemas for the FastAPI ASGI service."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class DetectionModelName(str, Enum):
    """Supported explicit detection model names."""

    AADHAAR = "Aadhaar"
    PAN_CARD = "Pan_Card"
    PASSPORT = "Passport"
    VOTER_ID = "Voter_Id"
    DRIVING_LICENSE = "Driving_License"


class ErrorResponse(BaseModel):
    """Standardized API error payload."""

    error_code: str
    message: str
    details: Any = None


class HealthResponse(BaseModel):
    status: str = "ok"
    app_name: str
    version: str
    configured_models: list[str]
    loaded_models: list[str]
    ocr_loaded: bool


class ModelInfo(BaseModel):
    name: str
    type: str
    path: str
    classes: list[str]
    loaded: bool
    exists_locally: bool
    size_bytes: int | None = None


class ModelsListResponse(BaseModel):
    models: list[ModelInfo]
    doc_type_to_model: dict[str, str]


class PreloadRequest(BaseModel):
    models: list[str] = Field(
        default_factory=lambda: ["all"],
        description="Model keys to preload, or ['all'] to load every configured model.",
    )
    include_ocr: bool = Field(
        default=True,
        description="Whether to initialize the PaddleOCR engine during preload.",
    )


class PreloadResponse(BaseModel):
    preloaded_models: list[str]
    ocr_loaded: bool


class ClassificationPrediction(BaseModel):
    doc_type: str
    confidence: float
    mapped_model: str | None = None


class ClassifyResponse(BaseModel):
    doc_type: str
    confidence: float
    mapped_model: str | None = None
    top_predictions: list[ClassificationPrediction] = Field(default_factory=list)
    processing_time_ms: float


class FieldValidationSchema(BaseModel):
    is_valid: bool | None = None
    normalized: str | None = None
    rule: str | None = None
    message: str | None = None


class ValidationSummarySchema(BaseModel):
    checked_fields: int
    valid_fields: int
    invalid_fields: int
    all_checked_valid: bool


class DetectedField(BaseModel):
    field_name: str
    text: str
    detection_confidence: float
    ocr_confidence: float | None = None
    bbox_xyxy: list[float] | None = None
    validation: FieldValidationSchema | None = None


class ProcessResponse(BaseModel):
    request_id: str
    classification: ClassifyResponse | None = None
    model_used: str
    fields: dict[str, str]
    raw_fields: dict[str, str]
    detections: list[DetectedField]
    validation_summary: ValidationSummarySchema | None = None
    annotated_image_base64: str | None = None
    processing_time_ms: float


class DetectionBoxOnly(BaseModel):
    class_index: int
    field_name: str
    confidence: float
    bbox_xyxy: list[float]


class DetectResponse(BaseModel):
    classification: ClassifyResponse | None = None
    model_used: str
    image_shape: dict[str, int]
    detections: list[DetectionBoxOnly]
    processing_time_ms: float


class OCRRegionResponse(BaseModel):
    text: str
    avg_confidence: float | None = None
    word_boxes: list[list[int]] = Field(default_factory=list)
    preprocessed: bool
    processing_time_ms: float


class Base64ProcessRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded image or data URI.")
    model_name: DetectionModelName | None = Field(
        default=None,
        description="Optional explicit detection model. Auto-detected if omitted.",
    )
    conf_threshold: float | None = Field(default=None, ge=0.01, le=1.0)
    preprocess: bool = True
    validate_fields: bool = True
    include_boxes: bool = True
    include_annotated_image: bool = False


class Base64ClassifyRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded image or data URI.")
    top_k: int = Field(default=5, ge=1, le=10)


class BatchItemResult(BaseModel):
    filename: str
    status: str
    result: ProcessResponse | None = None
    error: str | None = None


class BatchProcessResponse(BaseModel):
    total: int
    succeeded: int
    failed: int
    items: list[BatchItemResult]


class JobSubmitResponse(BaseModel):
    job_id: str
    status: str
    total_items: int
    status_url: str


class JobDetailResponse(BaseModel):
    job_id: str
    status: str
    total_items: int
    completed_items: int
    failed_items: int
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
    results: list[BatchItemResult] = Field(default_factory=list)
    error: str | None = None
