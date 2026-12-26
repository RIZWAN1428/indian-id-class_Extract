"""Custom domain exceptions for Indian ID Validator."""

from typing import Any


class IndianIDValidatorError(Exception):
    """Base exception mapped to structured HTTP error responses."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code
        self.details = details


class InvalidImageError(IndianIDValidatorError):
    """Raised when uploaded or provided image data cannot be decoded."""

    status_code = 400
    error_code = "invalid_image"


class PayloadTooLargeError(IndianIDValidatorError):
    """Raised when an uploaded image exceeds the configured size limit."""

    status_code = 413
    error_code = "payload_too_large"


class ModelNotFoundError(IndianIDValidatorError):
    """Raised when a requested model name does not exist in config."""

    status_code = 404
    error_code = "model_not_found"


class UnsupportedDocumentError(IndianIDValidatorError):
    """Raised when a classified document type has no detection model mapping."""

    status_code = 422
    error_code = "unsupported_document"


class JobNotFoundError(IndianIDValidatorError):
    """Raised when an async job ID is unknown or has expired."""

    status_code = 404
    error_code = "job_not_found"


class InferenceError(IndianIDValidatorError):
    """Raised when model inference or OCR execution fails unexpectedly."""

    status_code = 500
    error_code = "inference_error"
