"""Modular Indian ID Validator package & FastAPI ASGI service."""

from .app import create_app
from .config import Settings
from .exceptions import (
    IndianIDValidatorError,
    InferenceError,
    InvalidImageError,
    JobNotFoundError,
    ModelNotFoundError,
    PayloadTooLargeError,
    UnsupportedDocumentError,
)
from .jobs import JobManager, JobStatus
from .models_registry import ModelRegistry
from .service import IDValidatorService

__all__ = [
    "Settings",
    "ModelRegistry",
    "IDValidatorService",
    "JobManager",
    "JobStatus",
    "create_app",
    "IndianIDValidatorError",
    "InvalidImageError",
    "PayloadTooLargeError",
    "ModelNotFoundError",
    "UnsupportedDocumentError",
    "JobNotFoundError",
    "InferenceError",
]
