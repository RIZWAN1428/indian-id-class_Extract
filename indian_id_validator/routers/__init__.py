"""Modular FastAPI APIRouters for Indian ID Validator."""

from .batch import router as batch_router
from .classification import router as classification_router
from .extraction import router as extraction_router
from .system import router as system_router

__all__ = [
    "system_router",
    "classification_router",
    "extraction_router",
    "batch_router",
]
