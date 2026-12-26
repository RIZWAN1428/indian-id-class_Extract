"""Thread-safe model and PaddleOCR registry with lazy loading and preloading."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from paddleocr import PaddleOCR
from ultralytics import YOLO

from .config import Settings, load_model_config
from .exceptions import InferenceError, ModelNotFoundError

logger = logging.getLogger(__name__)
logging.getLogger("ultralytics").setLevel(logging.WARNING)


class ModelRegistry:
    """Caches YOLO models and PaddleOCR instance with per-model thread locks."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.config: dict[str, Any] = load_model_config(self.settings)
        self._models_meta: dict[str, dict[str, Any]] = self.config["models"]
        self._doc_type_to_model: dict[str, str] = self.config["doc_type_to_model"]

        self._yolo_models: dict[str, YOLO] = {}
        self._model_locks: dict[str, threading.Lock] = {}
        self._ocr: PaddleOCR | None = None
        self._ocr_lock = threading.Lock()
        self._init_lock = threading.Lock()

    @property
    def doc_type_to_model(self) -> dict[str, str]:
        return dict(self._doc_type_to_model)

    @property
    def model_names(self) -> list[str]:
        return list(self._models_meta.keys())

    @property
    def detection_model_names(self) -> list[str]:
        return [
            name
            for name, meta in self._models_meta.items()
            if meta.get("type") == "detection"
        ]

    def get_model_meta(self, model_key: str) -> dict[str, Any]:
        if model_key not in self._models_meta:
            raise ModelNotFoundError(
                f"Unknown model '{model_key}'. Available models: {', '.join(self.model_names)}"
            )
        return self._models_meta[model_key]

    def resolve_model_path(self, model_key: str) -> str:
        """Resolve local model path relative to `base_dir` or download from HF Hub."""
        meta = self.get_model_meta(model_key)
        raw_path = meta["path"]
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = self.settings.base_dir / candidate
        if candidate.exists():
            return str(candidate)
        logger.info("Downloading model '%s' (%s) from Hugging Face Hub...", model_key, raw_path)
        return hf_hub_download(repo_id=self.settings.hf_repo_id, filename=raw_path)

    def get_model(self, model_key: str) -> tuple[YOLO, threading.Lock, dict[str, Any]]:
        """Return `(yolo_model, lock, metadata)`, loading lazily on first access."""
        meta = self.get_model_meta(model_key)
        if model_key not in self._yolo_models:
            with self._init_lock:
                if model_key not in self._yolo_models:
                    resolved = self.resolve_model_path(model_key)
                    logger.info("Loading YOLO model '%s' from %s", model_key, resolved)
                    try:
                        self._yolo_models[model_key] = YOLO(resolved)
                    except Exception as exc:
                        raise InferenceError(
                            f"Failed to load YOLO model '{model_key}': {exc}"
                        ) from exc
                    self._model_locks[model_key] = threading.Lock()
        return self._yolo_models[model_key], self._model_locks[model_key], meta

    def get_ocr(self) -> tuple[PaddleOCR, threading.Lock]:
        """Return `(paddle_ocr_instance, lock)`, initializing lazily on first access."""
        if self._ocr is None:
            with self._init_lock:
                if self._ocr is None:
                    logger.info(
                        "Initializing PaddleOCR (lang=%s, textline_orientation=%s, mkldnn=%s)",
                        self.settings.ocr_lang,
                        self.settings.use_textline_orientation,
                        self.settings.enable_mkldnn,
                    )
                    try:
                        self._ocr = PaddleOCR(
                            use_textline_orientation=self.settings.use_textline_orientation,
                            lang=self.settings.ocr_lang,
                            enable_mkldnn=self.settings.enable_mkldnn,
                        )
                    except Exception as exc:
                        raise InferenceError(f"Failed to initialize PaddleOCR: {exc}") from exc
        return self._ocr, self._ocr_lock

    def preload(
        self,
        model_keys: list[str] | None = None,
        *,
        include_ocr: bool = False,
    ) -> dict[str, Any]:
        """Preload requested models (or all configured models when ['all'])."""
        targets = list(self.model_names) if model_keys == ["all"] else (model_keys or [])
        loaded: list[str] = []
        for key in targets:
            self.get_model(key)
            loaded.append(key)
        if include_ocr:
            self.get_ocr()
        return {
            "preloaded_models": loaded,
            "ocr_loaded": self._ocr is not None,
        }

    def list_models(self) -> list[dict[str, Any]]:
        """Return metadata, load state, and local file sizes for all models."""
        items: list[dict[str, Any]] = []
        for name, meta in self._models_meta.items():
            raw_path = meta["path"]
            candidate = Path(raw_path)
            if not candidate.is_absolute():
                candidate = self.settings.base_dir / candidate
            exists = candidate.exists()
            items.append(
                {
                    "name": name,
                    "type": meta["type"],
                    "path": raw_path,
                    "classes": list(meta.get("classes", [])),
                    "loaded": name in self._yolo_models,
                    "exists_locally": exists,
                    "size_bytes": candidate.stat().st_size if exists else None,
                }
            )
        return items

    def status(self) -> dict[str, Any]:
        """Return registry health summary."""
        return {
            "configured_models": self.model_names,
            "loaded_models": list(self._yolo_models.keys()),
            "ocr_loaded": self._ocr is not None,
            "doc_type_mappings": self.doc_type_to_model,
        }
