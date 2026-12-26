"""Configuration settings and model manifest loader."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(value: str | None, default: list[str]) -> list[str]:
    if not value:
        return list(default)
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass
class Settings:
    """Runtime settings for the Indian ID Validator service and ASGI app."""

    app_name: str = "Indian ID Validator API"
    app_version: str = "1.0.0"
    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    config_path: Path | None = None
    hf_repo_id: str = "logasanjeev/indian-id-validator"

    # Execution & concurrency
    max_workers: int = 2
    max_concurrent_jobs: int = 4
    preload_models: list[str] = field(default_factory=list)
    preload_ocr: bool = False

    # Upload & inference defaults
    max_upload_bytes: int = 15 * 1024 * 1024
    default_conf_threshold: float = 0.25

    # OCR engine settings
    ocr_lang: str = "en"
    use_textline_orientation: bool = True
    enable_mkldnn: bool = False

    # Async job store settings
    job_ttl_seconds: int = 3600
    max_jobs: int = 200

    # HTTP / CORS
    cors_origins: list[str] = field(default_factory=lambda: ["*"])
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        self.base_dir = Path(self.base_dir).resolve()
        if self.config_path is None:
            self.config_path = self.base_dir / "config.json"
        else:
            self.config_path = Path(self.config_path)

    @classmethod
    def from_env(cls) -> Settings:
        """Create settings from `INDIAN_ID_*` environment variables."""
        base_dir = Path(
            os.getenv("INDIAN_ID_BASE_DIR", Path(__file__).resolve().parent.parent)
        ).resolve()
        config_env = os.getenv("INDIAN_ID_CONFIG_PATH")
        config_path = Path(config_env) if config_env else base_dir / "config.json"
        max_upload_mb = float(os.getenv("INDIAN_ID_MAX_UPLOAD_MB", "15"))

        return cls(
            app_name=os.getenv("INDIAN_ID_APP_NAME", "Indian ID Validator API"),
            app_version=os.getenv("INDIAN_ID_APP_VERSION", "1.0.0"),
            base_dir=base_dir,
            config_path=config_path,
            hf_repo_id=os.getenv("INDIAN_ID_HF_REPO_ID", "logasanjeev/indian-id-validator"),
            max_workers=max(1, int(os.getenv("INDIAN_ID_MAX_WORKERS", "2"))),
            max_concurrent_jobs=max(1, int(os.getenv("INDIAN_ID_MAX_CONCURRENT_JOBS", "4"))),
            preload_models=_parse_csv(os.getenv("INDIAN_ID_PRELOAD_MODELS"), []),
            preload_ocr=_parse_bool(os.getenv("INDIAN_ID_PRELOAD_OCR"), False),
            max_upload_bytes=int(max_upload_mb * 1024 * 1024),
            default_conf_threshold=float(os.getenv("INDIAN_ID_CONF_THRESHOLD", "0.25")),
            ocr_lang=os.getenv("INDIAN_ID_OCR_LANG", "en"),
            use_textline_orientation=_parse_bool(
                os.getenv("INDIAN_ID_USE_TEXTLINE_ORIENTATION"), True
            ),
            enable_mkldnn=_parse_bool(os.getenv("INDIAN_ID_ENABLE_MKLDNN"), False),
            job_ttl_seconds=max(60, int(os.getenv("INDIAN_ID_JOB_TTL_SECONDS", "3600"))),
            max_jobs=max(10, int(os.getenv("INDIAN_ID_MAX_JOBS", "200"))),
            cors_origins=_parse_csv(os.getenv("INDIAN_ID_CORS_ORIGINS"), ["*"]),
            log_level=os.getenv("INDIAN_ID_LOG_LEVEL", "INFO").upper(),
        )


def load_model_config(settings: Settings) -> dict[str, Any]:
    """Load `config.json` from disk, falling back to Hugging Face Hub if absent."""
    config_file = settings.config_path or (settings.base_dir / "config.json")
    if not config_file.exists():
        downloaded = hf_hub_download(repo_id=settings.hf_repo_id, filename="config.json")
        config_file = Path(downloaded)
    with config_file.open("r", encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)
    if "models" not in data or "doc_type_to_model" not in data:
        raise ValueError(f"Invalid config schema in {config_file}")
    return data
