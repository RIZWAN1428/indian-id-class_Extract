"""Tests for validators, preprocessing, and FastAPI ASGI endpoints."""

from __future__ import annotations

import asyncio
import base64
import time
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from indian_id_validator import (
    IDValidatorService,
    InvalidImageError,
    PayloadTooLargeError,
    Settings,
    create_app,
)
from indian_id_validator.preprocessing import decode_base64_image, decode_image_bytes, encode_image_base64
from indian_id_validator.validators import validate_field, verhoeff_is_valid

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_dummy_jpg() -> bytes:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


# --- Unit tests: validators ---


def test_aadhaar_verhoeff_validation() -> None:
    assert verhoeff_is_valid("999941057058") is True
    assert verhoeff_is_valid("999941057059") is False

    res_ok = validate_field("Aadhaar", "9999 4105 7058")
    assert res_ok.is_valid is True
    assert res_ok.normalized == "9999 4105 7058"

    res_bad = validate_field("Aadhaar", "1234 5678 9012")
    assert res_bad.is_valid is False


def test_pan_voter_passport_date_gender_validators() -> None:
    assert validate_field("PAN", "abcde1234f").is_valid is True
    assert validate_field("PAN", "12345").is_valid is False

    assert validate_field("Voter ID", "ABC1234567").is_valid is True
    assert validate_field("Code", "A1234567").is_valid is True
    assert validate_field("DOB", "01/01/2000").normalized == "01/01/2000"
    assert validate_field("DOB", "1951").is_valid is True
    assert validate_field("Gender", "Female").normalized == "FEMALE"


# --- Unit tests: preprocessing ---


def test_image_decoding_and_limits() -> None:
    raw = _make_dummy_jpg()
    decoded = decode_image_bytes(raw)
    assert decoded.shape == (64, 64, 3)

    b64 = encode_image_base64(decoded)
    decoded_b64 = decode_base64_image(f"data:image/jpeg;base64,{b64}")
    assert decoded_b64.shape == (64, 64, 3)

    with pytest.raises(InvalidImageError):
        decode_image_bytes(b"not-an-image")

    with pytest.raises(PayloadTooLargeError):
        decode_image_bytes(raw, max_bytes=10)


# --- API tests with lightweight service stub (fast, deterministic) ---


class _MockRegistry:
    def __init__(self) -> None:
        self.doc_type_to_model = {"aadhar_front": "Aadhaar", "pan_card_front": "Pan_Card"}

    def status(self) -> dict[str, object]:
        return {
            "configured_models": ["Id_Classifier", "Aadhaar"],
            "loaded_models": ["Id_Classifier"],
            "ocr_loaded": True,
            "doc_type_mappings": self.doc_type_to_model,
        }

    def list_models(self) -> list[dict[str, object]]:
        return [
            {
                "name": "Id_Classifier",
                "type": "classification",
                "path": "models/Id_Classifier.pt",
                "classes": ["aadhar_front", "pan_card_front"],
                "loaded": True,
                "exists_locally": True,
                "size_bytes": 123,
            }
        ]


class _MockService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.registry = _MockRegistry()

    def close(self) -> None:
        pass

    async def preload(self, model_keys, *, include_ocr: bool = False):
        return {"preloaded_models": ["Id_Classifier"], "ocr_loaded": include_ocr}

    async def classify(self, source, *, top_k: int = 5):
        return {
            "doc_type": "aadhar_front",
            "confidence": 0.99,
            "mapped_model": "Aadhaar",
            "top_predictions": [
                {"doc_type": "aadhar_front", "confidence": 0.99, "mapped_model": "Aadhaar"}
            ],
            "processing_time_ms": 5.0,
        }

    async def detect(self, source, *, model_name=None, conf_threshold=None):
        return {
            "classification": None if model_name else {
                "doc_type": "aadhar_front",
                "confidence": 0.99,
                "mapped_model": "Aadhaar",
                "top_predictions": [],
                "processing_time_ms": 2.0,
            },
            "model_used": model_name or "Aadhaar",
            "image_shape": {"height": 64, "width": 64},
            "detections": [
                {
                    "class_index": 0,
                    "field_name": "Aadhaar",
                    "confidence": 0.95,
                    "bbox_xyxy": [1.0, 2.0, 50.0, 20.0],
                }
            ],
            "processing_time_ms": 4.0,
        }

    async def extract_text(self, source, *, preprocess: bool = True, scale: int = 2):
        return {
            "text": "9999 4105 7058",
            "avg_confidence": 0.98,
            "word_boxes": [[1, 2, 40, 18]],
            "preprocessed": preprocess,
            "processing_time_ms": 3.0,
        }

    async def process(self, source, *, model_name=None, request_id=None, **kwargs):
        await asyncio.sleep(0.01)
        return {
            "request_id": request_id or "req-1",
            "classification": None if model_name else {
                "doc_type": "aadhar_front",
                "confidence": 0.99,
                "mapped_model": "Aadhaar",
                "top_predictions": [],
                "processing_time_ms": 2.0,
            },
            "model_used": model_name or "Aadhaar",
            "fields": {"Aadhaar": "9999 4105 7058"},
            "raw_fields": {"Aadhaar": "9999 4105 7058"},
            "detections": [
                {
                    "field_name": "Aadhaar",
                    "text": "9999 4105 7058",
                    "detection_confidence": 0.95,
                    "ocr_confidence": 0.98,
                    "bbox_xyxy": [1.0, 2.0, 50.0, 20.0],
                    "validation": {
                        "is_valid": True,
                        "normalized": "9999 4105 7058",
                        "rule": "aadhaar_12_digits_verhoeff",
                        "message": "Valid Aadhaar Verhoeff checksum.",
                    },
                }
            ],
            "validation_summary": {
                "checked_fields": 1,
                "valid_fields": 1,
                "invalid_fields": 0,
                "all_checked_valid": True,
            },
            "annotated_image_base64": None,
            "processing_time_ms": 8.0,
        }

    async def process_batch(self, items, **kwargs):
        return [
            {
                "filename": name,
                "status": "success",
                "result": await self.process(src, **kwargs),
                "error": None,
            }
            for name, src in items
        ]


def test_all_fastapi_routes_and_async_jobs() -> None:
    settings = Settings(base_dir=REPO_ROOT, max_upload_bytes=1024 * 1024)
    app = create_app(settings=settings, service=_MockService(settings))  # type: ignore[arg-type]
    img_bytes = _make_dummy_jpg()
    b64_img = base64.b64encode(img_bytes).decode("ascii")

    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/ready").json()["ready"] is True
        assert client.get("/api/v1/models").status_code == 200
        assert client.post("/api/v1/models/preload", json={"models": ["all"], "include_ocr": True}).status_code == 200

        r_cls = client.post("/api/v1/classify", files={"file": ("id.jpg", img_bytes, "image/jpeg")})
        assert r_cls.status_code == 200
        assert r_cls.json()["doc_type"] == "aadhar_front"

        r_cls_b64 = client.post("/api/v1/classify/base64", json={"image_base64": b64_img})
        assert r_cls_b64.status_code == 200

        r_proc = client.post("/api/v1/process", files={"file": ("id.jpg", img_bytes, "image/jpeg")})
        assert r_proc.status_code == 200
        assert r_proc.json()["fields"]["Aadhaar"] == "9999 4105 7058"
        assert "X-Request-ID" in r_proc.headers
        assert "X-Process-Time-Ms" in r_proc.headers

        r_proc_b64 = client.post("/api/v1/process/base64", json={"image_base64": b64_img})
        assert r_proc_b64.status_code == 200

        r_proc_pan = client.post("/api/v1/process/Pan_Card", files={"file": ("pan.jpg", img_bytes, "image/jpeg")})
        assert r_proc_pan.status_code == 200
        assert r_proc_pan.json()["model_used"] == "Pan_Card"

        r_det = client.post("/api/v1/detect", files={"file": ("id.jpg", img_bytes, "image/jpeg")})
        assert r_det.status_code == 200
        assert len(r_det.json()["detections"]) == 1

        r_ocr = client.post("/api/v1/ocr", files={"file": ("crop.jpg", img_bytes, "image/jpeg")})
        assert r_ocr.status_code == 200
        assert r_ocr.json()["text"] == "9999 4105 7058"

        r_batch = client.post(
            "/api/v1/batch/process",
            files=[
                ("files", ("a.jpg", img_bytes, "image/jpeg")),
                ("files", ("b.jpg", img_bytes, "image/jpeg")),
            ],
        )
        assert r_batch.status_code == 200
        assert r_batch.json()["succeeded"] == 2

        r_job = client.post(
            "/api/v1/jobs/process",
            files=[("files", ("a.jpg", img_bytes, "image/jpeg"))],
        )
        assert r_job.status_code == 202
        job_id = r_job.json()["job_id"]

        # The job runs in the background, so give it a moment to finish
        for _ in range(100):
            r_job_status = client.get(f"/api/v1/jobs/{job_id}")
            assert r_job_status.status_code == 200
            if r_job_status.json()["status"] == "completed":
                break
            time.sleep(0.02)
        assert r_job_status.json()["status"] == "completed"
        assert r_job_status.json()["completed_items"] == 1

        assert client.get("/api/v1/jobs").status_code == 200
        assert client.delete(f"/api/v1/jobs/{job_id}").status_code == 204
        assert client.get(f"/api/v1/jobs/{job_id}").status_code == 404

        # Empty upload error check
        r_empty = client.post("/api/v1/process", files={"file": ("empty.jpg", b"", "image/jpeg")})
        assert r_empty.status_code == 400
        assert r_empty.json()["error_code"] == "invalid_image"


# --- Live ASGI integration test with real YOLO11 + PaddleOCR models ---


def test_real_asgi_end_to_end_aadhaar() -> None:
    sample_path = REPO_ROOT / "samples" / "aadhaar_front.jpg"
    if not sample_path.exists():
        pytest.skip("Sample image not found")

    async def _run() -> None:
        settings = Settings(base_dir=REPO_ROOT)
        service = IDValidatorService(settings=settings)
        app = create_app(settings=settings, service=service)
        try:
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                    img_bytes = sample_path.read_bytes()

                    # Classify + Process + Detect concurrently via asyncio.gather
                    cls_req = client.post(
                        "/api/v1/classify",
                        files={"file": ("aadhaar_front.jpg", img_bytes, "image/jpeg")},
                    )
                    proc_req = client.post(
                        "/api/v1/process?include_annotated_image=true",
                        files={"file": ("aadhaar_front.jpg", img_bytes, "image/jpeg")},
                    )
                    cls_resp, proc_resp = await asyncio.gather(cls_req, proc_req)

                    assert cls_resp.status_code == 200
                    assert cls_resp.json()["doc_type"] == "aadhar_front"

                    assert proc_resp.status_code == 200
                    data = proc_resp.json()
                    assert data["model_used"] == "Aadhaar"
                    # Check the number without storing the real one in the repo
                    assert verhoeff_is_valid(data["fields"]["Aadhaar"].replace(" ", ""))
                    assert data["validation_summary"]["all_checked_valid"] is True
                    assert data["annotated_image_base64"] is not None
        finally:
            service.close()

    asyncio.run(_run())
