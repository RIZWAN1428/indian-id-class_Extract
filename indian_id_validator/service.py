"""Modular synchronous and asynchronous Indian ID validation service."""

from __future__ import annotations

import asyncio
import functools
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import Settings
from .exceptions import (
    InferenceError,
    ModelNotFoundError,
    UnsupportedDocumentError,
)
from .models_registry import ModelRegistry
from .preprocessing import (
    encode_image_base64,
    load_image,
    place_on_canvas,
    preprocess_for_ocr,
)
from .validators import FieldValidation, summarize_validations, validate_field

logger = logging.getLogger(__name__)


def _parse_ocr_output(ocr_result: Any) -> tuple[str, list[tuple[int, int, int, int]], list[float]]:
    """Extract text, bounding boxes, and confidence scores from PaddleOCR 3.x or 2.x output."""
    if not ocr_result:
        return "No text detected", [], []

    texts: list[str] = []
    boxes: list[tuple[int, int, int, int]] = []
    scores: list[float] = []

    for item in ocr_result:
        if item is None:
            continue
        if hasattr(item, "get"):
            # PaddleOCR 3.x OCRResult dict-like object
            rec_texts = item.get("rec_texts") or []
            rec_scores = item.get("rec_scores")
            for idx, txt in enumerate(rec_texts):
                if isinstance(txt, str) and txt.strip():
                    texts.append(txt.strip())
                    if rec_scores is not None and idx < len(rec_scores):
                        scores.append(float(rec_scores[idx]))
            rec_boxes = item.get("rec_boxes")
            if rec_boxes is not None:
                for box in rec_boxes:
                    if len(box) >= 4:
                        boxes.append((int(box[0]), int(box[1]), int(box[2]), int(box[3])))
        elif isinstance(item, list):
            # Legacy PaddleOCR 2.x nested list format
            for word_info in item:
                if word_info is None or len(word_info) < 2 or not word_info[1]:
                    continue
                txt = str(word_info[1][0]).strip()
                if txt:
                    texts.append(txt)
                    if len(word_info[1]) > 1 and word_info[1][1] is not None:
                        scores.append(float(word_info[1][1]))
                try:
                    box = word_info[0]
                    boxes.append((int(box[0][0]), int(box[0][1]), int(box[2][0]), int(box[2][1])))
                except (IndexError, TypeError):
                    continue

    joined = " ".join(texts) if texts else "No text detected"
    return joined, boxes, scores


class IDValidatorService:
    """Reusable, framework-agnostic async/sync Indian ID processing engine."""

    def __init__(
        self,
        settings: Settings | None = None,
        registry: ModelRegistry | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.registry = registry or ModelRegistry(self.settings)
        self._executor = ThreadPoolExecutor(
            max_workers=self.settings.max_workers,
            thread_name_prefix="indian-id-infer",
        )

    def close(self) -> None:
        """Shut down the worker thread pool cleanly."""
        self._executor.shutdown(wait=True)

    def _run_ocr_on_image_sync(self, image: np.ndarray) -> tuple[str, list[tuple[int, int, int, int]], list[float]]:
        ocr, lock = self.registry.get_ocr()
        with lock:
            if hasattr(ocr, "predict"):
                raw_result = ocr.predict(image)
            else:
                raw_result = ocr.ocr(image, cls=True)
        return _parse_ocr_output(raw_result)

    def classify_sync(
        self,
        source: bytes | bytearray | str | Path | np.ndarray,
        *,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Classify an Indian ID image synchronously."""
        t0 = time.perf_counter()
        image = load_image(source, max_bytes=self.settings.max_upload_bytes)
        classifier, lock, _ = self.registry.get_model("Id_Classifier")
        try:
            with lock:
                results = classifier(image, verbose=False)
        except Exception as exc:
            raise InferenceError(f"Classification inference failed: {exc}") from exc

        result = results[0]
        probs = result.probs
        doc_type = result.names[probs.top1]
        confidence = float(probs.top1conf.item())
        mapped_model = self.registry.doc_type_to_model.get(doc_type)

        top_predictions: list[dict[str, Any]] = []
        if hasattr(probs, "top5") and hasattr(probs, "top5conf"):
            for cls_idx, conf_tensor in zip(probs.top5[:top_k], probs.top5conf[:top_k]):
                cls_name = result.names[int(cls_idx)]
                top_predictions.append(
                    {
                        "doc_type": cls_name,
                        "confidence": round(float(conf_tensor.item()), 4),
                        "mapped_model": self.registry.doc_type_to_model.get(cls_name),
                    }
                )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "doc_type": doc_type,
            "confidence": round(confidence, 4),
            "mapped_model": mapped_model,
            "top_predictions": top_predictions,
            "processing_time_ms": elapsed_ms,
        }

    def detect_sync(
        self,
        source: bytes | bytearray | str | Path | np.ndarray,
        *,
        model_name: str | None = None,
        conf_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run classification (if `model_name` omitted) and YOLO field detection only."""
        t0 = time.perf_counter()
        image = load_image(source, max_bytes=self.settings.max_upload_bytes)
        conf = self.settings.default_conf_threshold if conf_threshold is None else conf_threshold

        classification: dict[str, Any] | None = None
        resolved_model = model_name
        if resolved_model is None:
            classification = self.classify_sync(image)
            resolved_model = classification["mapped_model"]
            if resolved_model is None:
                raise UnsupportedDocumentError(
                    f"No detection model mapped for classified document '{classification['doc_type']}'.",
                    details=classification,
                )

        meta = self.registry.get_model_meta(resolved_model)
        if meta.get("type") != "detection":
            raise ModelNotFoundError(
                f"Model '{resolved_model}' is of type '{meta.get('type')}', expected 'detection'."
            )

        detector, lock, _ = self.registry.get_model(resolved_model)
        class_names: list[str] = meta["classes"]
        try:
            with lock:
                results = detector(image, conf=conf, verbose=False)
        except Exception as exc:
            raise InferenceError(f"Field detection failed for model '{resolved_model}': {exc}") from exc

        filtered: dict[int, dict[str, Any]] = {}
        for result in results:
            if not result.boxes:
                continue
            for box in result.boxes:
                cls_idx = int(box.cls[0].item())
                if cls_idx >= len(class_names):
                    continue
                box_conf = float(box.conf[0].item())
                xyxy = [round(float(v), 2) for v in box.xyxy[0].tolist()]
                if cls_idx not in filtered or box_conf > filtered[cls_idx]["confidence"]:
                    filtered[cls_idx] = {
                        "class_index": cls_idx,
                        "field_name": class_names[cls_idx],
                        "confidence": round(box_conf, 4),
                        "bbox_xyxy": xyxy,
                    }

        detections = list(filtered.values())
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "classification": classification,
            "model_used": resolved_model,
            "image_shape": {"height": int(image.shape[0]), "width": int(image.shape[1])},
            "detections": detections,
            "processing_time_ms": elapsed_ms,
        }

    def extract_text_sync(
        self,
        source: bytes | bytearray | str | Path | np.ndarray,
        *,
        preprocess: bool = True,
        scale: int = 2,
    ) -> dict[str, Any]:
        """Run standalone preprocessing + PaddleOCR on any image or cropped region."""
        t0 = time.perf_counter()
        image = load_image(source, max_bytes=self.settings.max_upload_bytes)
        ocr_input = preprocess_for_ocr(image, scale=scale) if preprocess else image
        try:
            text, boxes, scores = self._run_ocr_on_image_sync(ocr_input)
        except Exception as exc:
            raise InferenceError(f"OCR execution failed: {exc}") from exc

        avg_score = round(sum(scores) / len(scores), 4) if scores else None
        return {
            "text": text,
            "avg_confidence": avg_score,
            "word_boxes": [list(b) for b in boxes],
            "preprocessed": preprocess,
            "processing_time_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    def process_sync(
        self,
        source: bytes | bytearray | str | Path | np.ndarray,
        *,
        model_name: str | None = None,
        conf_threshold: float | None = None,
        preprocess: bool = True,
        validate_fields: bool = True,
        include_boxes: bool = True,
        include_annotated_image: bool = False,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Run full pipeline: classify (optional) -> detect -> preprocess -> OCR -> validate."""
        t0 = time.perf_counter()
        req_id = request_id or str(uuid.uuid4())
        image = load_image(source, max_bytes=self.settings.max_upload_bytes)
        h, w = image.shape[:2]

        detect_out = self.detect_sync(
            image,
            model_name=model_name,
            conf_threshold=conf_threshold,
        )
        detections_raw: list[dict[str, Any]] = detect_out["detections"]
        resolved_model: str = detect_out["model_used"]

        annotated = image.copy() if include_annotated_image else None
        fields: dict[str, str] = {}
        detailed_detections: list[dict[str, Any]] = []
        validations: dict[str, FieldValidation] = {}

        for det in detections_raw:
            field_name = det["field_name"]
            x_min, y_min, x_max, y_max = map(int, det["bbox_xyxy"])
            x_min, y_min = max(0, x_min), max(0, y_min)
            x_max, y_max = min(w, x_max), min(h, y_max)

            crop = image[y_min:y_max, x_min:x_max]
            if crop.size == 0:
                continue

            ocr_region = preprocess_for_ocr(crop, scale=2) if preprocess else crop
            canvas = place_on_canvas(ocr_region, h, w)
            try:
                text, _, ocr_scores = self._run_ocr_on_image_sync(canvas)
            except Exception as exc:
                raise InferenceError(
                    f"OCR failed for field '{field_name}': {exc}"
                ) from exc

            fields[field_name] = text
            validation_obj = validate_field(field_name, text) if validate_fields else None
            if validation_obj is not None:
                validations[field_name] = validation_obj

            item: dict[str, Any] = {
                "field_name": field_name,
                "text": text,
                "detection_confidence": det["confidence"],
                "ocr_confidence": round(sum(ocr_scores) / len(ocr_scores), 4) if ocr_scores else None,
            }
            if include_boxes:
                item["bbox_xyxy"] = det["bbox_xyxy"]
            if validation_obj is not None:
                item["validation"] = validation_obj.to_dict()
            detailed_detections.append(item)

            if annotated is not None:
                cv2.rectangle(annotated, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                cv2.putText(
                    annotated,
                    f"{field_name}: {text[:24]}",
                    (x_min, max(18, y_min - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                    2,
                )

        normalized_fields = (
            {
                k: (validations[k].normalized if validations[k].normalized else v)
                for k, v in fields.items()
            }
            if validate_fields
            else dict(fields)
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "request_id": req_id,
            "classification": detect_out["classification"],
            "model_used": resolved_model,
            "fields": normalized_fields,
            "raw_fields": fields,
            "detections": detailed_detections,
            "validation_summary": summarize_validations(validations) if validate_fields else None,
            "annotated_image_base64": (
                encode_image_base64(annotated) if annotated is not None else None
            ),
            "processing_time_ms": elapsed_ms,
        }

    # --- Asynchronous ASGI wrappers ---

    async def _run_in_pool(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        loop = asyncio.get_running_loop()
        bound = functools.partial(fn, *args, **kwargs)
        return await loop.run_in_executor(self._executor, bound)

    async def preload(
        self,
        model_keys: list[str] | None = None,
        *,
        include_ocr: bool = False,
    ) -> dict[str, Any]:
        return await self._run_in_pool(
            self.registry.preload,
            model_keys,
            include_ocr=include_ocr,
        )

    async def classify(
        self,
        source: bytes | bytearray | str | Path | np.ndarray,
        *,
        top_k: int = 5,
    ) -> dict[str, Any]:
        return await self._run_in_pool(self.classify_sync, source, top_k=top_k)

    async def detect(
        self,
        source: bytes | bytearray | str | Path | np.ndarray,
        *,
        model_name: str | None = None,
        conf_threshold: float | None = None,
    ) -> dict[str, Any]:
        return await self._run_in_pool(
            self.detect_sync,
            source,
            model_name=model_name,
            conf_threshold=conf_threshold,
        )

    async def extract_text(
        self,
        source: bytes | bytearray | str | Path | np.ndarray,
        *,
        preprocess: bool = True,
        scale: int = 2,
    ) -> dict[str, Any]:
        return await self._run_in_pool(
            self.extract_text_sync,
            source,
            preprocess=preprocess,
            scale=scale,
        )

    async def process(
        self,
        source: bytes | bytearray | str | Path | np.ndarray,
        *,
        model_name: str | None = None,
        conf_threshold: float | None = None,
        preprocess: bool = True,
        validate_fields: bool = True,
        include_boxes: bool = True,
        include_annotated_image: bool = False,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        return await self._run_in_pool(
            self.process_sync,
            source,
            model_name=model_name,
            conf_threshold=conf_threshold,
            preprocess=preprocess,
            validate_fields=validate_fields,
            include_boxes=include_boxes,
            include_annotated_image=include_annotated_image,
            request_id=request_id,
        )

    async def process_batch(
        self,
        items: list[tuple[str, bytes | bytearray | str | Path | np.ndarray]],
        *,
        model_name: str | None = None,
        conf_threshold: float | None = None,
        preprocess: bool = True,
        validate_fields: bool = True,
        include_boxes: bool = True,
        include_annotated_image: bool = False,
    ) -> list[dict[str, Any]]:
        """Process multiple images concurrently with bounded concurrency."""
        semaphore = asyncio.Semaphore(self.settings.max_concurrent_jobs)

        async def _worker(filename: str, src: Any) -> dict[str, Any]:
            async with semaphore:
                try:
                    data = await self.process(
                        src,
                        model_name=model_name,
                        conf_threshold=conf_threshold,
                        preprocess=preprocess,
                        validate_fields=validate_fields,
                        include_boxes=include_boxes,
                        include_annotated_image=include_annotated_image,
                    )
                    return {"filename": filename, "status": "success", "result": data, "error": None}
                except Exception as exc:
                    return {"filename": filename, "status": "failed", "result": None, "error": str(exc)}

        return await asyncio.gather(*(_worker(name, src) for name, src in items))

    # --- Explicit document-type async helpers ---

    async def process_aadhaar(self, source: Any, **kwargs: Any) -> dict[str, Any]:
        return await self.process(source, model_name="Aadhaar", **kwargs)

    async def process_pan_card(self, source: Any, **kwargs: Any) -> dict[str, Any]:
        return await self.process(source, model_name="Pan_Card", **kwargs)

    async def process_passport(self, source: Any, **kwargs: Any) -> dict[str, Any]:
        return await self.process(source, model_name="Passport", **kwargs)

    async def process_voter_id(self, source: Any, **kwargs: Any) -> dict[str, Any]:
        return await self.process(source, model_name="Voter_Id", **kwargs)

    async def process_driving_license(self, source: Any, **kwargs: Any) -> dict[str, Any]:
        return await self.process(source, model_name="Driving_License", **kwargs)
