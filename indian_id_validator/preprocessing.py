"""Image decoding, encoding, and OCR preprocessing utilities."""

from __future__ import annotations

import base64
import binascii
from pathlib import Path

import cv2
import numpy as np

from .exceptions import InvalidImageError, PayloadTooLargeError


def decode_image_bytes(raw_bytes: bytes, max_bytes: int | None = None) -> np.ndarray:
    """Decode raw image bytes into an OpenCV BGR numpy array."""
    if not raw_bytes:
        raise InvalidImageError("Empty image payload.")
    if max_bytes is not None and len(raw_bytes) > max_bytes:
        raise PayloadTooLargeError(
            f"Image payload ({len(raw_bytes)} bytes) exceeds limit of {max_bytes} bytes."
        )
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise InvalidImageError("Unable to decode image bytes. Provide a valid PNG/JPEG/WEBP image.")
    return image


def decode_base64_image(data: str, max_bytes: int | None = None) -> np.ndarray:
    """Decode a base64 string (with or without a data URI prefix) into BGR image."""
    if not data or not isinstance(data, str):
        raise InvalidImageError("Base64 image string must be non-empty.")
    payload = data.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    try:
        raw_bytes = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidImageError(f"Invalid base64 image data: {exc}") from exc
    return decode_image_bytes(raw_bytes, max_bytes=max_bytes)


def load_image(
    source: bytes | bytearray | str | Path | np.ndarray,
    max_bytes: int | None = None,
) -> np.ndarray:
    """Load an image from bytes, file path, base64 string, or numpy array."""
    if isinstance(source, np.ndarray):
        if source.size == 0:
            raise InvalidImageError("Empty numpy image array.")
        return source.copy()
    if isinstance(source, (bytes, bytearray)):
        return decode_image_bytes(bytes(source), max_bytes=max_bytes)
    if isinstance(source, Path):
        if not source.exists():
            raise InvalidImageError(f"Image file not found: {source}")
        return decode_image_bytes(source.read_bytes(), max_bytes=max_bytes)
    if isinstance(source, str):
        candidate = Path(source)
        if candidate.exists() and candidate.is_file():
            return decode_image_bytes(candidate.read_bytes(), max_bytes=max_bytes)
        if source.startswith("data:") or len(source) > 256:
            return decode_base64_image(source, max_bytes=max_bytes)
        raise InvalidImageError(f"Image file not found: {source}")
    raise InvalidImageError(f"Unsupported image input type: {type(source).__name__}")


def upscale_image(image: np.ndarray, scale: int = 2) -> np.ndarray:
    """Upscale image using bicubic interpolation."""
    if scale <= 1:
        return image
    return cv2.resize(
        image,
        (image.shape[1] * scale, image.shape[0] * scale),
        interpolation=cv2.INTER_CUBIC,
    )


def unblur_image(image: np.ndarray) -> np.ndarray:
    """Apply sharpening kernel to reduce blurriness."""
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(image, -1, kernel)


def denoise_image(image: np.ndarray) -> np.ndarray:
    """Remove noise using Non-Local Means Denoising."""
    return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)


def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """Enhance local contrast via CLAHE on the L channel in LAB color space."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_chan = clahe.apply(l_chan)
    return cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)


def preprocess_for_ocr(
    image: np.ndarray,
    *,
    scale: int = 2,
    sharpen: bool = True,
    denoise: bool = True,
    contrast: bool = True,
) -> np.ndarray:
    """Apply configurable preprocessing steps to improve OCR accuracy."""
    processed = image.copy()
    if scale > 1:
        processed = upscale_image(processed, scale=scale)
    if sharpen:
        processed = unblur_image(processed)
    if denoise:
        processed = denoise_image(processed)
    if contrast:
        processed = enhance_contrast(processed)
    return processed


def place_on_canvas(region_img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Center a cropped region onto a canvas matching the parent frame size."""
    canvas = np.ones((target_h, target_w, 3), dtype=np.uint8)
    region_h, region_w = region_img.shape[:2]
    fit_w = min(region_w, target_w)
    fit_h = min(region_h, target_h)
    if fit_w != region_w or fit_h != region_h:
        region_img = cv2.resize(region_img, (fit_w, fit_h))
    top_left_x = max(0, (target_w - fit_w) // 2)
    top_left_y = max(0, (target_h - fit_h) // 2)
    canvas[top_left_y : top_left_y + fit_h, top_left_x : top_left_x + fit_w] = region_img
    return canvas


def encode_image_base64(image: np.ndarray, ext: str = ".jpg") -> str:
    """Encode an OpenCV BGR image as a base64 string."""
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise InvalidImageError(f"Failed to encode image as {ext}")
    return base64.b64encode(buf.tobytes()).decode("ascii")
