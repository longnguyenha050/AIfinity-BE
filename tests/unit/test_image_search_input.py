from __future__ import annotations

import io

import pytest
from PIL import Image

from app.core.config import settings
from app.core.exceptions import (
    CorruptedImageError,
    ImageTooLargeError,
    ImageValidationError,
    UnsupportedImageFormatError,
)
from app.image_search.input_image import validate_and_normalize_image


def _create_test_image(
    format: str = "JPEG",
    size: tuple[int, int] = (100, 100),
    color: tuple[int, int, int] | tuple[int, int, int, int] = (255, 0, 0),
    mode: str = "RGB",
) -> bytes:
    img = Image.new(mode, size, color)
    buf = io.BytesIO()
    img.save(buf, format=format)
    return buf.getvalue()


def test_valid_jpeg_image():
    raw = _create_test_image(format="JPEG", size=(320, 240))
    normalized = validate_and_normalize_image(raw, "image/jpeg")

    assert normalized.mime_type == "image/webp"
    assert normalized.width == 320
    assert normalized.height == 240
    assert len(normalized.sha256) == 64
    assert len(normalized.bytes) > 0


def test_valid_png_image_with_alpha():
    raw = _create_test_image(format="PNG", size=(200, 150), mode="RGBA", color=(0, 255, 0, 128))
    normalized = validate_and_normalize_image(raw, "image/png")

    assert normalized.mime_type == "image/webp"
    assert normalized.width == 200
    assert normalized.height == 150
    assert len(normalized.sha256) == 64


def test_valid_webp_image():
    raw = _create_test_image(format="WEBP", size=(400, 300))
    normalized = validate_and_normalize_image(raw, "image/webp")

    assert normalized.mime_type == "image/webp"
    assert normalized.width == 400
    assert normalized.height == 300


def test_empty_bytes_raises_error():
    with pytest.raises(ImageValidationError, match="empty"):
        validate_and_normalize_image(b"")


def test_file_too_large_raises_error(monkeypatch):
    monkeypatch.setattr(settings, "IMAGE_SEARCH_MAX_UPLOAD_BYTES", 100)
    raw = _create_test_image(format="JPEG", size=(50, 50))
    assert len(raw) > 100

    with pytest.raises(ImageTooLargeError, match="exceeds maximum allowed"):
        validate_and_normalize_image(raw)


def test_unsupported_format_gif_raises_error():
    raw = _create_test_image(format="GIF", size=(50, 50), mode="P")
    with pytest.raises(UnsupportedImageFormatError, match="format 'GIF' is not supported"):
        validate_and_normalize_image(raw)


def test_unsupported_format_bmp_raises_error():
    raw = _create_test_image(format="BMP", size=(50, 50))
    with pytest.raises(UnsupportedImageFormatError, match="format 'BMP' is not supported"):
        validate_and_normalize_image(raw)


def test_corrupted_bytes_raises_error():
    corrupted = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01not a real image"
    with pytest.raises((CorruptedImageError, UnsupportedImageFormatError)):
        validate_and_normalize_image(corrupted)


def test_pixels_exceed_max_raises_error(monkeypatch):
    monkeypatch.setattr(settings, "IMAGE_SEARCH_MAX_PIXELS", 5000)
    raw = _create_test_image(format="PNG", size=(100, 100))  # 10,000 pixels > 5,000

    with pytest.raises(ImageTooLargeError, match="pixel count"):
        validate_and_normalize_image(raw)


def test_resize_long_edge_preserves_aspect_ratio(monkeypatch):
    monkeypatch.setattr(settings, "IMAGE_SEARCH_MAX_LONG_EDGE", 1000)
    raw = _create_test_image(format="JPEG", size=(3000, 1500))
    normalized = validate_and_normalize_image(raw)

    assert normalized.width == 1000
    assert normalized.height == 500


def test_sha256_is_deterministic():
    raw = _create_test_image(format="PNG", size=(100, 100), color=(10, 20, 30))
    norm1 = validate_and_normalize_image(raw)
    norm2 = validate_and_normalize_image(raw)

    assert norm1.sha256 == norm2.sha256
    assert norm1.bytes == norm2.bytes
