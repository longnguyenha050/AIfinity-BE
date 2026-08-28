from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.config import settings
from app.core.exceptions import (
    CorruptedImageError,
    ImageTooLargeError,
    ImageValidationError,
    UnsupportedImageFormatError,
)

_ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}


@dataclass(frozen=True)
class NormalizedInputImage:
    bytes: bytes
    mime_type: str
    width: int
    height: int
    sha256: str


def validate_and_normalize_image(
    raw_bytes: bytes,
    declared_content_type: str | None = None,
) -> NormalizedInputImage:
    """Validate and normalize raw uploaded image bytes into clean RGB WebP format.

    Guarantees:
    - Rejects empty bytes or payloads exceeding size limit.
    - Decodes with Pillow; verifies format against allowed formats (JPEG, PNG, WebP).
    - Protects against decompression bombs (pixel count limit).
    - Preserves orientation via EXIF transpose.
    - Flattens transparent backgrounds (RGBA/LA/Palette) over solid white.
    - Scales down long edge if exceeding max long edge, preserving aspect ratio.
    - Encodes to standard WebP bytes and computes stable SHA-256 digest.
    """
    if not raw_bytes:
        raise ImageValidationError("Uploaded image is empty")

    max_bytes = settings.IMAGE_SEARCH_MAX_UPLOAD_BYTES
    if len(raw_bytes) > max_bytes:
        raise ImageTooLargeError(
            f"Image size ({len(raw_bytes)} bytes) exceeds maximum allowed ({max_bytes} bytes)"
        )

    try:
        bio = io.BytesIO(raw_bytes)
        img: Image.Image = Image.open(bio)
    except UnidentifiedImageError as exc:
        raise UnsupportedImageFormatError(
            f"Unsupported or unrecognized image format: {exc}"
        ) from exc
    except Exception as exc:
        raise CorruptedImageError(f"Corrupted or invalid image data: {exc}") from exc

    raw_format = (img.format or "").upper()
    if raw_format not in _ALLOWED_PIL_FORMATS:
        raise UnsupportedImageFormatError(
            f"Image format '{raw_format}' is not supported. Allowed formats: JPEG, PNG, WebP."
        )

    width, height = img.size
    if width <= 0 or height <= 0:
        raise CorruptedImageError(f"Invalid image dimensions: {width}x{height}")

    total_pixels = width * height
    max_pixels = settings.IMAGE_SEARCH_MAX_PIXELS
    if total_pixels > max_pixels:
        raise ImageTooLargeError(
            f"Image pixel count ({total_pixels}) exceeds maximum allowed ({max_pixels})"
        )

    # Do this only after inspecting the decoded header dimensions; otherwise a
    # small compressed decompression bomb could allocate a large bitmap first.
    try:
        img.load()
    except (OSError, SyntaxError, ValueError) as exc:
        raise CorruptedImageError(f"Corrupted or invalid image data: {exc}") from exc

    # 1. EXIF orientation. A malformed EXIF payload is treated as an invalid
    # image instead of silently returning potentially wrong visual results.
    try:
        img = ImageOps.exif_transpose(img) or img
    except (OSError, SyntaxError, ValueError) as exc:
        raise CorruptedImageError(f"Invalid EXIF metadata: {exc}") from exc

    # 2. Convert to RGB, compositing alpha over solid white
    if img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    ):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composite = Image.alpha_composite(background, rgba)
        rgb_img = composite.convert("RGB")
    elif img.mode != "RGB":
        rgb_img = img.convert("RGB")
    else:
        rgb_img = img

    # 3. Resize long edge if exceeding max threshold
    curr_w, curr_h = rgb_img.size
    max_edge = settings.IMAGE_SEARCH_MAX_LONG_EDGE
    long_edge = max(curr_w, curr_h)

    if long_edge > max_edge:
        scale = max_edge / float(long_edge)
        new_w = max(1, round(curr_w * scale))
        new_h = max(1, round(curr_h * scale))
        rgb_img = rgb_img.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)

    final_w, final_h = rgb_img.size

    # 4. Re-encode into clean WebP
    out_bio = io.BytesIO()
    rgb_img.save(out_bio, format="WEBP", quality=90, method=4)
    normalized_bytes = out_bio.getvalue()

    sha256 = hashlib.sha256(normalized_bytes).hexdigest()

    return NormalizedInputImage(
        bytes=normalized_bytes,
        mime_type="image/webp",
        width=final_w,
        height=final_h,
        sha256=sha256,
    )
