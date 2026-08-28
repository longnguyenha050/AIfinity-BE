from __future__ import annotations

import asyncio
import base64
from collections.abc import Sequence
from pathlib import Path

from app.core.logging import logger
from app.domain.candidate import Candidate
from app.keyframes.local_store import resolve_local_keyframe


def encode_image_to_data_url(image_source: Path | str | None) -> str | None:
    """Encode an image path or URL into a base64 Data URL or pass through web URLs."""
    if not image_source:
        return None

    if isinstance(image_source, str):
        if image_source.startswith(("http://", "https://", "data:")):
            return image_source
        path = Path(image_source)
    else:
        path = image_source

    if path.is_file():
        try:
            ext = path.suffix.lower().lstrip(".") or "jpeg"
            if ext == "png":
                mime = "image/png"
            elif ext == "webp":
                mime = "image/webp"
            elif ext in ("jpg", "jpeg"):
                mime = "image/jpeg"
            elif ext == "gif":
                mime = "image/gif"
            else:
                mime = f"image/{ext}"

            raw_bytes = path.read_bytes()
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            return f"data:{mime};base64,{b64}"
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Failed to read image at {path}: {e}")
    return None


def resolve_candidate_image_data_url(candidate: Candidate) -> str | None:
    """Resolve a candidate's keyframe image to a base64 Data URL.

    Resolution strategy:
    1. If candidate.image_path is already a web/data URL, pass through.
    2. If candidate.image_path is an existing local file, encode it.
    3. Look up the local file only with an explicit keyframe_index (or an
       explicit relative_keyframe_path). Source-video frame_id is never an
       ordinal keyframe filename.
    """
    if candidate.image_path and candidate.image_path.startswith("data:"):
        return candidate.image_path

    meta = candidate.metadata or {}
    raw_keyframe_index = meta.get("keyframe_index")
    try:
        local_frame_index = (
            int(raw_keyframe_index) if raw_keyframe_index is not None else None
        )
    except (TypeError, ValueError):
        local_frame_index = None

    relative_path = candidate.image_path or meta.get("relative_keyframe_path")
    local_file = None
    if local_frame_index is not None or relative_path:
        local_file = resolve_local_keyframe(
            video_id=candidate.video_id,
            frame_id=local_frame_index or 0,
            relative_path=relative_path,
        )
    if local_file and local_file.is_file():
        return encode_image_to_data_url(local_file)
    # If not on local disk, check if it is a truly public remote HTTPS URL (not localhost / private IP)
    if candidate.image_path and candidate.image_path.startswith("https://"):
        lower_url = candidate.image_path.lower()
        if not any(
            local_host in lower_url
            for local_host in ("localhost", "127.0.0.1", "0.0.0.0", "192.168.", "10.")
        ):
            return candidate.image_path

    if candidate.image_path:
        encoded = encode_image_to_data_url(candidate.image_path)
        if encoded:
            return encoded

    return None


async def resolve_candidate_images_batch(
    candidates: Sequence[Candidate],
) -> dict[str, str | None]:
    """Concurrently resolve Data URLs for a sequence of candidates without blocking event loop."""
    loop = asyncio.get_running_loop()
    tasks = [
        loop.run_in_executor(None, resolve_candidate_image_data_url, cand)
        for cand in candidates
    ]
    results = await asyncio.gather(*tasks)
    return {cand.candidate_id: data_url for cand, data_url in zip(candidates, results)}
