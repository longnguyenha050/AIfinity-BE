from __future__ import annotations

import re
from pathlib import Path

from app.core.config import settings
from app.core.logging import logger

_VIDEO_ID_REGEX = re.compile(r"^L(?P<batch>\d+)(?P<split>[a-eA-E])?_V(?P<video>\d+)$")
_PATH_TRAVERSAL_REGEX = re.compile(r"(?:\.\.[\\/]|[\\/]\.\.)")


def _derive_batch_folder(
    batch_num: int, video_num: int, split: str | None = None
) -> str:
    """Map batch and video number to actual folder on disk.

    - L21..L25, L27..L30 -> Keyframes_L{batch_num}
    - L26 -> Keyframes_L26_a (V001-V099), _b (V100-V199), _c (V200-V299), _d (V300-V399), _e (V400-V499)
    """
    if batch_num == 26:
        normalized_split = split.lower() if split else None
        if normalized_split in {"a", "b", "c", "d", "e"}:
            sub = normalized_split
        elif video_num < 100:
            sub = "a"
        elif video_num < 200:
            sub = "b"
        elif video_num < 300:
            sub = "c"
        elif video_num < 400:
            sub = "d"
        else:
            sub = "e"
        return f"Keyframes_L26_{sub}"
    return f"Keyframes_L{batch_num}"


def get_resolved_local_keyframe_root(
    configured_root: Path | str | None = None,
) -> Path:
    """Resolve keyframe root directory independent of current working directory."""
    raw = Path(configured_root or settings.KEYFRAME_LOCAL_ROOT)
    if raw.is_absolute() and raw.is_dir():
        return raw

    if raw.is_dir():
        return raw.resolve()

    # Try relative to backend dir (backend/)
    backend_dir = Path(__file__).resolve().parent.parent.parent
    candidate_backend = (backend_dir / raw).resolve()
    if candidate_backend.is_dir():
        return candidate_backend

    # Try relative to workspace root
    workspace_dir = backend_dir.parent
    candidate_ws = (workspace_dir / "backend" / raw).resolve()
    if candidate_ws.is_dir():
        return candidate_ws

    return raw.resolve()


def resolve_local_keyframe(
    video_id: str | None = None,
    frame_id: int | None = None,
    relative_path: str | None = None,
    local_root: Path | str | None = None,
) -> Path | None:
    """Resolve a video_id + frame_id or relative_keyframe_path to an existing local WebP keyframe file.

    Guarantees:
    1. Rejects path traversal, illegal characters, and escaped paths.
    2. Maps video IDs (e.g. L21_V001 -> Keyframes_L21/keyframes/L21_V001/001.webp).
    3. Handles split batches (e.g. L26_V105 -> Keyframes_L26_b/keyframes/L26_V105/002.webp).
    4. Enforces .webp extension and strictly validates existence on disk.
    5. Returns None if file does not exist or path is invalid.
    """
    root_path = get_resolved_local_keyframe_root(local_root)

    # Case 1: relative_path is provided (e.g. "L21_V001/001.jpg" or "Keyframes_L21/keyframes/L21_V001/001.webp")
    if relative_path and (not video_id or frame_id is None):
        if _PATH_TRAVERSAL_REGEX.search(relative_path) or ".." in relative_path:
            logger.warning(f"Path traversal detected in relative_path: {relative_path}")
            return None

        # Clean string
        clean_rel = relative_path.replace("\\", "/").strip().lstrip("/")

        # Try parsing "L21_V001/001.jpg" or "L21_V001/001.webp"
        parts = clean_rel.split("/")
        if len(parts) >= 2:
            potential_vid = parts[-2]
            potential_frame_file = parts[-1]
            vid_match = _VIDEO_ID_REGEX.match(potential_vid)
            if vid_match:
                video_id = potential_vid
                frame_stem = Path(potential_frame_file).stem
                try:
                    frame_id = int(frame_stem)
                except ValueError:
                    pass

    if not video_id or frame_id is None:
        return None

    # Validate video_id format strictly
    match = _VIDEO_ID_REGEX.match(video_id)
    if not match:
        logger.warning(f"Invalid video_id format: '{video_id}'")
        return None

    if frame_id < 0:
        logger.warning(f"Invalid frame_id: {frame_id}")
        return None

    batch_num = int(match.group("batch"))
    video_num = int(match.group("video"))
    split = match.group("split")
    if split and batch_num != 26:
        logger.warning(f"Invalid split-batch video_id format: '{video_id}'")
        return None

    batch_folder = _derive_batch_folder(batch_num, video_num, split=split)
    # The split-batch aliases used by the search indexes (L26a_V055) map to
    # canonical on-disk video directories (L26_V055).
    folder_video_id = (
        f"L{batch_num:02d}_V{video_num:03d}"
        if split
        else video_id
    )
    frame_filename = f"{frame_id:03d}.webp"

    candidate_path = (
        root_path / batch_folder / "keyframes" / folder_video_id / frame_filename
    )

    # Security check: candidate must be strictly within root_path
    try:
        resolved = candidate_path.resolve()
        resolved.relative_to(root_path)
    except (ValueError, RuntimeError):
        logger.warning(f"Path traversal attempt or unresolvable path: {candidate_path}")
        return None

    if resolved.is_file() and resolved.stat().st_size > 0:
        return resolved

    # Fallback check if batch has non-standard folder layout
    if not resolved.is_file():
        # Check standard Keyframes_L{batch_num} if split didn't match
        alt_folder = f"Keyframes_L{batch_num}"
        if alt_folder != batch_folder:
            alt_path = (
                root_path / alt_folder / "keyframes" / folder_video_id / frame_filename
            )
            try:
                alt_resolved = alt_path.resolve()
                alt_resolved.relative_to(root_path)
                if alt_resolved.is_file() and alt_resolved.stat().st_size > 0:
                    return alt_resolved
            except (ValueError, RuntimeError):
                pass

    return None


class LocalKeyframeStore:
    """Dependency-injectable store for local keyframe resolution."""

    def __init__(self, local_root: Path | str | None = None):
        self.local_root = get_resolved_local_keyframe_root(local_root)

    def resolve(
        self,
        video_id: str | None = None,
        frame_id: int | None = None,
        relative_path: str | None = None,
    ) -> Path | None:
        return resolve_local_keyframe(
            video_id=video_id,
            frame_id=frame_id,
            relative_path=relative_path,
            local_root=self.local_root,
        )
