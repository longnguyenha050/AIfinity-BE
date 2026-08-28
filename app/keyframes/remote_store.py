"""Keyframe image fallback for deployments without the local WebP dataset.

Two problems this solves, both only on machines that lack the ~30GB keyframe
pack (dev boxes, and any TRAKE frame that is not itself an indexed keyframe):

1. **No local file.** `KEYFRAME_REMOTE_BASE` names another deployment's
   `/api/v1` base that does hold the images; they are proxied from there.
2. **A bare frame id.** TRAKE emits DP/refined/hedged frames that are not
   keyframe ordinals, so neither store can resolve them directly. The
   nearest true keyframe is resolved through Qdrant (cached per video).

Configuration is read from the environment directly rather than added to
`app/core/config.py`, so enabling this costs the shared settings module no
diff. Unset `KEYFRAME_REMOTE_BASE` disables all of it.
"""

from __future__ import annotations

import httpx
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.logging import logger


class _RemoteKeyframeSettings(BaseSettings):
    """Scoped settings so `app/core/config.py` needs no diff for this feature."""

    # Another deployment's `/api/v1` base, e.g. "https://host/api/v1".
    # Unset disables the remote fallback entirely.
    KEYFRAME_REMOTE_BASE: str = ""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


#: Read at call time (not import time) so deployments and tests can toggle
#: the fallback by patching this settings object.
remote_settings = _RemoteKeyframeSettings()


def remote_base() -> str:
    """Configured remote `/api/v1` base, or "" when the fallback is off."""
    return remote_settings.KEYFRAME_REMOTE_BASE.rstrip("/")

_client: httpx.AsyncClient | None = None

#: video_id -> sorted [(frame_id, keyframe_index)], for nearest lookups.
_video_keyframes: dict[str, list[tuple[int, int]]] = {}
_VIDEO_CACHE_MAX = 64


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=10.0)
    return _client


async def nearest_keyframe_index(
    qdrant_index, video_id: str, frame_id: int
) -> int | None:
    """Keyframe ordinal nearest an arbitrary source-video frame id."""
    if qdrant_index is None:
        return None
    pairs = _video_keyframes.get(video_id)
    if pairs is None:
        try:
            points = await qdrant_index.get_video_keyframes(video_id, limit=2000)
        except Exception as exc:  # noqa: BLE001 - fallback path, never fatal
            logger.debug(f"nearest-keyframe lookup failed for {video_id}: {exc}")
            return None
        pairs = sorted(
            (int(p["frame_id"]), int(p["keyframe_index"]))
            for p in points
            if p.get("frame_id") is not None and p.get("keyframe_index") is not None
        )
        if len(_video_keyframes) >= _VIDEO_CACHE_MAX:
            _video_keyframes.pop(next(iter(_video_keyframes)))
        _video_keyframes[video_id] = pairs
    if not pairs:
        return None
    return min(pairs, key=lambda pair: abs(pair[0] - frame_id))[1]


async def fetch_remote_keyframe(
    video_id: str, frame_id: int, keyframe_index: int | None = None
) -> bytes | None:
    """Fetch one keyframe WebP from the remote deployment; None on any miss."""
    base = remote_base()
    if not base:
        return None
    url = f"{base}/keyframes/{video_id}/{frame_id}/image"
    if keyframe_index is not None:
        url += f"?keyframe_index={keyframe_index}"
    try:
        response = await _get_client().get(url)
        if response.status_code == 200 and response.headers.get(
            "content-type", ""
        ).startswith("image/"):
            return response.content
        logger.debug(
            f"remote keyframe miss {video_id}/{frame_id}: {response.status_code}"
        )
    except httpx.HTTPError as exc:
        logger.debug(f"remote keyframe fetch failed {video_id}/{frame_id}: {exc}")
    return None


async def serve_fallback_keyframe(
    video_id: str,
    frame_id: int,
    keyframe_index: int | None,
    qdrant_index=None,
) -> bytes | None:
    """Full fallback chain for one image: resolve ordinal, then fetch remote."""
    resolved = keyframe_index
    if resolved is None:
        resolved = await nearest_keyframe_index(qdrant_index, video_id, frame_id)
    return await fetch_remote_keyframe(video_id, frame_id, resolved)
