import asyncio
import os
import re
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

import httpx
from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.core.config import settings
from app.core.logging import logger
from app.retrieval.visual.qdrant_index import QdrantIndex

router = APIRouter()
qdrant_index = QdrantIndex()
_extract_slots = asyncio.Semaphore(max(1, settings.KEYFRAME_EXTRACT_CONCURRENCY))
_video_locks: dict[str, asyncio.Lock] = {}
_VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


class KeyframeDetail(BaseModel):
    keyframe_id: str
    video_id: str
    frame_id: int
    timestamp: float
    image_url: str
    watch_url: str | None = None
    keyframe_index: int | None = None
    metadata: dict[str, Any] = {}


class KeyframeNeighborsResponse(BaseModel):
    current: KeyframeDetail
    before: list[KeyframeDetail]
    after: list[KeyframeDetail]


def _is_youtube_url(url: str) -> bool:
    return urlparse(url).hostname in {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "youtu.be",
    }


def _youtube_video_id(url: str) -> str | None:
    parsed = urlparse(url)
    if parsed.hostname == "youtu.be":
        return parsed.path.strip("/") or None
    if parsed.hostname in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        return parse_qs(parsed.query).get("v", [None])[0]
    return None


def _cleanup_cache_sync(cache_dir: Path, keep: set[Path]) -> None:
    files: list[tuple[float, int, Path]] = []
    total_bytes = 0
    for path in cache_dir.rglob("*"):
        if not path.is_file():
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        files.append((stat.st_mtime, stat.st_size, path))
        total_bytes += stat.st_size

    for _, size, path in sorted(files, key=lambda item: item[0]):
        if total_bytes <= settings.KEYFRAME_CACHE_MAX_BYTES:
            break
        if path in keep:
            continue
        try:
            path.unlink()
            total_bytes -= size
        except OSError:
            continue


def _extract_frame_sync(video_path: Path, seek_time: float, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(".tmp.jpg")
    try:
        subprocess.run(
            [
                settings.FFMPEG_PATH,
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{max(0.0, seek_time):.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                "-y",
                str(temp_path),
            ],
            check=True,
            capture_output=True,
            timeout=settings.KEYFRAME_EXTRACT_TIMEOUT_SECONDS,
        )
        if not temp_path.is_file() or temp_path.stat().st_size == 0:
            raise RuntimeError("FFmpeg did not produce a frame")
        os.replace(temp_path, output_path)
    finally:
        temp_path.unlink(missing_ok=True)


def _extract_youtube_segment_frame_sync(
    watch_url: str, pts_time: float, output_path: Path
) -> None:
    import yt_dlp  # type: ignore[import-untyped]

    youtube_id = _youtube_video_id(watch_url)
    if not youtube_id or not _VIDEO_ID_PATTERN.fullmatch(youtube_id):
        raise RuntimeError("Invalid YouTube video ID")

    start_time = max(0.0, pts_time - 2.0)
    segment_path = output_path.with_suffix(".segment.mp4")
    options = {
        "format": (
            f"bestvideo[height<={settings.KEYFRAME_VIDEO_HEIGHT}][ext=mp4]/"
            f"best[height<={settings.KEYFRAME_VIDEO_HEIGHT}][ext=mp4]/best"
        ),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 15,
        "extractor_retries": 1,
        "retries": 1,
        "outtmpl": str(segment_path),
        "download_ranges": lambda *_: ({
            "start_time": start_time,
            "end_time": pts_time + 1.0,
        },),
        "force_keyframes_at_cuts": True,
    }
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            downloader.extract_info(watch_url, download=True)
        if not segment_path.is_file():
            raise RuntimeError("yt-dlp did not produce a video segment")
        _extract_frame_sync(segment_path, pts_time - start_time, output_path)
    except Exception as exc:
        raise RuntimeError("Unable to download the YouTube video segment") from exc
    finally:
        segment_path.unlink(missing_ok=True)


def _extract_youtube_cached_video_frame_sync(
    watch_url: str, pts_time: float, output_path: Path
) -> None:
    import yt_dlp  # type: ignore[import-untyped]

    youtube_id = _youtube_video_id(watch_url)
    if not youtube_id or not _VIDEO_ID_PATTERN.fullmatch(youtube_id):
        raise RuntimeError("Invalid YouTube video ID")

    video_path = output_path.parent.parent / "videos" / f"{youtube_id}.mp4"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    options = {
        "format": (
            f"bestvideo[height<={settings.KEYFRAME_VIDEO_HEIGHT}][ext=mp4]/"
            f"best[height<={settings.KEYFRAME_VIDEO_HEIGHT}][ext=mp4]/best"
        ),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 15,
        "extractor_retries": 1,
        "retries": 1,
        "outtmpl": str(video_path),
    }
    if not video_path.is_file():
        try:
            with yt_dlp.YoutubeDL(options) as downloader:
                downloader.extract_info(watch_url, download=True)
        except Exception as exc:
            raise RuntimeError("Unable to download the YouTube video") from exc
    if not video_path.is_file():
        raise RuntimeError("yt-dlp did not produce a video file")
    video_path.touch()

    _extract_frame_sync(video_path, pts_time, output_path)


async def _get_or_extract_frame(payload: dict[str, Any]) -> Path:
    video_id = str(payload.get("video_id", ""))
    frame_id = int(payload.get("frame_id", -1))
    watch_url = str(payload.get("watch_url", ""))
    pts_time = float(payload.get("pts_time", -1))

    if not _VIDEO_ID_PATTERN.fullmatch(video_id) or frame_id < 0:
        raise HTTPException(status_code=400, detail="Invalid keyframe identifier")
    if pts_time < 0 or not _is_youtube_url(watch_url):
        raise HTTPException(
            status_code=422,
            detail="Keyframe requires a valid YouTube URL and pts_time",
        )

    output_path = Path(settings.KEYFRAME_CACHE_DIR).resolve() / video_id / f"{frame_id}.jpg"
    if output_path.is_file():
        output_path.touch()
        return output_path

    async with _extract_slots:
        if output_path.is_file():
            output_path.touch()
            return output_path
        try:
            await asyncio.to_thread(
                _extract_youtube_segment_frame_sync, watch_url, pts_time, output_path
            )
        except RuntimeError:
            async with _video_locks.setdefault(video_id, asyncio.Lock()):
                if not output_path.is_file():
                    try:
                        await asyncio.to_thread(
                            _extract_youtube_cached_video_frame_sync,
                            watch_url,
                            pts_time,
                            output_path,
                        )
                    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                        logger.error(f"Failed to extract keyframe {video_id}/{frame_id}: {exc}")
                        raise HTTPException(
                            status_code=status.HTTP_502_BAD_GATEWAY,
                            detail="Unable to extract frame from YouTube",
                        ) from exc
        try:
            await asyncio.to_thread(
                _cleanup_cache_sync,
                Path(settings.KEYFRAME_CACHE_DIR).resolve(),
                {output_path},
            )
        except OSError as exc:
            logger.error(f"Failed to extract keyframe {video_id}/{frame_id}: {exc}")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Unable to extract frame from YouTube",
            ) from exc
    return output_path
def _get_sort_key(p: dict[str, Any]) -> int:
    idx = p.get("keyframe_index")
    if isinstance(idx, int):
        return idx
    fid = p.get("frame_id")
    return int(fid) if isinstance(fid, (int, float)) else 0


def _payload_to_detail(payload: dict) -> KeyframeDetail:
    video_id = str(payload.get("video_id", ""))
    frame_id = int(payload.get("frame_id", 0))
    pts_time = payload.get("pts_time")
    timestamp = float(pts_time) if pts_time is not None else float(frame_id / 25.0)
    image_url = f"/api/v1/keyframes/{quote(video_id, safe='')}/{frame_id}/image"

    return KeyframeDetail(
        keyframe_id=str(payload.get("full_keyframe_id") or f"{video_id}/{frame_id:04d}"),
        video_id=video_id,
        frame_id=frame_id,
        timestamp=timestamp,
        image_url=image_url,
        watch_url=payload.get("watch_url"),
        keyframe_index=payload.get("keyframe_index"),
        metadata=payload,
    )


@router.get("/keyframes/{video_id}/{frame_id}/image", response_class=FileResponse)
async def get_keyframe_image(video_id: str, frame_id: int):
    """Extract and cache the exact YouTube frame at the Qdrant pts_time."""
    if not settings.QDRANT_URL:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Qdrant is not configured",
        )
    try:
        payload = await qdrant_index.get_keyframe(video_id, frame_id)
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.error(f"Failed to fetch keyframe from Qdrant: {exc}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Qdrant service unavailable",
        ) from exc
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Keyframe not found: {video_id}/{frame_id}",
        )

    image_path = await _get_or_extract_frame(payload)
    return FileResponse(
        image_path,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )

@router.get("/keyframes/{video_id}/{frame_id}", response_model=KeyframeDetail)
async def get_keyframe_detail(video_id: str, frame_id: int):
    """Retrieve details for a specific keyframe from Qdrant or fallback."""
    if settings.is_visual_retrieval_configured:
        try:
            payload = await qdrant_index.get_keyframe(video_id, frame_id)
            if payload:
                return _payload_to_detail(payload)
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Keyframe not found: {video_id}/{frame_id}",
            )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            logger.error(f"Failed to fetch keyframe from Qdrant: {exc}")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Qdrant service unavailable: {exc}",
            ) from exc
    # Fallback / mock when not in Qdrant or Qdrant unavailable
    timestamp = float(frame_id / 25.0)
    keyframe_id = f"{video_id}/{frame_id:04d}"
    image_url = f"/data/mock/images/{video_id}_{frame_id:04d}.jpg"

    return KeyframeDetail(
        keyframe_id=keyframe_id,
        video_id=video_id,
        frame_id=frame_id,
        timestamp=timestamp,
        image_url=image_url,
        metadata={
            "caption": f"Sample keyframe scene from {video_id} at frame {frame_id}",
            "ocr_text": "HTV PHIM TƯỆT VỜI",
            "asr_text": "Xin kính chào quý vị và các bạn",
            "objects": ["person", "car", "building"],
        },
    )


@router.get(
    "/keyframes/{video_id}/{frame_id}/neighbors",
    response_model=KeyframeNeighborsResponse,
)
async def get_keyframe_neighbors(
    video_id: str,
    frame_id: int,
    before: int = Query(default=5, ge=1, le=20),
    after: int = Query(default=5, ge=1, le=20),
    frame_step: int = Query(default=10, ge=1, le=100),
):
    """Retrieve surrounding neighbor keyframes sorted by keyframe_index from Qdrant."""
    if settings.is_visual_retrieval_configured:
        try:
            all_points = await qdrant_index.get_video_keyframes(video_id, limit=2000)
            if not all_points:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"No keyframes found for video: {video_id}",
                )

            sorted_points = sorted(all_points, key=_get_sort_key)

            curr_idx = -1
            for idx, p in enumerate(sorted_points):
                if p.get("frame_id") == frame_id:
                    curr_idx = idx
                    break

            if curr_idx == -1:
                curr_idx = min(
                    range(len(sorted_points)),
                    key=lambda i: abs(sorted_points[i].get("frame_id", 0) - frame_id),
                )

            current_detail = _payload_to_detail(sorted_points[curr_idx])
            start_before = max(0, curr_idx - before)
            before_details = [
                _payload_to_detail(p) for p in sorted_points[start_before:curr_idx]
            ]
            end_after = min(len(sorted_points), curr_idx + 1 + after)
            after_details = [
                _payload_to_detail(p) for p in sorted_points[curr_idx + 1:end_after]
            ]

            return KeyframeNeighborsResponse(
                current=current_detail,
                before=before_details,
                after=after_details,
            )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            logger.error(f"Failed to fetch keyframe neighbors from Qdrant: {exc}")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Qdrant service unavailable: {exc}",
            ) from exc
    # Step-based fallback for dev / mock mode
    current = await get_keyframe_detail(video_id, frame_id)
    before_frames: list[KeyframeDetail] = []
    for i in range(before, 0, -1):
        prev_fid = max(1, frame_id - (i * frame_step))
        before_frames.append(await get_keyframe_detail(video_id, prev_fid))

    after_frames: list[KeyframeDetail] = []
    for i in range(1, after + 1):
        next_fid = frame_id + (i * frame_step)
        after_frames.append(await get_keyframe_detail(video_id, next_fid))

    return KeyframeNeighborsResponse(
        current=current, before=before_frames, after=after_frames
    )
