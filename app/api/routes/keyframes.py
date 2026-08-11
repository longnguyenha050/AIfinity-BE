from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel

from app.core.config import settings
from app.core.logging import logger
from app.retrieval.visual.qdrant_index import QdrantIndex

router = APIRouter()
qdrant_index = QdrantIndex()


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
    rel_path = (
        payload.get("relative_keyframe_path")
        or payload.get("keyframe_filename")
        or f"{video_id}_{frame_id:04d}.jpg"
    )
    image_url = f"/data/images/{rel_path}" if not str(rel_path).startswith("/") else str(rel_path)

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
