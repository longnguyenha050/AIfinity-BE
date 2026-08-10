from typing import Any

from fastapi import APIRouter, Query
from pydantic import BaseModel

router = APIRouter()


class KeyframeDetail(BaseModel):
    keyframe_id: str
    video_id: str
    frame_id: int
    timestamp: float
    image_url: str
    metadata: dict[str, Any] = {}


class KeyframeNeighborsResponse(BaseModel):
    current: KeyframeDetail
    before: list[KeyframeDetail]
    after: list[KeyframeDetail]


@router.get("/keyframes/{video_id}/{frame_id}", response_model=KeyframeDetail)
async def get_keyframe_detail(video_id: str, frame_id: int):
    """Retrieve details for a specific keyframe."""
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
    """Retrieve surrounding neighbor keyframes (before and after) for video timeline navigation."""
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
