from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from app.api.dependencies import get_es_index, get_qdrant_index
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.visual.qdrant_index import QdrantIndex

router = APIRouter(tags=["library"])

_VIDEO_ID_RE = re.compile(r"^(L(?P<batch>\d+)(?P<suffix>[A-Za-z]*))_(V(?P<video>\d+))$")


class LibraryFrame(BaseModel):
    frame_id: int
    keyframe_index: int | None = None
    timestamp: float | None = None
    image_url: str
    watch_url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class LibraryBatchSummary(BaseModel):
    batch_id: str
    video_count: int
    frame_count: int


class LibraryVideoSummary(BaseModel):
    video_id: str
    frame_count: int


class LibraryVideo(BaseModel):
    video_id: str
    frame_count: int
    frames: list[LibraryFrame] = Field(default_factory=list)


class LibraryBatch(BaseModel):
    batch_id: str
    video_count: int
    frame_count: int
    videos: list[LibraryVideo]


class LibraryResponse(BaseModel):
    total_batches: int
    total_videos: int
    total_frames: int
    groups: list[LibraryBatch]


class LibraryVideoPage(BaseModel):
    video_id: str
    page: int
    page_size: int
    total_frames: int
    total_pages: int
    frames: list[LibraryFrame]


def _video_parts(video_id: str) -> tuple[str, int, str, int] | None:
    match = _VIDEO_ID_RE.fullmatch(video_id)
    if match is None:
        return None
    return (
        match.group(1),
        int(match.group("batch")),
        match.group("suffix").lower(),
        int(match.group("video")),
    )


def _frame_sort_key(payload: dict[str, Any]) -> tuple[int, int]:
    keyframe_index = payload.get("keyframe_index")
    frame_id = payload.get("frame_id")
    try:
        index = int(keyframe_index)
    except (TypeError, ValueError):
        index = int(frame_id)
    return index, int(frame_id)


def build_library(
    payloads: list[dict[str, Any]], *, include_frames: bool
) -> LibraryResponse:
    videos: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    video_parts: dict[str, tuple[str, int, str, int]] = {}

    for payload in payloads:
        video_id = str(payload.get("video_id", ""))
        parts = _video_parts(video_id)
        try:
            frame_id = int(payload.get("frame_id"))
        except (TypeError, ValueError):
            continue
        if parts is None or frame_id < 0:
            continue
        # A database may contain the same frame in more than one vector entry.
        videos[video_id].setdefault(frame_id, payload)
        video_parts[video_id] = parts

    grouped: dict[str, list[str]] = defaultdict(list)
    for video_id, (batch_id, _, _, _) in video_parts.items():
        grouped[batch_id].append(video_id)

    def batch_key(batch_id: str) -> tuple[int, str]:
        _, number, suffix, _ = video_parts[grouped[batch_id][0]]
        return number, suffix

    groups: list[LibraryBatch] = []
    for batch_id in sorted(grouped, key=batch_key):
        library_videos: list[LibraryVideo] = []
        sorted_video_ids = sorted(
            grouped[batch_id],
            key=lambda value: (
                video_parts[value][3],
                value.lower(),
            ),
        )
        for video_id in sorted_video_ids:
            ordered_payloads = sorted(videos[video_id].values(), key=_frame_sort_key)
            frames: list[LibraryFrame] = []
            if include_frames:
                for payload in ordered_payloads:
                    frame_id = int(payload["frame_id"])
                    raw_index = payload.get("keyframe_index")
                    try:
                        keyframe_index = int(raw_index) if raw_index is not None else None
                    except (TypeError, ValueError):
                        keyframe_index = None
                    image_url = (
                        f"/api/v1/keyframes/{quote(video_id, safe='')}/{frame_id}/image"
                    )
                    if keyframe_index is not None:
                        image_url += f"?keyframe_index={keyframe_index}"
                    raw_time = payload.get("pts_time")
                    try:
                        timestamp = float(raw_time) if raw_time is not None else None
                    except (TypeError, ValueError):
                        timestamp = None
                    frames.append(
                        LibraryFrame(
                            frame_id=frame_id,
                            keyframe_index=keyframe_index,
                            timestamp=timestamp,
                            image_url=image_url,
                            watch_url=payload.get("watch_url"),
                        )
                    )
            library_videos.append(
                LibraryVideo(
                    video_id=video_id,
                    frame_count=len(ordered_payloads),
                    frames=frames,
                )
            )

        groups.append(
            LibraryBatch(
                batch_id=batch_id,
                video_count=len(library_videos),
                frame_count=sum(video.frame_count for video in library_videos),
                videos=library_videos,
            )
        )

    return LibraryResponse(
        total_batches=len(groups),
        total_videos=len(videos),
        total_frames=sum(len(frames) for frames in videos.values()),
        groups=groups,
    )


@router.get("/library", response_model=LibraryResponse)
async def get_library(
    include_frames: bool = Query(
        default=False,
        description="Include every frame. Keep false for the lightweight sidebar tree.",
    ),
    qdrant: QdrantIndex = Depends(get_qdrant_index),
) -> LibraryResponse:
    """Return all database frames grouped naturally by L**, then V**."""
    try:
        payloads = await qdrant.get_all_keyframes()
    except Exception as exc:  # noqa: BLE001 - convert upstream failure to API contract
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Keyframe database is unavailable",
        ) from exc
    return build_library(payloads, include_frames=include_frames)


@router.get("/library/batches", response_model=list[LibraryBatchSummary])
async def get_library_batches(
    es: ElasticsearchIndex = Depends(get_es_index),
) -> list[LibraryBatchSummary]:
    """Lightweight initial request: list only L** groups."""
    try:
        return [LibraryBatchSummary(**item) for item in await es.get_library_batches()]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail="Library database is unavailable") from exc


@router.get(
    "/library/batches/{batch_id}/videos",
    response_model=list[LibraryVideoSummary],
)
async def get_library_batch_videos(
    batch_id: str,
    es: ElasticsearchIndex = Depends(get_es_index),
) -> list[LibraryVideoSummary]:
    """Load V** groups only after the user expands one L** group."""
    try:
        return [LibraryVideoSummary(**item) for item in await es.get_library_videos(batch_id)]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail="Library database is unavailable") from exc


@router.get("/library/videos/{video_id}", response_model=LibraryVideoPage)
async def get_library_video(
    video_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=24, ge=1, le=100),
    es: ElasticsearchIndex = Depends(get_es_index),
) -> LibraryVideoPage:
    """Load one real Elasticsearch page with complete frame metadata."""
    try:
        total_frames, payloads = await es.get_library_frame_page(video_id, page, page_size)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Library database is unavailable",
        ) from exc
    if total_frames == 0:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")
    total_pages = max(1, math.ceil(total_frames / page_size))
    if page > total_pages:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Library page not found")
    frames: list[LibraryFrame] = []
    for payload in payloads:
        frame_id = int(payload.get("frame_id", 0))
        raw_index = payload.get("keyframe_index")
        try:
            keyframe_index = int(raw_index) if raw_index is not None else None
        except (TypeError, ValueError):
            keyframe_index = None
        if keyframe_index is None:
            filename = str(payload.get("keyframe_filename") or "")
            relative_path = str(payload.get("relative_keyframe_path") or "")
            index_match = re.search(r"(?:^|[/\\])(\d+)\.[^./\\]+$", relative_path)
            if index_match is None:
                index_match = re.match(r"^(\d+)", filename)
            if index_match is not None:
                keyframe_index = int(index_match.group(1))
        raw_time = payload.get("pts_time")
        timestamp = float(raw_time) if raw_time is not None else None
        image_url = f"/api/v1/keyframes/{quote(video_id, safe='')}/{frame_id}/image"
        if keyframe_index is not None:
            image_url += f"?keyframe_index={keyframe_index}"
        frames.append(LibraryFrame(
            frame_id=frame_id,
            keyframe_index=keyframe_index,
            timestamp=timestamp,
            image_url=image_url,
            watch_url=payload.get("watch_url"),
            metadata=payload,
        ))
    return LibraryVideoPage(
        video_id=video_id,
        page=page,
        page_size=page_size,
        total_frames=total_frames,
        total_pages=total_pages,
        frames=frames,
    )
