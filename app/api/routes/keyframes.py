from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from app.api.dependencies import get_es_index, get_qdrant_index
from app.core.config import settings
from app.core.logging import logger
from app.keyframes.local_store import resolve_local_keyframe
from app.keyframes.remote_store import serve_fallback_keyframe
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.visual.qdrant_index import QdrantIndex

router = APIRouter()


class KeyframeDetail(BaseModel):
    keyframe_id: str
    video_id: str
    frame_id: int
    timestamp: float
    image_url: str
    watch_url: str | None = None
    keyframe_index: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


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


def _payload_to_detail(payload: dict[str, Any]) -> KeyframeDetail:
    video_id = str(payload.get("video_id", ""))
    frame_id = int(payload.get("frame_id", 0))
    pts_time = payload.get("pts_time")
    timestamp = float(pts_time) if pts_time is not None else float(frame_id / 25.0)
    keyframe_index = payload.get("keyframe_index")
    try:
        local_frame_index = int(keyframe_index) if keyframe_index is not None else None
    except (TypeError, ValueError):
        local_frame_index = None
    if local_frame_index is None:
        filename = str(payload.get("keyframe_filename") or "")
        relative_path = str(payload.get("relative_keyframe_path") or "")
        index_match = re.search(r"(?:^|[/\\])(\d+)\.[^./\\]+$", relative_path)
        if index_match is None:
            index_match = re.match(r"^(\d+)", filename)
        if index_match is not None:
            local_frame_index = int(index_match.group(1))
    image_url = f"/api/v1/keyframes/{quote(video_id, safe='')}/{frame_id}/image"
    if local_frame_index is not None:
        image_url += f"?keyframe_index={local_frame_index}"

    return KeyframeDetail(
        keyframe_id=str(
            payload.get("full_keyframe_id") or f"{video_id}/{frame_id:03d}"
        ),
        video_id=video_id,
        frame_id=frame_id,
        timestamp=timestamp,
        image_url=image_url,
        watch_url=payload.get("watch_url"),
        keyframe_index=local_frame_index,
        metadata=payload,
    )


@router.get("/keyframes/{video_id}/{frame_id}/image", response_class=FileResponse)
async def get_keyframe_image(
    video_id: str,
    frame_id: int,
    keyframe_index: int | None = Query(default=None, ge=1),
    qdrant: QdrantIndex = Depends(get_qdrant_index),
    es: ElasticsearchIndex = Depends(get_es_index),
):
    """Serve local WebP using keyframe_index (not the original video frame id)."""
    # `frame_id` is the source-video frame (e.g. 28719), while the local
    # dataset uses the ordinal keyframe name (e.g. 225.webp). Search results
    # provide keyframe_index, so use it whenever available.
    # Older clients and cached library pages may only send video_id/frame_id.
    # Resolve the ordinal filename from ES so those short URLs still work.
    resolved_keyframe_index = keyframe_index
    if resolved_keyframe_index is None and settings.is_es_configured:
        try:
            payload = await es.get_keyframe(video_id, frame_id)
            if payload:
                resolved_keyframe_index = _payload_to_detail(payload).keyframe_index
        except Exception as exc:
            # Image serving must retain its local/remote fallback behavior when
            # ES is temporarily unavailable.
            logger.warning(
                f"Failed to resolve keyframe index from Elasticsearch for "
                f"{video_id}/{frame_id}: {exc}"
            )

    # Retain ordinal-only local development mode when ES is disabled. In a
    # configured deployment, however, an ES miss means this is not a known
    # keyframe; treating source frame_id as an ordinal can silently show the
    # wrong image (especially for small frame numbers).
    local_file_index = resolved_keyframe_index
    if local_file_index is None and not settings.is_es_configured:
        local_file_index = frame_id
    local_path = (
        resolve_local_keyframe(video_id=video_id, frame_id=local_file_index)
        if local_file_index is not None
        else None
    )
    if local_path is not None:
        return FileResponse(
            local_path,
            media_type="image/webp",
            # Keyframe files can be corrected or backfilled after a query has
            # already been opened. Never let the browser retain an old image
            # (or a previously missing one) for this stable-looking URL.
            headers={"Cache-Control": "no-store, max-age=0"},
        )

    # No local file: proxy from a remote deployment when one is configured,
    # resolving bare frame ids (TRAKE emits non-keyframe frames) on the way.
    # Inert unless KEYFRAME_REMOTE_BASE is set. See keyframes/remote_store.py.
    remote = await serve_fallback_keyframe(
        video_id, frame_id, resolved_keyframe_index, qdrant
    )
    if remote is not None:
        return Response(
            content=remote,
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    logger.warning(
        f"Local keyframe image not found: {video_id}/"
        f"source_frame={frame_id}/keyframe_index={local_file_index}"
    )
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail={
            "message": f"Keyframe image not found: {video_id}/{frame_id}",
            "video_id": video_id,
            "frame_id": frame_id,
            "keyframe_index": resolved_keyframe_index,
        },
    )


@router.get("/keyframes/{video_id}/{frame_id}", response_model=KeyframeDetail)
async def get_keyframe_detail(
    video_id: str,
    frame_id: int,
    es: ElasticsearchIndex = Depends(get_es_index),
    keyframe_index: int | None = Query(default=None, ge=1),
    allow_video_fallback: bool = Query(default=False),
):
    """Retrieve keyframe metadata from Elasticsearch, with a local fallback."""
    if settings.is_es_configured:
        try:
            payload = await es.get_keyframe(video_id, frame_id)
            if payload:
                payload["exact_metadata_match"] = True
                return _payload_to_detail(payload)
            if allow_video_fallback:
                video_metadata = await es.get_video_metadata(video_id)
                if video_metadata:
                    return _payload_to_detail({
                        **video_metadata,
                        "video_id": video_id,
                        "frame_id": frame_id,
                        "exact_metadata_match": False,
                        "metadata_status": "video_fallback",
                    })
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Keyframe not found: {video_id}/{frame_id}",
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.error(f"Failed to fetch keyframe from Elasticsearch: {exc}")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Elasticsearch service unavailable: {exc}",
            ) from exc

    local_file_index = keyframe_index if keyframe_index is not None else frame_id
    local_file = resolve_local_keyframe(video_id=video_id, frame_id=local_file_index)
    if local_file is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Elasticsearch is not configured and no matching local keyframe exists.",
        )
    return KeyframeDetail(
        keyframe_id=f"{video_id}/{frame_id:03d}",
        video_id=video_id,
        frame_id=frame_id,
        timestamp=float(frame_id / 25.0),
        image_url=(
            f"/api/v1/keyframes/{quote(video_id, safe='')}/{frame_id}/image"
            + (
                f"?keyframe_index={local_file_index}"
                if keyframe_index is not None and local_file_index != frame_id
                else ""
            )
        ),
        keyframe_index=local_file_index,
        metadata={"data_source": "local_keyframe"},
    )


@router.get(
    "/keyframes/{video_id}/{frame_id}/neighbors",
    response_model=KeyframeNeighborsResponse,
)
async def get_keyframe_neighbors(
    video_id: str,
    frame_id: int,
    before: int = Query(default=10, ge=1, le=30),
    after: int = Query(default=10, ge=1, le=30),
    keyframe_index: int | None = Query(default=None, ge=1),
    qdrant: QdrantIndex = Depends(get_qdrant_index),
):
    """Retrieve surrounding neighbor keyframes sorted by keyframe_index from Qdrant."""
    if settings.is_visual_retrieval_configured:
        try:
            all_points = await qdrant.get_video_keyframes(video_id, limit=2000)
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
                _payload_to_detail(p) for p in sorted_points[curr_idx + 1 : end_after]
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

    # Local filenames are ordinal keyframe indexes, not source frame IDs. With
    # no metadata DB there is no truthful way to derive neighboring source
    # frame IDs, so return the exact current frame and no fabricated neighbors.
    current = await get_keyframe_detail(
        video_id, frame_id, keyframe_index=keyframe_index, qdrant=qdrant
    )
    return KeyframeNeighborsResponse(current=current, before=[], after=[])
