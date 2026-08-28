from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import (
    get_qdrant_index,
    get_query_repository,
    get_workflow_router,
)
from app.core.logging import logger
from app.domain.video_scoped import VideoRetrievalRequest, VideoScopedResult
from app.retrieval.video_scoped import (
    QueryNotReadyError,
    UnsupportedTaskTypeError,
    VideoScopedRetrievalService,
)
from app.retrieval.visual.qdrant_index import QdrantIndex
from app.state.repository import QueryNotFoundError, QueryStateRepository
from app.workflow.router import WorkflowRouter

router = APIRouter()


@router.post(
    "/queries/{query_id}/videos/{video_id}/retrieve",
    response_model=VideoScopedResult,
)
async def retrieve_video_scoped_endpoint(
    query_id: str,
    video_id: str,
    req: VideoRetrievalRequest | None = None,
    repo: QueryStateRepository = Depends(get_query_repository),
    workflow_router: WorkflowRouter = Depends(get_workflow_router),
    qdrant_index: QdrantIndex = Depends(get_qdrant_index),
) -> VideoScopedResult:
    """Deep retrieval restricted to a single video.

    Ranks only the selected video's keyframes, without altering the global
    result or state. Responses are cached per query+video+config for 30
    minutes; ``force_refresh`` bypasses the cache.
    """
    request = req or VideoRetrievalRequest()
    service = VideoScopedRetrievalService(
        repo=repo, workflow_router=workflow_router, qdrant_index=qdrant_index
    )
    try:
        return await service.retrieve(query_id, video_id, request)
    except QueryNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except (QueryNotReadyError, UnsupportedTaskTypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.error(
            "Video-scoped retrieval failed for query=%s video=%s: %s",
            query_id,
            video_id,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Video-scoped retrieval failed",
        ) from exc