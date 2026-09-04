from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.api.dependencies import get_es_index
from app.domain.query import Language
from app.domain.result import KISCandidate, KISResult
from app.domain.retrieval import SearchInput
from app.retrieval.asr.engine import ASREngine
from app.retrieval.es_index import ElasticsearchIndex

router = APIRouter(tags=["ASR Search"])


class ASRSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    language: Language = "vi"
    top_k: int = Field(default=100, ge=1, le=500)


@router.post("/search/asr", response_model=KISResult)
async def search_asr_endpoint(
    request: ASRSearchRequest,
    es: ElasticsearchIndex = Depends(get_es_index),
) -> KISResult:
    """Search speech chunks and return real keyframes from the keyframe index."""
    candidates = await ASREngine(es_index=es).search(
        SearchInput(
            retrieval_query=request.query.strip(),
            asr_keywords=[request.query.strip()],
        ),
        top_k=request.top_k,
    )
    results = [
        KISCandidate(
            video_id=candidate.video_id,
            frame_id=candidate.frame_id,
            score=candidate.score,
            timestamp=candidate.timestamp,
            watch_url=candidate.metadata.get("watch_url"),
            keyframe_index=candidate.metadata.get("keyframe_index"),
            image_path=candidate.image_path,
            thumbnail_url=(
                f"/api/v1/keyframes/{candidate.video_id}/{candidate.frame_id}/image"
                + (
                    f"?keyframe_index={candidate.metadata['keyframe_index']}"
                    if candidate.metadata.get("keyframe_index") is not None
                    else ""
                )
            ),
            source="asr",
            rank=candidate.rank,
            metadata=candidate.metadata,
        )
        for candidate in candidates
    ]
    return KISResult(results=results)
