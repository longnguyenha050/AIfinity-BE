import hashlib
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.domain.enums import SearchEngineType


class Candidate(BaseModel):
    candidate_id: str
    keyframe_id: str
    video_id: str
    frame_id: int
    timestamp: float | None = None
    image_path: str | None = None
    source: SearchEngineType
    score: float
    rank: int
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("rank")
    @classmethod
    def validate_rank(cls, v: int) -> int:
        if v < 1:
            raise ValueError("rank must be >= 1")
        return v

    @field_validator("score")
    @classmethod
    def validate_score(cls, v: float) -> float:
        if not isinstance(v, (int, float)):
            raise TypeError("score must be a number")
        return float(v)


def generate_candidate_id(
    video_id: str, frame_id: int, source: str | SearchEngineType
) -> str:
    source_str = source.value if isinstance(source, SearchEngineType) else str(source)
    raw = f"{video_id}_{frame_id}_{source_str}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def create_candidate(
    video_id: str,
    frame_id: int,
    source: SearchEngineType,
    score: float,
    rank: int,
    keyframe_id: str | None = None,
    timestamp: float | None = None,
    image_path: str | None = None,
    candidate_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Candidate:
    if keyframe_id is None:
        keyframe_id = f"{video_id}/{frame_id:04d}"
    if candidate_id is None:
        candidate_id = generate_candidate_id(video_id, frame_id, source)

    return Candidate(
        candidate_id=candidate_id,
        keyframe_id=keyframe_id,
        video_id=video_id,
        frame_id=frame_id,
        timestamp=timestamp,
        image_path=image_path,
        source=source,
        score=score,
        rank=rank,
        metadata=metadata or {},
    )
