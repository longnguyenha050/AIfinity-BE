from typing import Literal

from pydantic import BaseModel, Field

from app.domain.enums import TaskType


class KISCandidate(BaseModel):
    video_id: str
    frame_id: int
    score: float
    timestamp: float | None = None
    watch_url: str | None = None
    keyframe_index: int | None = None


class KISResult(BaseModel):
    task_type: Literal[TaskType.KIS] = TaskType.KIS
    results: list[KISCandidate] = Field(default_factory=list)


class QAResult(BaseModel):
    task_type: Literal[TaskType.QA] = TaskType.QA
    video_id: str
    frame_id: int
    answer: str
    confidence: float


class TRAKEResult(BaseModel):
    task_type: Literal[TaskType.TRAKE] = TaskType.TRAKE
    video_id: str
    frame_ids: list[int] = Field(default_factory=list)
