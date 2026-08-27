import pytest
from pydantic import ValidationError

from app.domain.candidate import create_candidate
from app.domain.enums import SearchEngineType, TaskType
from app.domain.query import EventQuery, ParsedQuery
from app.fusion.event_video import aggregate_event_candidates
from app.fusion.rrf import FusedCandidate


def _event(event_id: str, order: int) -> EventQuery:
    return EventQuery(
        event_id=event_id,
        order=order,
        raw_event=event_id,
        siglip_query=event_id,
        qwen_query=event_id,
        is_anchor=order == 1,
    )


def _fused(video_id: str, frame_id: int, timestamp: float, score: float = 1.0):
    return FusedCandidate(
        candidate=create_candidate(
            video_id=video_id,
            frame_id=frame_id,
            timestamp=timestamp,
            source=SearchEngineType.VISUAL,
            score=score,
            rank=1,
        ),
        fused_score=score,
        source_ranks={"visual": 1},
    )


def test_parsed_query_rejects_more_than_three_events():
    with pytest.raises(ValidationError):
        ParsedQuery(
            raw_query="four scenes",
            task_type=TaskType.KIS,
            retrieval_query="four scenes",
            event_queries=[_event(f"e{index}", index) for index in range(4)],
        )


def test_aggregation_keeps_nearby_frames_and_prioritizes_event_coverage():
    results = aggregate_event_candidates(
        [
            (_event("e1", 0), [_fused("complete", 10, 1.0), _fused("partial", 30, 3.0)]),
            (_event("e2", 1), [_fused("complete", 11, 2.0)]),
        ],
        top_k=10,
    )

    assert [(item.candidate.video_id, item.candidate.frame_id) for item in results[:2]] == [
        ("complete", 10),
        ("complete", 11),
    ]
    assert len([item for item in results if item.candidate.video_id == "complete"]) == 2
    assert results[0].candidate.metadata["event_coverage"] == 1.0
    assert results[0].candidate.metadata["temporal_match"] is True


def test_aggregation_merges_only_the_exact_same_frame_across_events():
    shared = _fused("video", 10, 1.0)
    results = aggregate_event_candidates(
        [(_event("e1", 0), [shared]), (_event("e2", 1), [shared])], top_k=10
    )

    assert len(results) == 1
    assert results[0].candidate.metadata["matched_events"] == ["e1", "e2"]
