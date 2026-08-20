import pytest

from app.domain.candidate import create_candidate
from app.domain.enums import SearchEngineType
from app.fusion.dedup import dedup_candidates
from app.fusion.grouping import group_candidates_by_video
from app.fusion.rrf import FusedCandidate, RRFFusion
from app.retrieval.registry import RetrievalTrace


def test_rrf_fusion_calculation():
    cand1 = create_candidate("V001", 100, SearchEngineType.VISUAL, score=0.9, rank=1)
    cand2 = create_candidate("V001", 100, SearchEngineType.CAPTION, score=0.85, rank=2)
    cand3 = create_candidate("V002", 200, SearchEngineType.VISUAL, score=0.8, rank=2)
    fused = RRFFusion(rrf_k=60).fuse(
        RetrievalTrace(visual=[cand1, cand3], caption=[cand2]), top_k=10
    )

    assert len(fused) == 2
    assert fused[0].candidate.video_id == "V001"
    assert fused[0].fused_score == pytest.approx((1 / 61) + (1 / 62), abs=1e-4)


def test_dedup_candidates_temporal_and_diversity():
    candidates = [
        FusedCandidate(
            candidate=create_candidate(
                "V001", 100, SearchEngineType.VISUAL, score=0.9, rank=1
            ),
            fused_score=0.05,
        ),
        FusedCandidate(
            candidate=create_candidate(
                "V001", 110, SearchEngineType.VISUAL, score=0.88, rank=2
            ),
            fused_score=0.048,
        ),
        FusedCandidate(
            candidate=create_candidate(
                "V001", 500, SearchEngineType.VISUAL, score=0.8, rank=3
            ),
            fused_score=0.04,
        ),
        FusedCandidate(
            candidate=create_candidate(
                "V002", 100, SearchEngineType.VISUAL, score=0.85, rank=4
            ),
            fused_score=0.045,
        ),
    ]
    deduped = dedup_candidates(candidates, frame_threshold=25, max_per_video=3)
    assert [
        item.candidate.frame_id for item in deduped if item.candidate.video_id == "V001"
    ] == [100, 500]


def test_group_candidates_by_video():
    candidates = [
        FusedCandidate(
            candidate=create_candidate(
                "V001", 100, SearchEngineType.VISUAL, score=0.9, rank=1
            ),
            fused_score=0.05,
        ),
        FusedCandidate(
            candidate=create_candidate(
                "V001", 500, SearchEngineType.VISUAL, score=0.8, rank=3
            ),
            fused_score=0.04,
        ),
        FusedCandidate(
            candidate=create_candidate(
                "V002", 100, SearchEngineType.VISUAL, score=0.85, rank=2
            ),
            fused_score=0.045,
        ),
    ]
    groups = group_candidates_by_video(candidates)
    assert len(groups) == 2
    assert groups[0].video_id == "V001"
    assert groups[0].max_score == 0.05
