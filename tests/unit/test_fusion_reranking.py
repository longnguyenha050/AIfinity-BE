import pytest

from app.domain.candidate import create_candidate
from app.domain.enums import SearchEngineType, TaskType
from app.domain.query import ParsedQuery, SearchStrategy
from app.fusion.dedup import dedup_candidates
from app.fusion.grouping import group_candidates_by_video
from app.fusion.rrf import FusedCandidate, RRFFusion
from app.reranking.gpt54mini import GPT54MiniReranker
from app.reranking.router import should_use_vlm
from app.retrieval.registry import RetrievalTrace


def test_rrf_fusion_calculation():
    cand1 = create_candidate("V001", 100, SearchEngineType.VISUAL, score=0.9, rank=1)
    cand2 = create_candidate("V001", 100, SearchEngineType.CAPTION, score=0.85, rank=2)
    cand3 = create_candidate("V002", 200, SearchEngineType.VISUAL, score=0.8, rank=2)

    trace = RetrievalTrace(visual=[cand1, cand3], caption=[cand2])

    fusion = RRFFusion(rrf_k=60)
    fused: list[FusedCandidate] = fusion.fuse(trace, top_k=10)

    assert len(fused) == 2
    # V001/0100 appears in both Visual (rank 1) and Caption (rank 2)
    top_cand = fused[0]
    assert top_cand.candidate.video_id == "V001"

    # Expected score = 1.0 / (60 + 1) + 1.0 / (60 + 2) = 0.016393 + 0.016129 = 0.032522
    expected_score = (1.0 / 61.0) + (1.0 / 62.0)
    assert pytest.approx(top_cand.fused_score, abs=1e-4) == expected_score
    assert SearchEngineType.VISUAL in top_cand.source_ranks
    assert SearchEngineType.CAPTION in top_cand.source_ranks


def test_dedup_candidates_temporal_and_diversity():
    # 3 candidates from V001 within 20 frames of each other
    c1 = FusedCandidate(
        candidate=create_candidate(
            "V001", 100, SearchEngineType.VISUAL, score=0.9, rank=1
        ),
        fused_score=0.05,
    )
    c2 = FusedCandidate(
        candidate=create_candidate(
            "V001", 110, SearchEngineType.VISUAL, score=0.88, rank=2
        ),
        fused_score=0.048,
    )  # Near duplicate of c1
    c3 = FusedCandidate(
        candidate=create_candidate(
            "V001", 500, SearchEngineType.VISUAL, score=0.8, rank=3
        ),
        fused_score=0.04,
    )  # Distinct frame
    c4 = FusedCandidate(
        candidate=create_candidate(
            "V002", 100, SearchEngineType.VISUAL, score=0.85, rank=4
        ),
        fused_score=0.045,
    )

    candidates = [c1, c2, c3, c4]

    # Frame threshold = 25 frames
    deduped = dedup_candidates(candidates, frame_threshold=25, max_per_video=3)

    # c2 should be removed because abs(110 - 100) = 10 < 25
    video1_frames = [
        c.candidate.frame_id for c in deduped if c.candidate.video_id == "V001"
    ]
    assert 110 not in video1_frames
    assert 100 in video1_frames
    assert 500 in video1_frames
    assert len(deduped) == 3


def test_group_candidates_by_video():
    c1 = FusedCandidate(
        candidate=create_candidate(
            "V001", 100, SearchEngineType.VISUAL, score=0.9, rank=1
        ),
        fused_score=0.05,
    )
    c2 = FusedCandidate(
        candidate=create_candidate(
            "V001", 500, SearchEngineType.VISUAL, score=0.8, rank=3
        ),
        fused_score=0.04,
    )
    c3 = FusedCandidate(
        candidate=create_candidate(
            "V002", 100, SearchEngineType.VISUAL, score=0.85, rank=2
        ),
        fused_score=0.045,
    )

    groups = group_candidates_by_video([c1, c2, c3])
    assert len(groups) == 2
    assert groups[0].video_id == "V001"
    assert groups[0].max_score == 0.05
    assert len(groups[0].candidates) == 2


def test_vlm_router():
    # Spatial relation triggers VLM
    spatial_pq = ParsedQuery(
        raw_query="Người sau xe bus",
        task_type=TaskType.KIS,
        retrieval_query="person behind bus",
        spatial_relations=["behind"],
        search_strategy=SearchStrategy(),
    )
    assert should_use_vlm(spatial_pq, []) is True

    # Simple query without spatial or multiple entities
    simple_pq = ParsedQuery(
        raw_query="Người đạp xe",
        task_type=TaskType.KIS,
        retrieval_query="man riding bike",
        search_strategy=SearchStrategy(),
    )
    assert should_use_vlm(simple_pq, []) is False


@pytest.mark.asyncio
async def test_gpt54mini_reranker_mock_fallback():
    reranker = GPT54MiniReranker(client=None, vlm_weight=0.75)

    c1 = FusedCandidate(
        candidate=create_candidate(
            "V001", 100, SearchEngineType.VISUAL, score=0.9, rank=1
        ),
        fused_score=0.05,
    )
    c2 = FusedCandidate(
        candidate=create_candidate(
            "V002", 200, SearchEngineType.VISUAL, score=0.8, rank=2
        ),
        fused_score=0.04,
    )

    reranked = await reranker.rerank("man riding bike", [c1, c2], top_k=2)
    assert len(reranked) == 2
    assert reranked[0].final_score >= reranked[1].final_score
    assert len(reranked[0].evidence) > 0
