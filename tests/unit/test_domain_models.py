import pytest
from pydantic import ValidationError

from app.domain.candidate import Candidate, create_candidate, generate_candidate_id
from app.domain.enums import QueryState, SearchEngineType, TaskType
from app.domain.query import (
    EnhancedQuery,
    OOVEntity,
    ParsedQuery,
    SearchStrategy,
)
from app.domain.result import KISCandidate, KISResult, QAResult, TRAKEResult


def test_enums():
    assert TaskType.KIS == "KIS"
    assert TaskType.QA == "QA"
    assert TaskType.TRAKE == "TRAKE"
    assert SearchEngineType.VISUAL == "visual"
    assert QueryState.CREATED == "CREATED"


def test_candidate_valid():
    cand = create_candidate(
        video_id="L01_V001",
        frame_id=1500,
        source=SearchEngineType.VISUAL,
        score=0.95,
        rank=1,
    )
    assert cand.video_id == "L01_V001"
    assert cand.frame_id == 1500
    assert cand.rank == 1
    assert cand.score == 0.95
    assert cand.source == SearchEngineType.VISUAL
    assert cand.keyframe_id == "L01_V001/1500"
    assert len(cand.candidate_id) > 0


def test_candidate_invalid_rank():
    with pytest.raises(ValidationError):
        Candidate(
            candidate_id="abc",
            keyframe_id="L01_V001/0001",
            video_id="L01_V001",
            frame_id=1,
            source=SearchEngineType.VISUAL,
            score=0.5,
            rank=0,
        )


def test_candidate_deterministic_id():
    id1 = generate_candidate_id("L01_V001", 1500, SearchEngineType.VISUAL)
    id2 = generate_candidate_id("L01_V001", 1500, SearchEngineType.VISUAL)
    assert id1 == id2


def test_parsed_query():
    pq = ParsedQuery(
        raw_query="Người đàn ông mặc áo đỏ đang đạp xe.",
        task_type=TaskType.KIS,
        retrieval_query="man in red shirt riding bicycle",
        sub_queries=["man in red shirt", "riding bicycle"],
        entities=["man", "bicycle"],
        search_strategy=SearchStrategy(visual=True, caption=True),
    )
    assert pq.task_type == TaskType.KIS
    assert pq.search_strategy.visual is True
    assert pq.search_strategy.ocr is False


def test_enhanced_query():
    eq = EnhancedQuery(
        semantic_queries=["man riding bike", "person cycling"],
        visual_queries=["man in red shirt on bicycle"],
        keyword_queries=["man", "red shirt", "bicycle"],
    )
    assert len(eq.semantic_queries) == 2
    assert len(eq.visual_queries) == 1


def test_oov_entity():
    oov = OOVEntity(name="Vinamilk", type="brand", needs_external_visual_reference=True)
    assert oov.name == "Vinamilk"
    assert oov.needs_external_visual_reference is True


def test_result_schemas():
    kis = KISResult(
        results=[KISCandidate(video_id="L01_V001", frame_id=1500, score=0.92)]
    )
    assert kis.task_type == TaskType.KIS
    assert kis.results[0].video_id == "L01_V001"

    qa = QAResult(video_id="L05_V005", frame_id=888, answer="blue", confidence=0.94)
    assert qa.task_type == TaskType.QA
    assert qa.answer == "blue"

    trake = TRAKEResult(video_id="L10_V010", frame_ids=[101, 150, 203, 251])
    assert trake.task_type == TaskType.TRAKE
    assert len(trake.frame_ids) == 4
