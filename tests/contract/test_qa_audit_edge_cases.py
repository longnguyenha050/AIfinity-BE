import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.domain.candidate import Candidate, generate_candidate_id
from app.domain.enums import QueryState, SearchEngineType, TaskType
from app.main import app
from app.query_understanding.mock import MockQueryUnderstandingService
from app.state.machine import InvalidStateTransitionError, QueryStateMachine
from app.state.repository import (
    QueryNotFoundError,
    QueryStateRepository,
)


@pytest.fixture
def client():
    return TestClient(app)


# ---------------------------------------------------------
# QA TEST CATEGORY 1: Candidate Domain Model & Boundaries
# ---------------------------------------------------------


def test_candidate_boundary_rank_zero():
    """QA Check: rank=0 must fail validation."""
    with pytest.raises(ValidationError) as exc:
        Candidate(
            candidate_id="cand_1",
            keyframe_id="V001/0001",
            video_id="V001",
            frame_id=1,
            source=SearchEngineType.VISUAL,
            score=0.9,
            rank=0,
        )
    assert "rank must be >= 1" in str(exc.value)


def test_candidate_boundary_rank_negative():
    """QA Check: rank < 0 must fail validation."""
    with pytest.raises(ValidationError) as exc:
        Candidate(
            candidate_id="cand_1",
            keyframe_id="V001/0001",
            video_id="V001",
            frame_id=1,
            source=SearchEngineType.VISUAL,
            score=0.9,
            rank=-5,
        )
    assert "rank must be >= 1" in str(exc.value)


def test_candidate_boundary_score_type():
    """QA Check: non-numeric score must fail validation."""
    with pytest.raises(ValidationError):
        Candidate(
            candidate_id="cand_1",
            keyframe_id="V001/0001",
            video_id="V001",
            frame_id=1,
            source=SearchEngineType.VISUAL,
            score="invalid_score",  # type: ignore
            rank=1,
        )


def test_candidate_id_determinism_consistency():
    """QA Check: Candidate ID generation is consistent for string vs Enum."""
    id_enum = generate_candidate_id("V001", 100, SearchEngineType.VISUAL)
    id_str = generate_candidate_id("V001", 100, "visual")
    assert id_enum == id_str
    assert len(id_enum) == 16


# ---------------------------------------------------------
# QA TEST CATEGORY 2: State Machine & Concurrency Audit
# ---------------------------------------------------------


def test_state_machine_illegal_jumps():
    """QA Check: Prevent skipping states in workflow."""
    illegal_transitions = [
        (QueryState.CREATED, QueryState.SEARCHING),
        (QueryState.CREATED, QueryState.COMPLETED),
        (QueryState.QUERY_PARSED, QueryState.ANSWERING),
        (QueryState.COMPLETED, QueryState.CREATED),
        (QueryState.FAILED, QueryState.SEARCHING),
    ]
    for src, dst in illegal_transitions:
        with pytest.raises(InvalidStateTransitionError):
            QueryStateMachine.validate_transition(src, dst)


@pytest.mark.asyncio
async def test_repository_query_not_found():
    """QA Check: QueryStateRepository raises QueryNotFoundError for missing IDs."""
    repo = QueryStateRepository()
    with pytest.raises(QueryNotFoundError):
        await repo.get_query("non-existent-id-12345")


@pytest.mark.asyncio
async def test_repository_audit_trail_logging():
    """QA Check: Audit log correctly records state transitions and timestamps."""
    repo = QueryStateRepository()
    rec = await repo.create_query("Sample query", mode="review")
    assert len(rec.audit_log) == 1
    assert rec.audit_log[0]["action"] == "created"

    rec2 = await repo.update_state(
        rec.query_id, QueryState.QUERY_PARSED, expected_version=1
    )
    assert len(rec2.audit_log) == 2
    assert rec2.audit_log[1]["state"] == QueryState.QUERY_PARSED.value


# ---------------------------------------------------------
# QA TEST CATEGORY 3: API Route Edge Cases & Negative Scenarios
# ---------------------------------------------------------


def test_api_get_query_not_found(client):
    """QA Check: GET /queries/{invalid_id} returns 404."""
    res = client.get("/api/v1/queries/invalid-id-xyz")
    assert res.status_code == 404
    assert "not found" in res.json()["detail"].lower()


def test_api_patch_parsed_query_wrong_state(client):
    """QA Check: PATCH parsed-query fails if state is AUTO approved instead of PENDING_QUERY_REVIEW."""
    # Create in auto mode -> state becomes QUERY_APPROVED
    res_create = client.post(
        "/api/v1/queries", json={"query": "Test query", "mode": "auto"}
    )
    query_id = res_create.json()["query_id"]

    understand_res = client.post(f"/api/v1/queries/{query_id}/understand")
    assert understand_res.status_code == 200
    version = res_create.json()["version"]

    # Try patching parsed query
    patch_payload = {
        "raw_query": "Test query",
        "task_type": "KIS",
        "retrieval_query": "Test query patched",
        "search_strategy": {
            "visual": True,
            "caption": True,
            "ocr": False,
            "asr": False,
            "object": False,
        },
    }
    res_patch = client.patch(
        f"/api/v1/queries/{query_id}/parsed-query?expected_version={version}",
        json=patch_payload,
    )
    assert res_patch.status_code == 400
    assert "PENDING_QUERY_REVIEW" in res_patch.json()["detail"]


def test_api_approve_stale_version(client):
    """QA Check: Approving with outdated version fails with ConcurrencyError (400)."""
    res_create = client.post(
        "/api/v1/queries", json={"query": "Test query", "mode": "review"}
    )
    query_id = res_create.json()["query_id"]

    understand_res = client.post(f"/api/v1/queries/{query_id}/understand")
    assert understand_res.status_code == 200

    # Send outdated version = 1 (current version after creation is 3: CREATED -> QUERY_PARSED -> PENDING_QUERY_REVIEW)
    res_appr = client.post(
        f"/api/v1/queries/{query_id}/approve-query", json={"version": 1}
    )
    assert res_appr.status_code == 400
    assert "Version mismatch" in res_appr.json()["detail"]


# ---------------------------------------------------------
# QA TEST CATEGORY 4: Query Parsing Robustness & Inputs
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_parser_input_robustness():
    """QA Check: Parser handles unicode, whitespace, and special characters."""
    service = MockQueryUnderstandingService()

    # Vietnamese with accents & emoji
    res_vi = await service.parse_query("  🔍 Người đàn ông mặc áo đỏ đang đạp xe!!!  ")
    assert res_vi.task_type == TaskType.KIS

    # Long text
    long_query = "Tìm video về " + "mèo đuổi chuột " * 20
    res_long = await service.parse_query(long_query)
    assert res_long.raw_query == long_query
