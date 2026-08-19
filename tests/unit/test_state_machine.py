import pytest
from fastapi.testclient import TestClient

from app.domain.enums import QueryState
from app.main import app
from app.state.machine import InvalidStateTransitionError, QueryStateMachine
from app.state.repository import ConcurrencyError, QueryStateRepository


@pytest.fixture
def client():
    return TestClient(app)


def test_valid_state_transitions():
    # CREATED -> QUERY_PARSED -> PENDING_QUERY_REVIEW -> QUERY_APPROVED -> ENHANCED -> SEARCHING -> FUSING -> RERANKING -> ANSWERING -> COMPLETED
    QueryStateMachine.validate_transition(QueryState.CREATED, QueryState.QUERY_PARSED)
    QueryStateMachine.validate_transition(
        QueryState.QUERY_PARSED, QueryState.PENDING_QUERY_REVIEW
    )
    QueryStateMachine.validate_transition(
        QueryState.PENDING_QUERY_REVIEW, QueryState.QUERY_APPROVED
    )


def test_invalid_state_transition():
    with pytest.raises(InvalidStateTransitionError):
        QueryStateMachine.validate_transition(QueryState.CREATED, QueryState.COMPLETED)


@pytest.mark.asyncio
async def test_repository_concurrency_control():
    repo = QueryStateRepository()
    record = await repo.create_query("Test query", mode="review")

    # Update successfully
    rec2 = await repo.update_state(
        query_id=record.query_id,
        target_state=QueryState.QUERY_PARSED,
        expected_version=1,
    )
    assert rec2.version == 2
    assert rec2.state == QueryState.QUERY_PARSED

    # Stale version update fails
    with pytest.raises(ConcurrencyError):
        await repo.update_state(
            query_id=record.query_id,
            target_state=QueryState.PENDING_QUERY_REVIEW,
            expected_version=1,  # Version is now 2
        )


def test_api_review_workflow(client):
    # 1. Create query in review mode
    res = client.post(
        "/api/v1/queries", json={"query": "Tìm người mặc áo đỏ", "mode": "review"}
    )
    assert res.status_code == 201
    data = res.json()
    query_id = data["query_id"]
    assert data["state"] == QueryState.CREATED.value

    res_understand = client.post(f"/api/v1/queries/{query_id}/understand")
    assert res_understand.status_code == 200
    version = res_understand.json()["version"]
    assert res_understand.json()["state"] == QueryState.PENDING_QUERY_REVIEW.value

    # 2. Get query details
    res_get = client.get(f"/api/v1/queries/{query_id}")
    assert res_get.status_code == 200
    assert res_get.json()["query_id"] == query_id

    # 3. Approve query -> directly enters retrieval-ready state.
    res_appr = client.post(
        f"/api/v1/queries/{query_id}/approve-query", json={"version": version}
    )
    assert res_appr.status_code == 200
    assert res_appr.json()["state"] == QueryState.SEARCHING.value
