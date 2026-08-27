import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_workflow_router
from app.domain.enums import SearchEngineType
from app.main import app
from app.retrieval.mock.engine import MockVisualEngine
from app.retrieval.registry import ParallelRetrievalRunner
from app.workflow.router import WorkflowRouter


@pytest.fixture(autouse=True)
def mock_retrieval_runner_for_e2e(request):
    if "live_retrieval" in request.keywords:
        yield
        return

    mock_runner = ParallelRetrievalRunner(
        engines={SearchEngineType.VISUAL: MockVisualEngine()}
    )
    test_router = WorkflowRouter()
    test_router.kis_wf.runner = mock_runner
    test_router.qa_wf.runner = mock_runner
    test_router.trake_wf.runner = mock_runner
    test_router.trake_wf.trake_service.runner = mock_runner

    app.dependency_overrides[get_workflow_router] = lambda: test_router

    try:
        yield
    finally:
        app.dependency_overrides.pop(get_workflow_router, None)


@pytest.fixture
def client():
    return TestClient(app)


def test_e2e_kis_search_api(client):
    """E2E Test: KIS search returns valid KISResult."""
    payload = {
        "query": "Người đàn ông mặc áo đỏ đang đạp xe",
        "mode": "auto",
        "task_type": "KIS",
    }
    res = client.post("/api/v1/search", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["task_type"] == "KIS"
    assert "results" in data
    assert len(data["results"]) > 0
    assert "video_id" in data["results"][0]
    assert "frame_id" in data["results"][0]


def test_e2e_qa_search_api(client):
    """E2E Test: QA search returns valid QAResult with exact answer."""
    payload = {
        "query": "Biển số xe ô tô trong video là gì?",
        "mode": "auto",
        "task_type": "QA",
    }
    res = client.post("/api/v1/search", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["task_type"] == "QA"
    assert "answer" in data
    assert "video_id" in data
    assert "frame_id" in data
    assert "confidence" in data


def test_e2e_trake_search_api(client):
    """E2E Test: TRAKE search returns valid TRAKEResult with event keyframes."""
    payload = {
        "query": "Tìm chuỗi hành động: người bước vào phòng sau đó mở cửa sổ",
        "mode": "auto",
        "task_type": "TRAKE",
    }
    res = client.post("/api/v1/search", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["task_type"] == "TRAKE"
    assert "video_id" in data
    assert "frame_ids" in data
    assert len(data["frame_ids"]) > 0


def test_e2e_query_trace_api(client):
    """E2E Test: main search populates query repository and trace can be retrieved."""
    payload = {
        "query": "Một người đang câu cá bên bờ sông",
        "mode": "auto",
        "task_type": "KIS",
    }
    search_res = client.post("/api/v1/search", json=payload)
    assert search_res.status_code == 200
    query_id = search_res.json()["query_id"]
    assert query_id

    trace_res = client.get(f"/api/v1/queries/{query_id}/trace")
    assert trace_res.status_code == 200
    trace_data = trace_res.json()
    assert trace_data["query_id"] == query_id
    assert "engine_traces" in trace_data
    assert len(trace_data["engine_traces"]) > 0
    assert "audit_log" in trace_data
    assert len(trace_data["audit_log"]) > 0

    result_res = client.get(f"/api/v1/queries/{query_id}/result")
    assert result_res.status_code == 200
    assert result_res.json() == search_res.json()


def test_query_lifecycle_execute_is_idempotent_and_persists_result(client):
    created = client.post(
        "/api/v1/queries",
        json={"query": "Người đi xe đạp mặc áo đỏ", "mode": "auto", "task_type": "KIS"},
    )
    assert created.status_code == 201
    query_id = created.json()["query_id"]

    understood = client.post(f"/api/v1/queries/{query_id}/understand")
    assert understood.status_code == 200
    assert understood.json()["state"] == "SEARCHING"

    first = client.post(f"/api/v1/queries/{query_id}/execute")
    second = client.post(f"/api/v1/queries/{query_id}/execute")
    persisted = client.get(f"/api/v1/queries/{query_id}/result")

    assert first.status_code == 200
    assert second.status_code == 200
    assert persisted.status_code == 200
    assert second.json() == first.json() == persisted.json()
