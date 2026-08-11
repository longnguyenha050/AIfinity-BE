
import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_enhancement_service
from app.core.config import settings
from app.domain.enums import SearchEngineType
from app.enhancement.mock import MockEnhancementService
from app.main import app
from app.retrieval.mock.engine import MockVisualEngine
from app.retrieval.registry import ParallelRetrievalRunner


@pytest.fixture(autouse=True)
def mock_retrieval_runner_for_e2e(request):
    if "live_retrieval" in request.keywords:
        app.dependency_overrides[get_enhancement_service] = MockEnhancementService
        try:
            yield
        finally:
            app.dependency_overrides.pop(get_enhancement_service, None)
        return

    from app.api.routes.search import workflow_router

    mock_runner = ParallelRetrievalRunner(
        engines={SearchEngineType.VISUAL: MockVisualEngine()}
    )

    workflows = [
        workflow_router.kis_wf,
        workflow_router.qa_wf,
        workflow_router.trake_wf,
    ]
    original_runners = [wf.runner for wf in workflows]

    for wf in workflows:
        wf.runner = mock_runner
        if hasattr(wf, "trake_service"):
            wf.trake_service.runner = mock_runner

    app.dependency_overrides[get_enhancement_service] = lambda: MockEnhancementService()

    try:
        yield
    finally:
        app.dependency_overrides.pop(get_enhancement_service, None)
        for wf, orig in zip(workflows, original_runners):
            wf.runner = orig
            if hasattr(wf, "trake_service"):
                wf.trake_service.runner = orig
@pytest.fixture
def client():
    return TestClient(app)
def test_e2e_kis_search_api(client):
    """E2E Test: KIS search returns valid KISResult."""
    payload = {"query": "Người đàn ông mặc áo đỏ đang đạp xe", "mode": "auto"}
    res = client.post("/api/v1/search", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["task_type"] == "KIS"
    assert "results" in data
    assert len(data["results"]) > 0
    assert "video_id" in data["results"][0]
    assert "frame_id" in data["results"][0]


def test_e2e_qa_search_api(client):
    """E2E Test: QA search returns valid QAResult with answer and confidence."""
    payload = {
        "query": "Trong cảnh người phụ nữ cầm ô đỏ, cô ấy đang đứng cạnh phương tiện gì?",
        "mode": "auto",
    }
    res = client.post("/api/v1/search", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["task_type"] == "QA"
    assert "video_id" in data
    assert "frame_id" in data
    assert "answer" in data
    assert "confidence" in data


def test_e2e_trake_search_api(client):
    """E2E Test: TRAKE search returns valid TRAKEResult with sequential frame_ids."""
    payload = {
        "query": "Vận động viên chạy đà, giậm nhảy, bay qua xà rồi tiếp đất",
        "mode": "auto",
    }
    res = client.post("/api/v1/search", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["task_type"] == "TRAKE"
    assert "video_id" in data
    assert "frame_ids" in data
    assert len(data["frame_ids"]) > 0


def test_e2e_query_trace_api(client):
    """E2E Test: Trace endpoint GET /queries/{id}/trace returns audit trace."""
    # First create a query
    res_create = client.post(
        "/api/v1/queries", json={"query": "Test trace query", "mode": "auto"}
    )
    query_id = res_create.json()["query_id"]

    # Fetch trace
    res_trace = client.get(f"/api/v1/queries/{query_id}/trace")
    assert res_trace.status_code == 200
    data = res_trace.json()
    assert data["query_id"] == query_id
    assert "parsed_query" in data
    assert "enhanced_query" in data
    assert "audit_log" in data


@pytest.mark.live_retrieval
def test_live_kis_search_api_with_real_retrieval(client):
    """Live E2E Test: KIS search using real SigLIP and Qdrant endpoints if configured."""
    if not settings.is_visual_retrieval_configured:
        pytest.skip("Real SigLIP/Qdrant services not configured in settings")

    payload = {"query": "Người đàn ông mặc áo đỏ đang đạp xe", "mode": "auto"}
    res = client.post("/api/v1/search", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["task_type"] == "KIS"
    assert "results" in data
    assert len(data["results"]) > 0
    assert "video_id" in data["results"][0]
    assert "watch_url" in data["results"][0]
