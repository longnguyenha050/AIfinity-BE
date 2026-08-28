from __future__ import annotations

import io
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api.dependencies import get_image_search_service
from app.core.config import settings
from app.domain.result import KISCandidate
from app.image_search.schemas import ImageSearchResult, InputImageMetadata
from app.image_search.service import ImageSearchService
from app.main import app


def _make_test_jpeg(size=(100, 100), color=(255, 0, 0)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def mock_image_service():
    service = AsyncMock(spec=ImageSearchService)

    async def fake_search(input_image, options, query_id=None):
        return ImageSearchResult(
            query_id=query_id or "mock-query-id",
            search_type="image",
            results=[
                KISCandidate(
                    video_id="L28_V001",
                    frame_id=100,
                    score=0.95,
                    fused_score=0.95,
                    timestamp=4.0,
                    watch_url="https://youtube.com/watch?v=123",
                    keyframe_index=1,
                    image_path="L28_V001/001.webp",
                    thumbnail_url="/api/v1/keyframes/L28_V001/100/image",
                    source="visual",
                )
            ],
            engine_traces=[{"engine": "visual", "top_score": 0.95}],
            input_image=InputImageMetadata(
                sha256="fakehash",
                mime_type="image/webp",
                width=100,
                height=100,
                byte_size=500,
            ),
            duration_ms=45.2,
        )

    service.search.side_effect = fake_search
    return service


def test_post_search_image_success(mock_image_service):
    app.dependency_overrides[get_image_search_service] = lambda: mock_image_service
    client = TestClient(app)

    jpeg_bytes = _make_test_jpeg()
    response = client.post(
        "/api/v1/search/image",
        files={"image": ("query.jpg", jpeg_bytes, "image/jpeg")},
        data={"language": "vi", "visual_top_k": 50, "result_top_k": 20},
    )

    app.dependency_overrides.clear()
    assert response.status_code == 200
    data = response.json()
    assert data["search_type"] == "image"
    assert len(data["results"]) == 1
    assert data["results"][0]["video_id"] == "L28_V001"
    assert data["input_image"]["width"] == 100

    # Query state persistence
    query_id = data["query_id"]
    query_resp = client.get(f"/api/v1/queries/{query_id}")
    assert query_resp.status_code == 200
    query_state = query_resp.json()
    assert query_state["input_type"] == "image"
    assert query_state["state"] == "COMPLETED"
    assert query_state["has_workflow_result"] is True

    # Audit log details verification
    assert len(query_state["audit_log"]) >= 2
    completed_audit = next(
        (a for a in query_state["audit_log"] if a["state"] == "COMPLETED"), None
    )
    assert completed_audit is not None
    assert completed_audit["action"] == "image_search_completed"
    assert completed_audit["details"]["results_count"] == 1


def test_post_search_image_empty_file():
    client = TestClient(app)
    response = client.post(
        "/api/v1/search/image",
        files={"image": ("empty.jpg", b"", "image/jpeg")},
    )
    assert response.status_code == 422
    assert "empty" in response.json()["detail"].lower()


def test_post_search_image_corrupted_file():
    client = TestClient(app)
    response = client.post(
        "/api/v1/search/image",
        files={"image": ("broken.jpg", b"not-a-real-image-header", "image/jpeg")},
    )
    assert response.status_code in (400, 422)


def test_post_search_image_too_large(monkeypatch):
    monkeypatch.setattr(settings, "IMAGE_SEARCH_MAX_UPLOAD_BYTES", 50)
    client = TestClient(app)
    jpeg_bytes = _make_test_jpeg(size=(100, 100))
    assert len(jpeg_bytes) > 50

    response = client.post(
        "/api/v1/search/image",
        files={"image": ("large.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert response.status_code == 413


def test_post_search_image_unsupported_format():
    client = TestClient(app)
    # GIF format
    img = Image.new("P", (50, 50))
    buf = io.BytesIO()
    img.save(buf, format="GIF")

    response = client.post(
        "/api/v1/search/image",
        files={"image": ("test.gif", buf.getvalue(), "image/gif")},
    )
    assert response.status_code == 422
    assert "not supported" in response.json()["detail"].lower()


def test_post_search_image_service_failure(mock_image_service):
    mock_image_service.search.side_effect = RuntimeError("Qdrant cluster failure")
    app.dependency_overrides[get_image_search_service] = lambda: mock_image_service
    client = TestClient(app)

    jpeg_bytes = _make_test_jpeg()
    response = client.post(
        "/api/v1/search/image",
        files={"image": ("query.jpg", jpeg_bytes, "image/jpeg")},
    )

    app.dependency_overrides.clear()
    assert response.status_code == 502
