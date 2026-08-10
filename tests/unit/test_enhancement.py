import pytest
from fastapi.testclient import TestClient

from app.domain.enums import QueryState, TaskType
from app.domain.query import ParsedQuery, SearchStrategy
from app.enhancement.google_images import GoogleImagesClient
from app.enhancement.oov import OOVDetector
from app.enhancement.service import EnhancementService
from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


@pytest.mark.asyncio
async def test_enhancement_service_max_3_variants():
    service = EnhancementService(client=None)
    parsed = ParsedQuery(
        raw_query="Người đàn ông đạp xe trong công viên",
        task_type=TaskType.KIS,
        retrieval_query="man riding bicycle in park",
        sub_queries=["man riding bicycle", "park"],
        entities=["man", "bicycle", "park"],
        search_strategy=SearchStrategy(),
    )
    enhanced = await service.enhance_query(parsed)

    assert len(enhanced.semantic_queries) <= 3
    assert len(enhanced.visual_queries) <= 3
    assert parsed.retrieval_query in enhanced.semantic_queries


@pytest.mark.asyncio
async def test_oov_detector_brands_landmarks():
    detector = OOVDetector()

    # Generic query - should NOT trigger OOV
    generic_parsed = ParsedQuery(
        raw_query="Người phụ nữ mặc áo đỏ đi ô tô",
        task_type=TaskType.KIS,
        retrieval_query="woman in red shirt driving car",
        entities=["woman", "car"],
        search_strategy=SearchStrategy(),
    )
    oov_generic = await detector.detect(generic_parsed)
    assert len(oov_generic) == 0

    # OOV Query - should trigger OOV for Vinamilk brand
    oov_parsed = ParsedQuery(
        raw_query="Cảnh có biển Vinamilk",
        task_type=TaskType.KIS,
        retrieval_query="signboard Vinamilk",
        entities=["signboard", "Vinamilk"],
        need_external_image=True,
        search_strategy=SearchStrategy(ocr=True),
    )
    oov_results = await detector.detect(oov_parsed)
    assert len(oov_results) >= 1
    assert any(item.name.lower() == "vinamilk" for item in oov_results)


@pytest.mark.asyncio
async def test_google_images_client_stub(monkeypatch):
    client_disabled = GoogleImagesClient()
    imgs_disabled = await client_disabled.search_images("Vinamilk")
    assert len(imgs_disabled) == 0

    # Enable in settings
    monkeypatch.setattr(
        "app.enhancement.google_images.settings.GOOGLE_IMAGE_SEARCH_ENABLED", True
    )
    client_enabled = GoogleImagesClient()
    imgs_enabled = await client_enabled.search_images("Vinamilk", top_k=3)
    assert len(imgs_enabled) == 3
    assert "https://external-search.local" in imgs_enabled[0]


def test_enhancement_review_api_workflow(client):
    # 1. Create query in review mode
    res = client.post(
        "/api/v1/queries", json={"query": "Tìm logo Samsung", "mode": "review"}
    )
    assert res.status_code == 201
    data = res.json()
    query_id = data["query_id"]
    version_1 = data["version"]

    # 2. Approve query understanding phase -> triggers enhancement -> enters PENDING_ENHANCEMENT_REVIEW
    res_appr_1 = client.post(
        f"/api/v1/queries/{query_id}/approve-query", json={"version": version_1}
    )
    assert res_appr_1.status_code == 200
    data_1 = res_appr_1.json()
    assert data_1["state"] == QueryState.PENDING_ENHANCEMENT_REVIEW.value
    version_2 = data_1["version"]

    # 3. Patch enhancement
    patch_payload = {
        "semantic_queries": ["Samsung logo", "brand Samsung"],
        "visual_queries": ["Samsung logo on building"],
        "keyword_queries": ["Samsung", "logo"],
        "ocr_keywords": ["Samsung"],
        "asr_keywords": [],
        "object_keywords": ["logo"],
        "external_images": [],
    }
    res_patch = client.patch(
        f"/api/v1/queries/{query_id}/enhancement?expected_version={version_2}",
        json=patch_payload,
    )
    assert res_patch.status_code == 200
    data_2 = res_patch.json()
    version_3 = data_2["version"]

    # 4. Approve enhancement -> transitions to SEARCHING
    res_appr_2 = client.post(
        f"/api/v1/queries/{query_id}/approve-enhancement", json={"version": version_3}
    )
    assert res_appr_2.status_code == 200
    data_3 = res_appr_2.json()
    assert data_3["state"] == QueryState.SEARCHING.value
