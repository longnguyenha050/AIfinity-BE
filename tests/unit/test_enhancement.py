import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_enhancement_service
from app.domain.enums import QueryState, TaskType
from app.domain.query import ParsedQuery, SearchStrategy
from app.enhancement.google_images import GoogleImagesClient
from app.enhancement.mock import MockEnhancementService
from app.enhancement.oov import OOVDetector
from app.enhancement.service import EnhancementService
from app.main import app


@pytest.fixture
def client():
    app.dependency_overrides[get_enhancement_service] = MockEnhancementService
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_enhancement_service, None)


def test_azure_query_enhancement_can_be_disabled(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "AZURE_QUERY_ENHANCEMENT_ENABLED", False)
    monkeypatch.setattr(settings, "AZURE_FOUNDRY_ENDPOINT", "https://mock")
    monkeypatch.setattr(settings, "AZURE_FOUNDRY_API_KEY", "mock")

    assert EnhancementService().client is None


@pytest.mark.asyncio
async def test_enhancement_service_max_3_variants():
    from unittest.mock import AsyncMock, MagicMock

    from app.domain.query import EnhancedQuery

    mock_parsed_enhanced = EnhancedQuery(
        raw_query="man riding bicycle in park",
        semantic_queries=["man riding bicycle in park", "man biking in park", "cyclist in park"],
        visual_queries=["a man riding a bicycle in a park", "biker in green park"],
        keyword_queries=["man", "bicycle", "park"],
    )
    mock_message = MagicMock()
    mock_message.parsed = mock_parsed_enhanced
    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_client = AsyncMock()
    mock_client.beta.chat.completions.parse = AsyncMock(return_value=mock_response)

    service = EnhancementService(client=mock_client)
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
async def test_azure_foundry_enhancement_service_structured_output():
    from unittest.mock import AsyncMock, MagicMock

    from app.domain.query import EnhancedQuery

    mock_parsed_enhanced = EnhancedQuery(
        raw_query="người phụ nữ mặc áo xanh",
        semantic_queries=["người phụ nữ mặc áo xanh", "phụ nữ mặc áo xanh dương", "người nữ áo xanh", "dupe extra"],
        visual_queries=["a woman in blue shirt", "woman wearing blue top", "female in cyan shirt", "dupe extra 2"],
        keyword_queries=["phụ nữ", "áo xanh"],
    )

    mock_message = MagicMock()
    mock_message.parsed = mock_parsed_enhanced
    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_client = AsyncMock()
    mock_client.beta.chat.completions.parse = AsyncMock(return_value=mock_response)

    service = EnhancementService(client=mock_client)
    parsed = ParsedQuery(
        raw_query="người phụ nữ mặc áo xanh",
        retrieval_query="người phụ nữ mặc áo xanh",
        task_type=TaskType.KIS,
        search_strategy=SearchStrategy(visual=True),
    )

    enhanced = await service.enhance_query(parsed)
    assert len(enhanced.semantic_queries) == 3
    assert len(enhanced.visual_queries) == 3
    assert enhanced.visual_queries[0] == "a woman in blue shirt"
    kwargs = mock_client.beta.chat.completions.parse.await_args.kwargs
    assert kwargs["reasoning_effort"] == "minimal"
    assert kwargs["timeout"] == 30.0


@pytest.mark.asyncio
async def test_azure_foundry_enhancement_service_fallback_on_error():
    from unittest.mock import AsyncMock

    mock_client = AsyncMock()
    mock_client.beta.chat.completions.parse.side_effect = RuntimeError("Azure Endpoint Timeout")

    service = EnhancementService(client=mock_client)
    parsed = ParsedQuery(
        raw_query="cột cờ Thủ Ngữ",
        retrieval_query="cột cờ Thủ Ngữ",
        task_type=TaskType.KIS,
        search_strategy=SearchStrategy(visual=True),
    )

    enhanced = await service.enhance_query(parsed)
    assert len(enhanced.semantic_queries) > 0
    assert len(enhanced.visual_queries) > 0
    assert mock_client.beta.chat.completions.parse.await_count == 2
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


@pytest.mark.live_enhancement
@pytest.mark.asyncio
async def test_live_azure_foundry_enhancement_endpoint():
    """Live test calling real Azure AI Foundry endpoint if credentials are set."""
    from app.core.config import settings

    if not settings.AZURE_FOUNDRY_ENDPOINT or not settings.AZURE_FOUNDRY_API_KEY:
        pytest.skip("Azure AI Foundry credentials not set")

    from unittest.mock import AsyncMock

    service = EnhancementService()
    service.mock_service.enhance_query = AsyncMock(
        side_effect=AssertionError("Live Azure enhancement fell back to mock")
    )
    parsed = ParsedQuery(
        raw_query="Người đàn ông mặc áo đỏ đang đạp xe",
        task_type=TaskType.KIS,
        retrieval_query="man in red shirt riding bicycle",
        entities=["man", "red shirt", "bicycle"],
        search_strategy=SearchStrategy(visual=True),
    )
    enhanced = await service.enhance_query(parsed)
    assert len(enhanced.semantic_queries) > 0
    assert len(enhanced.visual_queries) > 0
