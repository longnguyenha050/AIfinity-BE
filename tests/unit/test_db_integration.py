from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from httpx import AsyncClient, Response

from app.core.config import settings
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.asr.engine import ASREngine
from app.retrieval.caption.engine import CaptionEngine
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.object.engine import ObjectEngine
from app.retrieval.ocr.engine import OCREngine
from app.retrieval.visual.qdrant_index import QdrantIndex

# ---------------------------------------------------------------------------
# Live-schema nested objects matching extract-data-schema.md
# ---------------------------------------------------------------------------
LIVE_CAPTION_OBJ = {
    "scene": ["thành phố ven sông"],
    "actions": [],
    "relations": [],
    "unique_clues": ["logo HTV9"],
    "objects_list": ["thành phố", "sông"],
    "caption": "Cảnh thành phố ven sông với logo HTV9",
}

LIVE_OBJECT_OBJ = {
    "objects_list": ["car", "people"],
    "detections": [
        {
            "label": "car",
            "score": 0.473566,
            "bbox_xyxy": [587.89, 304.64, 733.55, 441.97],
        }
    ],
}

LIVE_OCR_OBJ = {
    "ocr": [
        {
            "text": "06:30:11",
            "confidence": 0.9583,
            "bbox": [1047, 93, 1132, 112],
            "text_id": 1,
        }
    ],
    "ocr_concat": "06:30:11",
    "num_texts": 1,
    "processing_time_sec": 1.277,
}


# ---------------------------------------------------------------------------
# Qdrant tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_qdrant_headers_cloudflare_access():
    """Test Cloudflare Access headers are added to Qdrant requests when configured."""
    with (
        patch.object(settings, "CF_ACCESS_CLIENT_ID", "test_id"),
        patch.object(settings, "CF_ACCESS_CLIENT_SECRET", "test_secret"),
        patch.object(settings, "QDRANT_API_KEY", "test_api_key"),
    ):
        qdrant = QdrantIndex(url="http://localhost:6333")
        headers = qdrant._get_headers()
        assert headers["Content-Type"] == "application/json"
        assert headers["api-key"] == "test_api_key"
        assert headers["CF-Access-Client-Id"] == "test_id"
        assert headers["CF-Access-Client-Secret"] == "test_secret"


@pytest.mark.asyncio
async def test_qdrant_dimension_validation():
    """Test dimension validation for siglip2 (1152) and caption (1024) named vectors."""
    qdrant = QdrantIndex(url="http://localhost:6333")

    # Invalid SigLIP dimension
    invalid_siglip_vec = np.zeros((1000,), dtype=np.float32)
    with pytest.raises(ValueError, match="SigLIP vector dimension mismatch"):
        await qdrant.search(invalid_siglip_vec, top_k=10, using_vector="siglip2")

    # Invalid Caption dimension
    invalid_caption_vec = np.zeros((1152,), dtype=np.float32)
    with pytest.raises(ValueError, match="Caption vector dimension mismatch"):
        await qdrant.search(invalid_caption_vec, top_k=10, using_vector="caption")


@pytest.mark.asyncio
async def test_qdrant_named_vector_request_payload():
    """Test Qdrant query request body contains specified named vector and limit."""
    mock_http_client = AsyncMock(spec=AsyncClient)
    mock_resp = MagicMock(spec=Response)
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "result": {
            "points": [
                {
                    "id": "550e8400-e29b-41d4-a716-446655440000",
                    "score": 0.95,
                    "payload": {
                        "video_id": "L01_V001",
                        "frame_id": 150,
                        "full_keyframe_id": "L01_V001_150",
                        "pts_time": 6.0,
                        "watch_url": "http://example.com/watch",
                    },
                }
            ]
        }
    }
    mock_http_client.post.return_value = mock_resp

    qdrant = QdrantIndex(
        url="http://localhost:6333",
        collection_name="embeddings",
        http_client=mock_http_client,
    )
    siglip_vec = np.zeros((1152,), dtype=np.float32)

    matches = await qdrant.search(siglip_vec, top_k=5, using_vector="siglip2")

    assert len(matches) == 1
    assert matches[0]["video_id"] == "L01_V001"
    assert matches[0]["frame_id"] == 150
    assert matches[0]["keyframe_id"] == "L01_V001_150"
    assert matches[0]["point_id"] == "550e8400-e29b-41d4-a716-446655440000"

    # Verify posted payload
    posted_json = mock_http_client.post.call_args.kwargs["json"]
    assert posted_json["vector"]["name"] == "siglip2"
    assert posted_json["limit"] == 5
    assert isinstance(posted_json["with_payload"], list)


# ---------------------------------------------------------------------------
# Elasticsearch tests with live-schema nested objects
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_elasticsearch_text_search_with_nested_schema():
    """Test Elasticsearch text search correctly parses hits containing nested caption/object/ocr objects."""
    mock_es_client = AsyncMock()
    mock_es_client.search.return_value = {
        "hits": {
            "hits": [
                {
                    "_id": "doc_uuid_123",
                    "_score": 4.5,
                    "_source": {
                        "video_id": "L02_V005",
                        "frame_id": "200",
                        "full_keyframe_id": "L02_V005_200",
                        "pts_time": 8.0,
                        "caption": LIVE_CAPTION_OBJ,
                        "ocr": LIVE_OCR_OBJ,
                        "object": LIVE_OBJECT_OBJ,
                    },
                }
            ]
        }
    }

    es_index = ElasticsearchIndex(
        url="http://localhost:9200",
        index_name="extracts",
        es_client=mock_es_client,
    )

    matches = await es_index.search_text(
        query_text="thành phố ven sông",
        fields=["caption.caption^3", "caption.scene^2"],
        top_k=10,
    )

    assert len(matches) == 1
    m = matches[0]
    assert m["video_id"] == "L02_V005"
    assert m["frame_id"] == 200
    assert m["full_keyframe_id"] == "L02_V005_200"
    assert m["score"] == 4.5
    assert m["point_id"] == "doc_uuid_123"

    # Verify nested objects are preserved as-is (not flattened to strings)
    assert isinstance(m["caption"], dict)
    assert m["caption"]["caption"] == "Cảnh thành phố ven sông với logo HTV9"
    assert m["caption"]["scene"] == ["thành phố ven sông"]

    assert isinstance(m["object"], dict)
    assert m["object"]["objects_list"] == ["car", "people"]
    assert m["object"]["detections"][0]["label"] == "car"

    assert isinstance(m["ocr"], dict)
    assert m["ocr"]["ocr_concat"] == "06:30:11"
    assert m["ocr"]["ocr"][0]["text"] == "06:30:11"


@pytest.mark.asyncio
async def test_elasticsearch_terms_search_for_object_labels():
    """Test search_terms for keyword[] field object.objects_list."""
    mock_es_client = AsyncMock()
    mock_es_client.search.return_value = {
        "hits": {
            "hits": [
                {
                    "_id": "doc_uuid_obj",
                    "_score": 1.0,
                    "_source": {
                        "video_id": "L03_V010",
                        "frame_id": "500",
                        "full_keyframe_id": "L03_V010_500",
                        "pts_time": 20.0,
                        "object": LIVE_OBJECT_OBJ,
                    },
                }
            ]
        }
    }

    es_index = ElasticsearchIndex(
        url="http://localhost:9200",
        index_name="extracts",
        es_client=mock_es_client,
    )

    matches = await es_index.search_terms(
        terms=["car"],
        field="object.objects_list",
        top_k=10,
    )

    assert len(matches) == 1
    assert matches[0]["video_id"] == "L03_V010"
    assert matches[0]["object"]["objects_list"] == ["car", "people"]

    # Verify the terms query was used (not match/multi_match)
    posted_body = mock_es_client.search.call_args.kwargs["body"]
    assert "terms" in posted_body["query"]
    assert posted_body["query"]["terms"]["object.objects_list"] == ["car"]


@pytest.mark.asyncio
async def test_mget_extracts_preserves_nested_objects():
    """Test _mget returns nested caption/object/ocr objects as-is from live schema."""
    mock_es_client = AsyncMock()
    mock_es_client.mget.return_value = {
        "docs": [
            {
                "found": True,
                "_id": "uuid_enrichment",
                "_source": {
                    "full_keyframe_id": "L01_V001_100",
                    "caption": LIVE_CAPTION_OBJ,
                    "object": LIVE_OBJECT_OBJ,
                    "ocr": LIVE_OCR_OBJ,
                },
            }
        ]
    }

    es_index = ElasticsearchIndex(
        url="http://localhost:9200",
        index_name="extracts",
        es_client=mock_es_client,
    )

    result = await es_index.mget_extracts(["uuid_enrichment"])

    assert "uuid_enrichment" in result
    enriched = result["uuid_enrichment"]
    assert isinstance(enriched["caption"], dict)
    assert enriched["caption"]["caption"] == "Cảnh thành phố ven sông với logo HTV9"
    assert isinstance(enriched["object"], dict)
    assert enriched["object"]["objects_list"] == ["car", "people"]
    assert isinstance(enriched["ocr"], dict)
    assert enriched["ocr"]["ocr_concat"] == "06:30:11"
    # No 'asr' key in live schema
    assert "asr" not in enriched


@pytest.mark.asyncio
async def test_caption_engine_uses_correct_es_fields():
    """Test CaptionEngine queries the correct nested fields from live mapping."""
    mock_es_index = AsyncMock(spec=ElasticsearchIndex)
    mock_es_index.search_text.return_value = [
        {
            "video_id": "L01_V002",
            "frame_id": 300,
            "keyframe_id": "L01_V002_300",
            "score": 3.2,
            "rank": 1,
            "caption": LIVE_CAPTION_OBJ,
            "image_path": "L01_V002/300.jpg",
        }
    ]

    with (
        patch.object(settings, "ELASTICSEARCH_URL", "http://localhost:9200"),
        patch.object(settings, "ES_RETRIEVAL_ENABLED", True),
        patch.object(settings, "CAPTION_VECTOR_RETRIEVAL_ENABLED", False),
    ):
        engine = CaptionEngine(es_index=mock_es_index)
        search_input = SearchInput(retrieval_query="thành phố ven sông")
        candidates = await engine.search(search_input, top_k=5)

        assert len(candidates) == 5
        assert candidates[0].video_id == "L01_V002"
        assert candidates[0].source == SearchEngineType.CAPTION
        assert candidates[0].metadata["is_fallback"] is False

        # Verify CaptionEngine called ES with correct nested fields
        field_queries = [
            call.kwargs["fields"] for call in mock_es_index.search_text.call_args_list
        ]
        assert ["caption.caption"] in field_queries
        assert ["caption.scene"] in field_queries
        assert ["caption.actions"] in field_queries
        assert ["caption.relations"] in field_queries
        assert ["caption.unique_clues"] in field_queries


@pytest.mark.asyncio
async def test_ocr_engine_uses_correct_es_fields():
    """Test OCREngine queries the correct nested field ocr.ocr_concat."""
    mock_es_index = AsyncMock(spec=ElasticsearchIndex)
    mock_es_index.search_text.return_value = [
        {
            "video_id": "L01_V003",
            "frame_id": 400,
            "keyframe_id": "L01_V003_400",
            "score": 2.1,
            "rank": 1,
            "ocr": LIVE_OCR_OBJ,
            "image_path": "L01_V003/400.jpg",
        }
    ]

    with (
        patch.object(settings, "ELASTICSEARCH_URL", "http://localhost:9200"),
        patch.object(settings, "ES_RETRIEVAL_ENABLED", True),
    ):
        engine = OCREngine(es_index=mock_es_index)
        search_input = SearchInput(retrieval_query="06:30:11")
        candidates = await engine.search(search_input, top_k=5)

        assert len(candidates) == 1
        assert candidates[0].source == SearchEngineType.OCR

        call_args = mock_es_index.search_text.call_args
        fields_used = call_args.kwargs["fields"]
        assert fields_used == ["ocr.ocr_concat"]


@pytest.mark.asyncio
async def test_object_engine_uses_terms_query():
    """Test ObjectEngine uses search_terms (not search_text) for keyword[] field."""
    mock_es_index = AsyncMock(spec=ElasticsearchIndex)
    mock_es_index.search_terms.return_value = [
        {
            "video_id": "L01_V004",
            "frame_id": 500,
            "keyframe_id": "L01_V004_500",
            "score": 1.0,
            "rank": 1,
            "object": LIVE_OBJECT_OBJ,
            "image_path": "L01_V004/500.jpg",
        }
    ]

    with (
        patch.object(settings, "ELASTICSEARCH_URL", "http://localhost:9200"),
        patch.object(settings, "ES_RETRIEVAL_ENABLED", True),
    ):
        engine = ObjectEngine(es_index=mock_es_index)
        search_input = SearchInput(
            retrieval_query="car people", object_queries=["car", "people"]
        )
        candidates = await engine.search(search_input, top_k=5)

        assert len(candidates) == 1
        assert candidates[0].source == SearchEngineType.OBJECT

        # Verify terms query was called, not search_text
        assert mock_es_index.search_terms.call_count == 2
        assert {
            tuple(call.kwargs["terms"])
            for call in mock_es_index.search_terms.call_args_list
        } == {("car",), ("people",)}
        assert all(
            call.kwargs["field"] == "object.objects_list"
            for call in mock_es_index.search_terms.call_args_list
        )


@pytest.mark.asyncio
async def test_asr_engine_honors_mock_fallback_after_live_error():
    """ASR can fall back to mock when its live source fails."""
    engine = ASREngine()
    search_input = SearchInput(retrieval_query="hello speech")

    # 1. When fallback to mock is enabled
    with patch.object(settings, "ENGINE_FALLBACK_TO_MOCK", True):
        candidates = await engine.search(search_input, top_k=5)
        assert len(candidates) > 0
        for c in candidates:
            assert c.source == SearchEngineType.ASR
            assert c.metadata.get("is_fallback") is True
        assert engine._last_trace.retrieval_mode == "fallback"

    # 2. When fallback to mock is disabled (production)
    with patch.object(settings, "ENGINE_FALLBACK_TO_MOCK", False):
        candidates = await engine.search(search_input, top_k=5)
        assert len(candidates) == 0
        assert engine._last_trace.retrieval_mode == "error"


@pytest.mark.asyncio
async def test_asr_engine_maps_transcript_chunk_to_real_keyframe():
    mock_es_index = AsyncMock(spec=ElasticsearchIndex)
    mock_es_index.index_name = "extracts"
    mock_es_index.search_asr_chunks.return_value = [{
        "video_id": "L26e_V483",
        "text": "phở sắn",
        "start_ms": 12760,
        "end_ms": 85570,
        "chunk_index": 1,
        "asr_point_id": "asr-point",
        "asr_score": 7.5,
        "watch_url": "https://youtube.com/watch?v=GuMlqao9YRE",
    }]
    mock_es_index.resolve_asr_chunks_to_keyframes.return_value = [(
        mock_es_index.search_asr_chunks.return_value[0],
        {
            "video_id": "L26e_V483",
            "frame_id": 971,
            "pts_time": 38.84,
            "keyframe_index": "027",
            "full_keyframe_id": "L26e_V483_971",
            "relative_keyframe_path": "Keyframes_L26_e/keyframes/L26_V483/027.jpg",
        },
    )]

    with (
        patch.object(settings, "ELASTICSEARCH_URL", "https://es.example"),
        patch.object(settings, "ES_RETRIEVAL_ENABLED", True),
        patch.object(settings, "ASR_ELASTICSEARCH_INDEX", "asr-extract"),
    ):
        candidates = await ASREngine(es_index=mock_es_index).search(
            SearchInput(retrieval_query="phở sắn", asr_keywords=["phở sắn"]),
            top_k=10,
        )

    assert len(candidates) == 1
    assert candidates[0].video_id == "L26e_V483"
    assert candidates[0].frame_id == 971
    assert candidates[0].timestamp == 38.84
    assert candidates[0].metadata["asr"]["text"] == "phở sắn"
    assert candidates[0].metadata["retrieval_backend"] == "es_asr"


# ---------------------------------------------------------------------------
# Health endpoints
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_health_endpoints_db_readiness(test_client):
    """Test /health and /health/db endpoints."""
    resp = test_client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}

    resp_db = test_client.get("/health/db")
    assert resp_db.status_code == 200
    data = resp_db.json()
    assert "status" in data
    assert "databases" in data
    assert "qdrant" in data["databases"]
    assert "elasticsearch" in data["databases"]
