from __future__ import annotations

from unittest.mock import AsyncMock

import numpy as np
import pytest

from app.core.exceptions import RetrievalError
from app.image_search.input_image import NormalizedInputImage
from app.image_search.schemas import ImageSearchOptions
from app.image_search.service import ImageSearchService


@pytest.fixture
def sample_image():
    return NormalizedInputImage(
        bytes=b"fake-image-bytes",
        mime_type="image/webp",
        width=800,
        height=600,
        sha256="abc123sha256hash",
    )


@pytest.fixture
def mock_encoder():
    encoder = AsyncMock()
    encoder.encode_image.return_value = np.ones(1152, dtype=np.float32) / np.sqrt(1152)
    encoder.embedding_mode = "remote"
    return encoder


@pytest.fixture
def mock_qdrant():
    qdrant = AsyncMock()
    qdrant.collection_name = "embeddings"
    qdrant.search.return_value = [
        {
            "point_id": "doc1",
            "video_id": "L28_V001",
            "frame_id": 150,
            "full_keyframe_id": "L28_V001_150",
            "score": 0.92,
            "pts_time": 6.0,
            "watch_url": "https://youtube.com/watch?v=123",
            "keyframe_index": 5,
            "relative_keyframe_path": "L28_V001/005.webp",
        },
        {
            "point_id": "doc2",
            "video_id": "L28_V001",
            "frame_id": 150,
            "full_keyframe_id": "L28_V001_150",  # Duplicate keyframe
            "score": 0.91,
            "pts_time": 6.0,
        },
        {
            "point_id": "doc3",
            "video_id": "L28_V002",
            "frame_id": 300,
            "full_keyframe_id": "L28_V002_300",
            "score": 0.85,
            "pts_time": 12.0,
        },
    ]
    return qdrant


@pytest.fixture
def mock_es():
    es = AsyncMock()
    es.mget_extracts.return_value = {
        "doc1": {
            "caption": {"caption": "News studio anchor"},
            "ocr": {"ocr_concat": "HTV9 18:00"},
            "object": {"objects_list": ["person", "table"]},
        }
    }
    return es


@pytest.mark.asyncio
async def test_image_search_service_success(sample_image, mock_encoder, mock_qdrant, mock_es):
    service = ImageSearchService(
        encoder=mock_encoder,
        qdrant_index=mock_qdrant,
        es_index=mock_es,
    )
    options = ImageSearchOptions(
        language="vi",
        visual_top_k=50,
        result_top_k=2,
    )

    result = await service.search(sample_image, options, query_id="test-img-query")

    assert result.query_id == "test-img-query"
    assert result.search_type == "image"
    # Deduplication removed duplicate doc2
    assert len(result.results) == 2
    assert result.results[0].video_id == "L28_V001"
    assert result.results[0].frame_id == 150
    assert result.results[0].score == 0.92

    # Input image metadata
    assert result.input_image.sha256 == "abc123sha256hash"
    assert result.input_image.width == 800
    assert result.input_image.height == 600

    # Trace info
    assert len(result.engine_traces) == 1
    assert result.engine_traces[0]["engine"] == "visual"
    assert result.engine_traces[0]["top_score"] == 0.92

    # Verify Qdrant call
    mock_qdrant.search.assert_called_once()
    _, kwargs = mock_qdrant.search.call_args
    assert kwargs["top_k"] == 50
    assert kwargs["using_vector"] == "siglip2"


@pytest.mark.asyncio
async def test_image_search_service_with_es_enrichment(sample_image, mock_encoder, mock_qdrant, mock_es, monkeypatch):
    from app.core.config import settings
    monkeypatch.setattr(settings, "IMAGE_SEARCH_ENRICH_FROM_ES", True)
    service = ImageSearchService(
        encoder=mock_encoder,
        qdrant_index=mock_qdrant,
        es_index=mock_es,
    )
    options = ImageSearchOptions(result_top_k=2)

    result = await service.search(sample_image, options)
    assert result.results[0].metadata["caption"]["caption"] == "News studio anchor"
    mock_es.mget_extracts.assert_called_once()

@pytest.mark.asyncio
async def test_image_search_service_es_fallback(sample_image, mock_encoder, mock_qdrant, mock_es, monkeypatch):
    from app.core.config import settings
    monkeypatch.setattr(settings, "IMAGE_SEARCH_ENRICH_FROM_ES", True)
    mock_es.mget_extracts.side_effect = RuntimeError("ES connection error")
    service = ImageSearchService(
        encoder=mock_encoder,
        qdrant_index=mock_qdrant,
        es_index=mock_es,
    )
    options = ImageSearchOptions(result_top_k=10)

    # Search should still succeed despite ES failure
    result = await service.search(sample_image, options)
    assert result.results[0].video_id == "L28_V001"


@pytest.mark.asyncio
async def test_image_search_service_encoder_error(sample_image, mock_encoder, mock_qdrant, mock_es):
    mock_encoder.encode_image.side_effect = RuntimeError("Model timeout")
    service = ImageSearchService(
        encoder=mock_encoder,
        qdrant_index=mock_qdrant,
        es_index=mock_es,
    )
    options = ImageSearchOptions()

    with pytest.raises(RetrievalError, match="Failed to compute image embedding"):
        await service.search(sample_image, options)


@pytest.mark.asyncio
async def test_image_search_service_qdrant_error(sample_image, mock_encoder, mock_qdrant, mock_es):
    mock_qdrant.search.side_effect = RuntimeError("Qdrant unreachable")
    service = ImageSearchService(
        encoder=mock_encoder,
        qdrant_index=mock_qdrant,
        es_index=mock_es,
    )
    options = ImageSearchOptions()

    with pytest.raises(RetrievalError, match="Qdrant visual search failed"):
        await service.search(sample_image, options)
