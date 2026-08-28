from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from httpx import AsyncClient, Response

from app.core.config import settings
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.caption.encoder import FakeCaptionEncoder, RemoteCaptionEncoder
from app.retrieval.caption.engine import CaptionEngine
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.visual.qdrant_index import QdrantIndex


@pytest.mark.asyncio
async def test_fake_caption_encoder_dimensions():
    """Test FakeCaptionEncoder generates 1024d normalized unit vectors."""
    encoder = FakeCaptionEncoder(dim=1024)
    vec = await encoder.encode_text("Một chiếc xe hơi đang chạy trên cầu")

    assert isinstance(vec, np.ndarray)
    assert vec.shape == (1024,)
    assert vec.dtype == np.float32
    norm = np.linalg.norm(vec)
    assert abs(norm - 1.0) < 1e-4
    assert np.isfinite(vec).all()


@pytest.mark.asyncio
async def test_remote_caption_encoder_request_payload():
    """Test RemoteCaptionEncoder formats payload with model='qwen' and normalize=True."""
    mock_http_client = AsyncMock(spec=AsyncClient)
    mock_resp = MagicMock(spec=Response)
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "embeddings": [list(np.ones(1024, dtype=np.float32))]
    }
    mock_http_client.post.return_value = mock_resp

    encoder = RemoteCaptionEncoder(
        base_url="https://api.embeddings.example.com",
        api_token="test_token",
        model="qwen",
        dim=1024,
        http_client=mock_http_client,
    )

    vec = await encoder.encode_text("cảnh hoàng hôn bên bờ sông")

    assert vec.shape == (1024,)
    assert mock_http_client.post.call_count == 1

    call_kwargs = mock_http_client.post.call_args.kwargs
    assert call_kwargs["json"]["model"] == "qwen"
    assert call_kwargs["json"]["normalize"] is True
    assert call_kwargs["json"]["text"] == (
        "Instruct: Given a scene description, retrieve video frames that visually match the description\n"
        "Query: cảnh hoàng hôn bên bờ sông"
    )
    assert call_kwargs["headers"]["Authorization"] == "Bearer test_token"


@pytest.mark.asyncio
async def test_remote_caption_encoder_dimension_mismatch():
    """Test RemoteCaptionEncoder rejects response with wrong vector dimensions."""
    mock_http_client = AsyncMock(spec=AsyncClient)
    mock_resp = MagicMock(spec=Response)
    mock_resp.raise_for_status.return_value = None
    # Returns 512d instead of 1024d
    mock_resp.json.return_value = {"embeddings": [list(np.ones(512, dtype=np.float32))]}
    mock_http_client.post.return_value = mock_resp

    encoder = RemoteCaptionEncoder(
        base_url="https://api.embeddings.example.com",
        dim=1024,
        http_client=mock_http_client,
    )

    with pytest.raises(ValueError, match="Caption vector dimension mismatch"):
        await encoder.encode_text("test query")


@pytest.mark.asyncio
async def test_caption_engine_dense_vector_search():
    """Test CaptionEngine queries Qdrant with using_vector='caption' when dense retrieval is enabled."""
    mock_qdrant = AsyncMock(spec=QdrantIndex)
    mock_qdrant.search.return_value = [
        {
            "_id": "uuid_cap_1",
            "point_id": "uuid_cap_1",
            "video_id": "L05_V001",
            "frame_id": 250,
            "keyframe_id": "L05_V001_250",
            "full_keyframe_id": "L05_V001_250",
            "score": 0.88,
            "rank": 1,
            "image_path": "L05_V001/250.jpg",
        }
    ]

    mock_es = AsyncMock(spec=ElasticsearchIndex)
    mock_es.search_text.return_value = []
    mock_es.mget_extracts.return_value = {}

    fake_encoder = FakeCaptionEncoder(dim=1024)

    with (
        patch.object(settings, "QDRANT_URL", "https://qdrant.example.com"),
        patch.object(settings, "EMBED_BASE_URL", "https://embed.example.com"),
        patch.object(settings, "CAPTION_VECTOR_RETRIEVAL_ENABLED", True),
        patch.object(settings, "ES_RETRIEVAL_ENABLED", True),
    ):
        engine = CaptionEngine(
            es_index=mock_es,
            qdrant_index=mock_qdrant,
            encoder=fake_encoder,
        )

        query = SearchInput(
            retrieval_query="người đi bộ qua đường",
            semantic_queries=["người đi bộ qua đường ngã tư"],
        )

        candidates = await engine.search(query, top_k=5)

        assert len(candidates) == 1
        cand = candidates[0]
        assert cand.video_id == "L05_V001"
        assert cand.frame_id == 250
        assert cand.source == SearchEngineType.CAPTION
        assert cand.metadata["retrieval_backend"] == "qdrant_caption"
        assert cand.metadata["embedding_model"] == "qwen"

        # Verify Qdrant was called with using_vector="caption"
        mock_qdrant.search.assert_called_once()
        call_kwargs = mock_qdrant.search.call_args.kwargs
        assert call_kwargs["using_vector"] == "caption"


@pytest.mark.asyncio
async def test_caption_engine_preserves_independent_evidence_pools():
    """CaptionEngine returns dense and sparse evidence separately for global RRF."""
    mock_qdrant = AsyncMock(spec=QdrantIndex)
    mock_qdrant.search.return_value = [
        {
            "point_id": "uuid_1",
            "video_id": "L01_V001",
            "frame_id": 100,
            "keyframe_id": "L01_V001_100",
            "score": 0.9,
            "rank": 1,
        }
    ]

    mock_es = AsyncMock(spec=ElasticsearchIndex)
    mock_es.search_text.return_value = [
        {
            "point_id": "uuid_1",
            "video_id": "L01_V001",
            "frame_id": 100,
            "keyframe_id": "L01_V001_100",
            "score": 5.0,
            "rank": 1,
        },
        {
            "point_id": "uuid_2",
            "video_id": "L02_V002",
            "frame_id": 200,
            "keyframe_id": "L02_V002_200",
            "score": 4.0,
            "rank": 2,
        },
    ]
    mock_es.mget_extracts.return_value = {}

    fake_encoder = FakeCaptionEncoder(dim=1024)

    with (
        patch.object(settings, "QDRANT_URL", "https://qdrant.example.com"),
        patch.object(settings, "EMBED_BASE_URL", "https://embed.example.com"),
        patch.object(settings, "CAPTION_VECTOR_RETRIEVAL_ENABLED", True),
        patch.object(settings, "ES_RETRIEVAL_ENABLED", True),
    ):
        engine = CaptionEngine(
            es_index=mock_es,
            qdrant_index=mock_qdrant,
            encoder=fake_encoder,
        )

        query = SearchInput(retrieval_query="xe cộ trên cầu")
        candidates = await engine.search(query, top_k=5)

        # Raw fallback intentionally queries all five caption fields; each
        # field remains an independent global-RRF evidence pool.
        assert len(candidates) == 11
        assert candidates[0].metadata["fusion_pool"] == "caption_qwen"
        assert candidates[0].metadata["retrieval_backend"] == "qdrant_caption"
        assert candidates[1].metadata["fusion_pool"] == "caption_caption"
        assert candidates[1].rank == 1
        assert candidates[3].metadata["fusion_pool"] == "caption_scene"


@pytest.mark.asyncio
async def test_understood_qwen_only_does_not_run_caption_es_fallback():
    mock_qdrant = AsyncMock(spec=QdrantIndex)
    mock_qdrant.search.return_value = [
        {
            "point_id": "uuid_qwen_only",
            "video_id": "L01_V001",
            "frame_id": 100,
            "keyframe_id": "L01_V001_100",
            "score": 0.9,
            "rank": 1,
        }
    ]
    mock_es = AsyncMock(spec=ElasticsearchIndex)
    mock_es.mget_extracts.return_value = {}

    with (
        patch.object(settings, "QDRANT_URL", "https://qdrant.example.com"),
        patch.object(settings, "EMBED_BASE_URL", "https://embed.example.com"),
        patch.object(settings, "CAPTION_VECTOR_RETRIEVAL_ENABLED", True),
        patch.object(settings, "ES_RETRIEVAL_ENABLED", True),
    ):
        engine = CaptionEngine(
            es_index=mock_es,
            qdrant_index=mock_qdrant,
            encoder=FakeCaptionEncoder(dim=1024),
        )
        candidates = await engine.search(
            SearchInput(
                retrieval_query="fallback query must not be used",
                query_mode="understood",
                semantic_queries=["qwen query only"],
            ),
            top_k=5,
        )

    assert len(candidates) == 1
    mock_qdrant.search.assert_awaited_once()
    mock_es.search_text.assert_not_awaited()
