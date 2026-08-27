import httpx
import numpy as np
import pytest

from app.core.config import settings
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.visual.encoder import FakeSiglipEncoder, RemoteSiglipEncoder
from app.retrieval.visual.engine import VisualEngine
from app.retrieval.visual.qdrant_index import QdrantIndex


@pytest.mark.asyncio
async def test_fake_siglip_encoder_is_stable_normalized_and_compatible():
    encoder = FakeSiglipEncoder()

    first = await encoder.encode_text("red sports car")
    second = await encoder.encode_text("red sports car")

    assert first.shape == (settings.SIGLIP_VECTOR_SIZE,)
    assert first.dtype == np.float32
    assert np.allclose(first, second)
    assert np.isclose(np.linalg.norm(first), 1.0, atol=1e-6)


@pytest.mark.asyncio
async def test_remote_siglip_encoder_mock_transport():
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/embed/text"
        assert request.headers["authorization"] == "Bearer test_token"

        import json

        body = json.loads(request.content)
        assert body["model"] == "siglip"
        assert body["normalize"] is True
        assert body["text"] == "red sports car"

        # Return mock 1152-dim vector
        mock_vec = [0.1] * 1152
        return httpx.Response(
            200,
            json={
                "request_id": "req-123",
                "embeddings": [mock_vec],
                "count": 1,
                "dimension": 1152,
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        encoder = RemoteSiglipEncoder(
            base_url="https://mock.ai.codes",
            api_token="test_token",
            dim=1152,
            http_client=client,
        )

        vec = await encoder.encode_text("red sports car")
        assert isinstance(vec, np.ndarray)
        assert vec.shape == (1152,)
        assert vec.dtype == np.float32


@pytest.mark.asyncio
async def test_remote_siglip_encoder_dimension_mismatch():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"embeddings": [[0.1] * 512]},  # Wrong dim
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        encoder = RemoteSiglipEncoder(
            base_url="https://mock.ai.codes",
            api_token="test_token",
            dim=1152,
            http_client=client,
        )

        with pytest.raises(ValueError, match="dimension mismatch"):
            await encoder.encode_text("invalid dim test")


@pytest.mark.asyncio
async def test_qdrant_index_search_and_payload_mapping():
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/healthz"):
            return httpx.Response(200, json={"status": "ok"})
        assert request.url.path == "/collections/siglip2_vector/points/search"
        assert request.headers["api-key"] == "test_key"

        import json

        body = json.loads(request.content)
        assert body["params"] == {"hnsw_ef": settings.QDRANT_HNSW_EF}

        return httpx.Response(
            200,
            json={
                "result": {
                    "points": [
                        {
                            "id": "point-1",
                            "score": 0.95,
                            "payload": {
                                "video_id": "L01_V001",
                                "frame_id": 100,
                                "full_keyframe_id": "L01_V001_100",
                                "pts_time": 4.0,
                                "watch_url": "https://youtube.com/watch?v=abc",
                                "keyframe_index": 10,
                                "relative_keyframe_path": "L01_V001/010.jpg",
                            },
                        },
                        {
                            "id": "point-invalid",
                            "score": 0.8,
                            "payload": {"score_only": True},  # Missing video_id
                        },
                    ]
                }
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        qdrant = QdrantIndex(
            url="https://mock.qdrant.codes",
            api_key="test_key",
            collection_name="siglip2_vector",
            http_client=client,
        )

        dummy_vec = np.zeros(1152, dtype=np.float32)
        matches = await qdrant.search(dummy_vec, top_k=5)

        assert len(matches) == 1
        m = matches[0]
        assert m["video_id"] == "L01_V001"
        assert m["frame_id"] == 100
        assert m["timestamp"] == 4.0
        assert m["watch_url"] == "https://youtube.com/watch?v=abc"
        assert m["rank"] == 1
        assert m["score"] == 0.95


@pytest.mark.asyncio
async def test_visual_engine_query_priority_and_candidate_creation():
    async def siglip_handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content)
        # Should prefer visual_queries[0]
        assert body["text"] == "enhanced visual query"
        return httpx.Response(200, json={"embeddings": [[0.5] * 1152]})

    async def qdrant_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "result": {
                    "points": [
                        {
                            "id": "p1",
                            "score": 0.88,
                            "payload": {
                                "video_id": "V123",
                                "frame_id": 456,
                                "pts_time": 18.24,
                                "watch_url": "https://youtu.be/v123",
                                "keyframe_index": 5,
                            },
                        }
                    ]
                }
            },
        )

    siglip_client = httpx.AsyncClient(transport=httpx.MockTransport(siglip_handler))
    qdrant_client = httpx.AsyncClient(transport=httpx.MockTransport(qdrant_handler))

    encoder = RemoteSiglipEncoder(
        base_url="https://mock.siglip", api_token="tok", http_client=siglip_client
    )
    qdrant = QdrantIndex(
        url="https://mock.qdrant", api_key="key", http_client=qdrant_client
    )

    engine = VisualEngine(encoder=encoder, qdrant_index=qdrant)

    search_input = SearchInput(
        retrieval_query="raw text query",
        visual_queries=["enhanced visual query"],
    )

    cands = await engine.search(search_input, top_k=10)
    assert len(cands) == 1
    c = cands[0]
    assert c.video_id == "V123"
    assert c.frame_id == 456
    assert c.timestamp == 18.24
    assert c.source == SearchEngineType.VISUAL
    assert c.metadata["watch_url"] == "https://youtu.be/v123"
