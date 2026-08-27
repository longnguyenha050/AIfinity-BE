"""Unit tests for video-scoped retrieval: Qdrant/ES filter injection, cache key, serialization."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from app.core.config import settings
from app.domain.result import KISCandidate
from app.domain.video_scoped import (
    CandidateCounts,
    FusionTrace,
    RerankTrace,
    VideoRetrievalRequest,
    VideoScopedResult,
    VideoScopedTrace,
)
from app.retrieval.base import EngineTraceInfo
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.visual.qdrant_index import QdrantIndex

# ---------------------------------------------------------------------------
# Filter injection – QdrantIndex.search
# ---------------------------------------------------------------------------

class TestQdrantIndexFilter:
    """QdrantIndex.search should inject video_id filter when present."""

    async def test_no_filter_no_video_id(self):
        mock_client = AsyncMock()
        qi = QdrantIndex(url="http://mock:6333", api_key="", http_client=mock_client)
        qi._post = AsyncMock(return_value={"result": []})
        with patch.object(settings, "QDRANT_HNSW_EF", 128):
            await qi.search(np.zeros((1152,), dtype=np.float32), top_k=10, using_vector="siglip2")
        body = qi._post.call_args[0][1]
        assert "filter" not in body, "No filter should be added when video_id is None"

    async def test_filter_with_video_id(self):
        mock_client = AsyncMock()
        qi = QdrantIndex(url="http://mock:6333", api_key="", http_client=mock_client)
        qi._post = AsyncMock(return_value={"result": []})
        with patch.object(settings, "QDRANT_HNSW_EF", 128):
            await qi.search(
                np.zeros((1152,), dtype=np.float32),
                top_k=10,
                using_vector="siglip2",
                video_id="L25_V008",
            )
        body = qi._post.call_args[0][1]
        assert "filter" in body
        assert body["filter"]["must"][0]["key"] == "video_id"
        assert body["filter"]["must"][0]["match"]["value"] == "L25_V008"


# ---------------------------------------------------------------------------
# Filter injection – ElasticsearchIndex
# ---------------------------------------------------------------------------

class TestESIndexFilter:
    """ES search methods should inject term filter when video_id is given."""

    @pytest.fixture
    def es(self):
        mock_client = MagicMock()
        mock_client.search = AsyncMock(return_value={"hits": {"hits": []}})
        mock_client.msearch = AsyncMock(return_value={"responses": [{"hits": {"hits": []}}]})
        return ElasticsearchIndex(es_client=mock_client)

    async def test_search_text_no_filter(self, es):
        es._client.search = AsyncMock(return_value={"hits": {"hits": []}})
        await es.search_text("test query", ["caption.caption"], top_k=10)
        body = es._client.search.call_args[1]["body"]
        assert "bool" not in json.dumps(body), "No bool filter without video_id"

    async def test_search_text_with_video_id(self, es):
        es._client.search = AsyncMock(return_value={"hits": {"hits": []}})
        await es.search_text("test", ["caption.caption"], top_k=10, video_id="L25_V008")
        body = es._client.search.call_args[1]["body"]
        assert "term" in json.dumps(body)
        assert "L25_V008" in json.dumps(body)

    async def test_msearch_text_with_video_id(self, es):
        es._client.msearch = AsyncMock(
            return_value={"responses": [{"hits": {"hits": []}}, {"hits": {"hits": []}}]}
        )
        searches = [("q1", ["caption.caption"], 10), ("q2", ["ocr.ocr_concat"], 10)]
        await es.msearch_text(searches, video_id="L25_V008")
        traces = es._client.msearch.call_args[1]["searches"]
        body_str = json.dumps(traces)
        assert "L25_V008" in body_str, "video_id should appear in msearch requests"

    async def test_search_terms_with_video_id(self, es):
        es._client.search = AsyncMock(return_value={"hits": {"hits": []}})
        await es.search_terms(["car"], "object.objects_list", top_k=10, video_id="L25_V008")
        body = es._client.search.call_args[1]["body"]
        assert "L25_V008" in json.dumps(body)


# ---------------------------------------------------------------------------
# Cache key & config version
# ---------------------------------------------------------------------------

class TestCacheKey:
    """VideoScopedRetrievalService cache keying."""

    def test_config_version_deterministic(self):
        from app.retrieval.video_scoped import VideoScopedRetrievalService

        config = {
            "retrieval_top_k": 100,
            "fusion_top_k": 60,
            "rerank_top_k": 30,
            "rerank_mode": "text",
            "enabled_engines": {"visual": True, "caption": True, "ocr": False, "asr": False, "object": False},
        }
        v1 = VideoScopedRetrievalService._config_version(None, config)
        v2 = VideoScopedRetrievalService._config_version(None, config)
        assert v1 == v2, "Same config → same version"

    def test_config_version_changes_on_top_k(self):
        from app.retrieval.video_scoped import VideoScopedRetrievalService

        c1 = {"retrieval_top_k": 100, "fusion_top_k": 60, "rerank_top_k": 30, "rerank_mode": "text", "enabled_engines": None}
        c2 = {"retrieval_top_k": 200, "fusion_top_k": 60, "rerank_top_k": 30, "rerank_mode": "text", "enabled_engines": None}
        v1 = VideoScopedRetrievalService._config_version(None, c1)
        v2 = VideoScopedRetrievalService._config_version(None, c2)
        assert v1 != v2, "Different top_k → different version"

    def test_config_version_changes_on_settings(self):
        """Test that rerank settings (e.g., TEXT_RERANK_TOP_K) affect version."""
        from app.retrieval.video_scoped import VideoScopedRetrievalService

        config = {"retrieval_top_k": 100, "fusion_top_k": 60, "rerank_top_k": 30, "rerank_mode": "text", "enabled_engines": None}
        with patch.object(settings, "TEXT_RERANK_TOP_K", 100):
            v1 = VideoScopedRetrievalService._config_version(None, config)
        with patch.object(settings, "TEXT_RERANK_TOP_K", 50):
            v2 = VideoScopedRetrievalService._config_version(None, config)
        assert v1 != v2, "Different config settings → different version"

    def test_cache_key_format(self):
        from app.retrieval.video_scoped import VideoScopedRetrievalService

        key = VideoScopedRetrievalService._cache_key("q1", "L25_V008", "vi", "abc123")
        assert key == "q1|L25_V008|vi|abc123"


# ---------------------------------------------------------------------------
# Model serialization round-trip
# ---------------------------------------------------------------------------

class TestModelSerialization:
    """VideoScopedResult and related models serialize/deserialize cleanly."""

    def test_engine_trace_info_scope_fields(self):
        et = EngineTraceInfo(
            engine="visual",
            retrieval_mode="live",
            scope="video",
            video_id="L25_V008",
            db_filter={"video_id": "L25_V008"},
        )
        d = et.model_dump(mode="json")
        assert d["scope"] == "video"
        assert d["video_id"] == "L25_V008"
        assert d["db_filter"] == {"video_id": "L25_V008"}
        restored = EngineTraceInfo.model_validate(d)
        assert restored.scope == "video"

    def test_kis_candidate_rank_optional(self):
        cand = KISCandidate(video_id="L25_V008", frame_id=100, score=0.9)
        assert cand.rank is None, "rank should default to None"
        cand.rank = 3
        assert cand.rank == 3

    def test_video_scoped_result_round_trip(self):
        """Minimal VideoScopedResult serializes and deserializes."""
        trace = VideoScopedTrace(
            query_id="q1",
            video_id="L25_V008",
            retrieval_config={"retrieval_top_k": 100},
            cache_status="miss",
            started_at="2026-01-01T00:00:00Z",
            completed_at="2026-01-01T00:00:05Z",
            duration_ms=5000.0,
            engine_traces=[
                EngineTraceInfo(engine="visual", retrieval_mode="live", result_count=50)
            ],
            fusion=FusionTrace(rrf_k=60, input_frames=200, output_frames=50),
            rerank=RerankTrace(mode="off", latency_ms=0.0, input_frames=50, output_frames=50),
            candidate_counts=CandidateCounts(
                retrieved_by_engine={"visual": 50}, fused_unique_frames=50, reranked_frames=50
            ),
        )
        result = VideoScopedResult(
            query_id="q1",
            video_id="L25_V008",
            cache_status="miss",
            results=[
                KISCandidate(video_id="L25_V008", frame_id=100, score=0.9, rank=1),
                KISCandidate(video_id="L25_V008", frame_id=200, score=0.8, rank=2),
            ],
            trace=trace,
        )
        # Serialize
        d = result.model_dump(mode="json")
        assert d["scope"] == "video"
        assert len(d["results"]) == 2
        assert d["results"][0]["rank"] == 1
        # Deserialize
        restored = VideoScopedResult.model_validate(d)
        assert restored.query_id == "q1"
        assert restored.results[0].rank == 1
        assert restored.trace.duration_ms == 5000.0


# ---------------------------------------------------------------------------
# VideoRetrievalRequest validation
# ---------------------------------------------------------------------------

class TestVideoRetrievalRequest:
    def test_defaults(self):
        req = VideoRetrievalRequest()
        assert req.retrieval_top_k is None
        assert req.fusion_top_k is None
        assert req.rerank_top_k is None
        assert req.rerank_mode is None
        assert req.force_refresh is False

    def test_force_refresh_true(self):
        req = VideoRetrievalRequest(force_refresh=True)
        assert req.force_refresh is True

    def test_empty_body_accepted(self):
        req = VideoRetrievalRequest.model_validate({})
        assert req.retrieval_top_k is None
        assert req.force_refresh is False