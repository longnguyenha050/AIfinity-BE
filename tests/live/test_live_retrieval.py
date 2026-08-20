import pytest

from app.core.config import settings
from app.core.logging import logger
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.caption.encoder import FakeCaptionEncoder, RemoteCaptionEncoder
from app.retrieval.caption.engine import CaptionEngine
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.object.engine import ObjectEngine
from app.retrieval.ocr.engine import OCREngine
from app.retrieval.visual.encoder import FakeSiglipEncoder, RemoteSiglipEncoder
from app.retrieval.visual.engine import VisualEngine
from app.retrieval.visual.qdrant_index import QdrantIndex

pytestmark = pytest.mark.live_retrieval


@pytest.fixture
async def live_qdrant_index():
    if not settings.QDRANT_URL:
        pytest.skip("QDRANT_URL is not configured for live tests")
    return QdrantIndex()


@pytest.fixture
async def live_es_index():
    if not settings.ELASTICSEARCH_URL:
        pytest.skip("ELASTICSEARCH_URL is not configured for live tests")
    es = ElasticsearchIndex()
    try:
        yield es
    finally:
        await es.close()


@pytest.mark.asyncio
async def test_qdrant_vector_endpoint_structural(live_qdrant_index):
    """Structural Test: Verifies Qdrant 'embeddings' collection accepts 1152d siglip2 vector queries."""
    encoder = FakeSiglipEncoder()
    engine = VisualEngine(encoder=encoder, qdrant_index=live_qdrant_index)

    query = SearchInput(
        retrieval_query="xe hơi",
        visual_queries=["xe hơi"],
    )

    candidates = await engine.search(query, top_k=10)

    assert len(candidates) > 0, "Live Qdrant vector query returned 0 candidates"
    assert engine._last_trace is not None
    assert engine._last_trace.retrieval_mode == "live"
    assert (
        engine._last_trace.database
        == f"qdrant:{live_qdrant_index.collection_name}[siglip2]"
    )

    for c in candidates:
        assert c.source == SearchEngineType.VISUAL
        assert c.video_id, "Candidate missing video_id"
        assert c.frame_id is not None, "Candidate missing frame_id"
        assert c.metadata.get("is_fallback") is False
        assert "point_id" in c.metadata or "_id" in c.metadata


@pytest.mark.asyncio
async def test_qdrant_visual_semantic_search_live(live_qdrant_index):
    """Semantic Test: Verifies semantic quality of visual search using real RemoteSiglipEncoder."""
    if not settings.EMBED_BASE_URL:
        pytest.skip(
            "EMBED_BASE_URL is not configured; skipping semantic visual quality test"
        )

    encoder = RemoteSiglipEncoder()
    engine = VisualEngine(encoder=encoder, qdrant_index=live_qdrant_index)

    query = SearchInput(
        retrieval_query="xe hơi màu đỏ trên đường phố",
        visual_queries=["xe hơi màu đỏ trên đường phố"],
    )

    try:
        candidates = await engine.search(query, top_k=10)
    except Exception as e:  # noqa: BLE001 - optional live dependency
        pytest.skip(f"Remote embedding service unreachable: {e}")

    if (
        not candidates
        and engine._last_trace
        and engine._last_trace.retrieval_mode == "error"
    ):
        pytest.skip(
            f"Remote embedding server returned error: {engine._last_trace.fallback_reason}"
        )

    assert len(candidates) > 0, "Semantic live visual search returned 0 candidates"
    assert engine._last_trace is not None
    assert engine._last_trace.retrieval_mode == "live"
    assert (
        engine._last_trace.database
        == f"qdrant:{live_qdrant_index.collection_name}[siglip2]"
    )

    for c in candidates:
        assert c.source == SearchEngineType.VISUAL
        assert c.metadata.get("is_fallback") is False


@pytest.mark.asyncio
async def test_qdrant_caption_vector_structural(live_qdrant_index):
    """Structural Test: Verifies Qdrant 'embeddings' collection accepts 1024d caption vector queries."""
    encoder = FakeCaptionEncoder(dim=1024)
    engine = CaptionEngine(qdrant_index=live_qdrant_index, encoder=encoder)

    query = SearchInput(
        retrieval_query="thành phố ven sông",
        semantic_queries=["thành phố ven sông"],
    )
    # Force dense vector retrieval path
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings, "CAPTION_VECTOR_RETRIEVAL_ENABLED", True)
        mp.setattr(settings, "CAPTION_FAKE_ENABLED", True)
        mp.setattr(settings, "ES_RETRIEVAL_ENABLED", False)
        candidates = await engine.search(query, top_k=10)

    assert len(candidates) > 0, "Live Qdrant caption vector query returned 0 candidates"
    assert engine._last_trace is not None
    assert engine._last_trace.retrieval_mode == "live"

    for c in candidates:
        assert c.source == SearchEngineType.CAPTION
        assert c.metadata.get("is_fallback") is False
        assert c.metadata.get("retrieval_backend") == "qdrant_caption"


@pytest.mark.asyncio
async def test_qdrant_caption_semantic_search_live(live_qdrant_index):
    """Semantic Test: Verifies semantic quality of dense caption search using real RemoteCaptionEncoder."""
    if not settings.EMBED_BASE_URL:
        pytest.skip(
            "EMBED_BASE_URL is not configured; skipping dense caption semantic test"
        )

    encoder = RemoteCaptionEncoder(model="qwen", dim=1024)
    engine = CaptionEngine(qdrant_index=live_qdrant_index, encoder=encoder)

    query = SearchInput(
        retrieval_query="người đi xe máy",
        semantic_queries=["người điều khiển xe máy trên đường"],
    )

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings, "CAPTION_VECTOR_RETRIEVAL_ENABLED", True)
        candidates = await engine.search(query, top_k=10)

    assert len(candidates) > 0, "Semantic live caption search returned 0 candidates"
    assert engine._last_trace.retrieval_mode == "live"


@pytest.mark.asyncio
async def test_caption_search_live(live_es_index):
    """Test live Caption search using Elasticsearch on nested caption fields."""
    engine = CaptionEngine(es_index=live_es_index)

    query = SearchInput(
        retrieval_query="thành phố",
        semantic_queries=["thành phố ven sông"],
    )

    # This test isolates BM25; dense Qwen retrieval is covered separately.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings, "CAPTION_VECTOR_RETRIEVAL_ENABLED", False)
        candidates = await engine.search(query, top_k=10)

    assert len(candidates) > 0, "Live ES Caption search returned 0 candidates"
    assert engine._last_trace is not None
    assert engine._last_trace.retrieval_mode == "live"
    assert engine._last_trace.database == f"es:{live_es_index.index_name}"

    for c in candidates:
        assert c.source == SearchEngineType.CAPTION
        assert c.metadata.get("is_fallback") is False
        caption_meta = c.metadata.get("caption")
        assert caption_meta is not None
        if isinstance(caption_meta, dict):
            assert "caption" in caption_meta or "scene" in caption_meta


@pytest.mark.asyncio
async def test_ocr_search_live(live_es_index):
    """Test live OCR search using Elasticsearch on nested ocr.ocr_concat field."""
    engine = OCREngine(es_index=live_es_index)

    query = SearchInput(
        retrieval_query="06:30",
        ocr_keywords=["06:30"],
    )

    candidates = await engine.search(query, top_k=10)

    assert len(candidates) > 0, "Live ES OCR search returned 0 candidates"
    assert engine._last_trace is not None
    assert engine._last_trace.retrieval_mode == "live"

    for c in candidates:
        assert c.source == SearchEngineType.OCR
        assert c.metadata.get("is_fallback") is False
        ocr_meta = c.metadata.get("ocr")
        assert ocr_meta is not None
        if isinstance(ocr_meta, dict):
            assert "ocr_concat" in ocr_meta


@pytest.mark.asyncio
async def test_object_terms_search_live(live_es_index):
    """Test live Object detection label search using Elasticsearch terms query."""
    engine = ObjectEngine(es_index=live_es_index)

    query = SearchInput(
        retrieval_query="car",
        object_queries=["car"],
    )

    candidates = await engine.search(query, top_k=10)

    assert len(candidates) > 0, "Live ES Object search returned 0 candidates"
    assert engine._last_trace is not None
    assert engine._last_trace.retrieval_mode == "live"

    for c in candidates:
        assert c.source == SearchEngineType.OBJECT
        assert c.metadata.get("is_fallback") is False
        obj_meta = c.metadata.get("object")
        assert obj_meta is not None
        if isinstance(obj_meta, dict):
            assert "objects_list" in obj_meta


@pytest.mark.asyncio
async def test_cross_db_mget_live(live_qdrant_index, live_es_index):
    """Test live cross-DB enrichment: Qdrant visual candidate point IDs mapped via ES _mget."""
    encoder = RemoteSiglipEncoder() if settings.EMBED_BASE_URL else FakeSiglipEncoder()

    engine = VisualEngine(
        encoder=encoder,
        qdrant_index=live_qdrant_index,
        es_index=live_es_index,
    )

    query = SearchInput(
        retrieval_query="người đi bộ",
        visual_queries=["người đi bộ"],
    )

    try:
        candidates = await engine.search(query, top_k=5)
    except Exception as e:  # noqa: BLE001 - optional live dependency
        pytest.skip(f"Remote embedding service unreachable: {e}")

    if (
        not candidates
        and engine._last_trace
        and engine._last_trace.retrieval_mode == "error"
    ):
        # Fallback to FakeSiglipEncoder to still test the cross-DB _mget integration functionality
        engine.encoder = FakeSiglipEncoder()
        candidates = await engine.search(query, top_k=5)

    assert len(candidates) > 0, "VisualEngine returned 0 candidates"
    assert engine._last_trace.retrieval_mode == "live"

    # Strictly assert that cross-DB _mget enriched at least 1 candidate with text extracts
    enriched_count = sum(
        1
        for c in candidates
        if c.metadata.get("caption")
        or c.metadata.get("object")
        or c.metadata.get("ocr")
    )
    logger.info(
        f"Cross-DB enrichment: {enriched_count}/{len(candidates)} candidates enriched via _mget"
    )
    assert enriched_count > 0, (
        f"Expected cross-DB _mget to enrich at least 1 candidate with text extracts, got {enriched_count}/{len(candidates)}"
    )
