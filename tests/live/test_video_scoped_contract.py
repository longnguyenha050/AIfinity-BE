"""Contract test: video-scoped retrieval never leaks results from other videos.

Requires live Qdrant/Elasticsearch/embedding endpoints. Excluded from the
default suite via the ``live_retrieval`` marker.
"""


import numpy as np
import pytest

from app.core.config import settings
from app.domain.video_scoped import VideoRetrievalRequest
from app.reranking.orchestrator import RerankOrchestrator
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.video_scoped import VideoScopedRetrievalService
from app.retrieval.visual.qdrant_index import QdrantIndex
from app.state.repository import QueryStateRepository
from app.workflow.router import WorkflowRouter

pytestmark = pytest.mark.live_retrieval


async def _any_video_id(qdrant: QdrantIndex) -> str:
    scroll = await qdrant._post(
        f"/collections/{qdrant.collection_name}/points/scroll",
        {"limit": 1, "with_payload": ["video_id"], "with_vector": False},
    )
    return scroll["result"]["points"][0]["payload"]["video_id"]


async def _different_video_id(qdrant: QdrantIndex, exclude: str) -> str:
    scroll = await qdrant._post(
        f"/collections/{qdrant.collection_name}/points/scroll",
        {"limit": 100, "with_payload": ["video_id"], "with_vector": False},
    )
    seen: set[str] = set()
    for p in scroll["result"]["points"]:
        vid = p["payload"].get("video_id")
        if vid:
            seen.add(vid)
    candidates = seen - {exclude}
    if not candidates:
        pytest.skip("Cannot find a second video_id to test leakage")
    return min(candidates)


@pytest.mark.asyncio
async def test_qdrant_filter_never_leaks():
    """Qdrant /points/search with video_id filter returns only that video."""
    if not settings.QDRANT_URL:
        pytest.skip("QDRANT_URL is not configured")
    qdrant = QdrantIndex()
    video_id = await _any_video_id(qdrant)
    vec = np.random.randn(1152).astype(np.float32) / 32.0
    matches = await qdrant.search(vec, top_k=100, using_vector="siglip2", video_id=video_id)
    assert matches, "Expected at least one result for the chosen video"
    foreign = [m for m in matches if m["video_id"] != video_id]
    assert not foreign, f"Leaked {len(foreign)} results from other videos"


@pytest.mark.asyncio
async def test_es_filter_never_leaks():
    """Elasticsearch term filter returns only the requested video."""
    if not settings.ELASTICSEARCH_URL:
        pytest.skip("ELASTICSEARCH_URL is not configured")
    es = ElasticsearchIndex()
    try:
        resp = await es._client.search(index=es.index_name, body={"size": 1})
        video_id = resp["hits"]["hits"][0]["_source"]["video_id"]
        hits = await es.search_text(
            "people", ["caption.caption"], top_k=50, video_id=video_id
        )
        if hits:  # A query may legitimately return no matches for a video
            foreign = [h for h in hits if h["video_id"] != video_id]
            assert not foreign, f"ES leaked {len(foreign)} results"
    finally:
        await es.close()


@pytest.mark.asyncio
async def test_service_never_leaks_and_ranks_locally():
    """End-to-end service run: results only from the video, local rank starts at 1."""
    if not settings.QDRANT_URL:
        pytest.skip("QDRANT_URL is not configured")
    repo = QueryStateRepository()
    await repo.initialize()
    history = await repo.list_history(limit=5)
    rec = next(
        (r for r in history if r.parsed_query and r.parsed_query.task_type.value == "KIS"),
        None,
    )
    if rec is None:
        pytest.skip("No completed KIS query in local state DB")

    qdrant = QdrantIndex()
    video_id = await _any_video_id(qdrant)
    router = WorkflowRouter(
        es_index=ElasticsearchIndex(),
        qdrant_index=qdrant,
        openai_client=None,
        http_client=None,
        reranker=RerankOrchestrator(client=None),
    )
    service = VideoScopedRetrievalService(repo, router)
    result = await service.retrieve(
        rec.query_id,
        video_id,
        VideoRetrievalRequest(
            retrieval_top_k=20, fusion_top_k=20, rerank_top_k=10, rerank_mode="off"
        ),
    )
    assert result.scope == "video"
    assert result.cache_status in {"hit", "miss", "bypass"}
    for cand in result.results:
        assert cand.video_id == video_id, f"Leaked result from {cand.video_id}"
    ranks = [c.rank for c in result.results if c.rank is not None]
    if ranks:
        assert ranks == sorted(ranks) and ranks[0] == 1, (
            f"Local ranks must start at 1 and be sequential, got {ranks}"
        )
        assert ranks == list(range(1, len(ranks) + 1))
