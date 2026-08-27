from __future__ import annotations

import httpx

from app.core.config import settings
from app.core.logging import logger
from app.domain.candidate import Candidate, create_candidate
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.base import EngineTraceInfo, RetrievalEngine
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.mock.engine import MockVisualEngine
from app.retrieval.visual.encoder import (
    FakeSiglipEncoder,
    RemoteSiglipEncoder,
    VisionTextEncoder,
)
from app.retrieval.visual.qdrant_index import QdrantIndex


class VisualEngine(RetrievalEngine):
    engine_type = SearchEngineType.VISUAL

    def __init__(
        self,
        encoder: VisionTextEncoder | None = None,
        qdrant_index: QdrantIndex | None = None,
        es_index: ElasticsearchIndex | None = None,
        http_client: httpx.AsyncClient | None = None,
        enrich_qdrant_candidates: bool = True,
    ):
        self.encoder = encoder or (
            FakeSiglipEncoder()
            if settings.SIGLIP_FAKE_ENABLED
            else RemoteSiglipEncoder(http_client=http_client)
        )
        self.qdrant_index = qdrant_index or QdrantIndex()
        self.es_index = es_index or ElasticsearchIndex()
        self.enrich_qdrant_candidates = enrich_qdrant_candidates
        self.mock_fallback = MockVisualEngine()

    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        search_text = (
            query.visual_queries[0]
            if (query.visual_queries and query.visual_queries[0])
            else query.retrieval_query
        )

        collection = getattr(self.qdrant_index, "collection_name", "embeddings")
        db_name = f"qdrant:{collection}[siglip2]"

        if not search_text:
            logger.warning("VisualEngine search text is empty, returning no candidates")
            self._last_trace = EngineTraceInfo(
                engine=self.engine_type.value,
                retrieval_mode="empty_result",
                query_used="",
            )
            return []

        fallback_reason: str | None = None
        qdrant_url = getattr(self.qdrant_index, "url", None) or settings.QDRANT_URL
        is_qdrant_available = bool(qdrant_url and settings.QDRANT_RETRIEVAL_ENABLED)

        if is_qdrant_available:
            try:
                logger.debug(f"VisualEngine encoding query text: {search_text}")
                query_vec = await self.encoder.encode_text(search_text)
                # Extract video_id from metadata_filter for video-scoped retrieval
                vid_filter = query.metadata_filter.get("video_id") if query.metadata_filter else None
                matches = await self.qdrant_index.search(
                    query_vec, top_k=top_k, using_vector="siglip2",
                    video_id=vid_filter,
                )

                if matches:
                    # Cross-DB enrichment via Elasticsearch _mget if ES is available
                    es_url = (
                        getattr(self.es_index, "url", None)
                        or settings.ELASTICSEARCH_URL
                    )
                    if (
                        self.enrich_qdrant_candidates
                        and (es_url and settings.ES_RETRIEVAL_ENABLED)
                        and self.es_index
                    ):
                        doc_ids = [m["point_id"] for m in matches if m.get("point_id")]
                        if doc_ids:
                            try:
                                extracted_map = await self.es_index.mget_extracts(
                                    doc_ids
                                )
                                for m in matches:
                                    pid = m.get("point_id")
                                    if pid and pid in extracted_map:
                                        ext = extracted_map[pid]
                                        if ext.get("caption"):
                                            m["caption"] = ext["caption"]
                                        if ext.get("object"):
                                            m["object"] = ext["object"]
                                        if ext.get("ocr"):
                                            m["ocr"] = ext["ocr"]
                            except Exception as me:  # noqa: BLE001 - optional enrichment
                                logger.warning(
                                    f"VisualEngine cross-DB mget failed: {me}"
                                )

                    candidates: list[Candidate] = []
                    for m in matches:
                        m["is_fallback"] = False
                        raw_emb_mode = getattr(self.encoder, "embedding_mode", "remote")
                        emb_mode = (
                            raw_emb_mode if isinstance(raw_emb_mode, str) else "remote"
                        )
                        m["embedding_mode"] = emb_mode
                        cand = create_candidate(
                            video_id=m["video_id"],
                            frame_id=m["frame_id"],
                            source=self.engine_type,
                            score=m.get("score", 0.0),
                            rank=m.get("rank", 1),
                            keyframe_id=m.get("keyframe_id"),
                            timestamp=m.get("timestamp"),
                            image_path=m.get("image_path"),
                            metadata=m,
                        )
                        candidates.append(cand)
                    raw_emb_mode = getattr(self.encoder, "embedding_mode", "remote")
                    emb_mode = (
                        raw_emb_mode if isinstance(raw_emb_mode, str) else "remote"
                    )
                    self._last_trace = EngineTraceInfo(
                        engine=self.engine_type.value,
                        retrieval_mode="live",
                        database=db_name,
                        query_used=search_text,
                        embedding_mode=emb_mode,
                    )
                    logger.info(
                        f"VisualEngine retrieved {len(candidates)} live candidates from Qdrant"
                    )
                    return candidates

                logger.info(
                    "VisualEngine Qdrant returned 0 matches, attempting fallback"
                )
                fallback_reason = "Qdrant returned 0 matches"
            except Exception as e:  # noqa: BLE001 - external service fallback boundary
                logger.warning(
                    f"VisualEngine Qdrant query failed ({e}), attempting fallback"
                )
                fallback_reason = f"Qdrant query error: {e}"

        if settings.ENGINE_FALLBACK_TO_MOCK:
            logger.info("VisualEngine falling back to MockVisualEngine")
            mock_results = await self.mock_fallback.search(query, top_k)
            for c in mock_results:
                c.metadata["is_fallback"] = True
            self._last_trace = EngineTraceInfo(
                engine=self.engine_type.value,
                retrieval_mode="fallback",
                fallback_reason=fallback_reason or "Qdrant not configured",
                database="mock",
                query_used=search_text,
            )
            return mock_results

        self._last_trace = EngineTraceInfo(
            engine=self.engine_type.value,
            retrieval_mode="empty_result"
            if fallback_reason == "Qdrant returned 0 matches"
            else "error",
            fallback_reason=fallback_reason,
            database=db_name,
            query_used=search_text,
        )
        return []
