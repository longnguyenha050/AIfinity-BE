from typing import ClassVar

from app.core.config import settings
from app.core.logging import logger
from app.domain.candidate import Candidate, create_candidate
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.base import EngineTraceInfo, RetrievalEngine
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.mock.engine import MockOCREngine


class OCREngine(RetrievalEngine):
    """OCR search engine using BM25 text retrieval via Elasticsearch on ocr.ocr_concat field."""

    engine_type = SearchEngineType.OCR

    # Live ES mapping: ocr is a nested object; ocr_concat is the full-text searchable field
    ES_SEARCH_FIELDS: ClassVar[list[str]] = ["ocr.ocr_concat"]

    def __init__(self, es_index: ElasticsearchIndex | None = None):
        self.es_index = es_index or ElasticsearchIndex()
        self.mock_fallback = MockOCREngine()

    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        # With Query Understanding enabled, OCR must only receive the OCR
        # extraction. Falling back to the general retrieval query adds a
        # semantically unrelated ES request and violates the query policy.
        # Raw mode deliberately continues to search OCR with the full text.
        if query.query_mode == "understood" and not query.ocr_queries:
            index_name = getattr(self.es_index, "index_name", "extracts")
            self._last_trace = EngineTraceInfo(
                engine=self.engine_type.value,
                retrieval_mode="disabled",
                fallback_reason="No OCR query extracted by Query Understanding",
                database=f"es:{index_name}",
            )
            return []

        search_text = (
            (query.ocr_queries[0] if query.ocr_queries else "")
            or query.retrieval_query
            or (query.keywords[0] if query.keywords else "")
        )

        index_name = getattr(self.es_index, "index_name", "extracts")
        db_name = f"es:{index_name}"

        if not search_text:
            logger.warning("OCREngine search text is empty, returning no candidates")
            self._last_trace = EngineTraceInfo(
                engine=self.engine_type.value,
                retrieval_mode="empty_result",
                query_used="",
            )
            return []

        fallback_reason: str | None = None

        # Video-scoped retrieval passes the video_id via metadata_filter.
        vid_filter = (
            query.metadata_filter.get("video_id")
            if query.metadata_filter
            else None
        )

        if settings.is_es_configured:
            try:
                matches = await self.es_index.search_text(
                    query_text=search_text,
                    fields=self.ES_SEARCH_FIELDS,
                    top_k=top_k,
                    video_id=vid_filter,
                )
                if matches:
                    candidates: list[Candidate] = []
                    for m in matches:
                        m["is_fallback"] = False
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
                    self._last_trace = EngineTraceInfo(
                        engine=self.engine_type.value,
                        retrieval_mode="live",
                        database=db_name,
                        query_used=search_text,
                    )
                    logger.info(
                        f"OCREngine retrieved {len(candidates)} live candidates from ES"
                    )
                    return candidates
                logger.info("OCREngine ES returned 0 hits, attempting fallback")
                fallback_reason = "ES returned 0 hits"
            except Exception as e:  # noqa: BLE001 - external service fallback boundary
                logger.warning(f"OCREngine ES query failed ({e}), attempting fallback")
                fallback_reason = f"ES query error: {e}"

        if settings.ENGINE_FALLBACK_TO_MOCK:
            logger.info("OCREngine falling back to MockOCREngine")
            mock_results = await self.mock_fallback.search(query, top_k)
            for c in mock_results:
                c.metadata["is_fallback"] = True
            self._last_trace = EngineTraceInfo(
                engine=self.engine_type.value,
                retrieval_mode="fallback",
                fallback_reason=fallback_reason or "ES not configured",
                database="mock",
                query_used=search_text,
            )
            return mock_results

        self._last_trace = EngineTraceInfo(
            engine=self.engine_type.value,
            retrieval_mode="empty_result"
            if fallback_reason == "ES returned 0 hits"
            else "error",
            fallback_reason=fallback_reason,
            database=db_name,
            query_used=search_text,
        )
        return []
