from __future__ import annotations

from app.core.config import settings
from app.core.logging import logger
from app.domain.candidate import Candidate
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.base import EngineTraceInfo, RetrievalEngine
from app.retrieval.mock.engine import MockASREngine


class ASREngine(RetrievalEngine):
    """ASR speech transcript search engine.

    NOTE: The live Elasticsearch index 'extracts' does NOT contain an 'asr' field.
    When ENGINE_FALLBACK_TO_MOCK is False, it reports empty_result/disabled without injecting mock data.
    """

    engine_type = SearchEngineType.ASR

    def __init__(self):
        self.mock_fallback = MockASREngine()

    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        search_text = (
            (query.asr_keywords[0] if query.asr_keywords else "")
            or query.retrieval_query
            or (query.keywords[0] if query.keywords else "")
        )

        if not settings.ENGINE_FALLBACK_TO_MOCK:
            self._last_trace = EngineTraceInfo(
                engine=self.engine_type.value,
                retrieval_mode="disabled",
                fallback_reason="No live ASR data source configured in Elasticsearch",
                database=None,
                query_used=search_text,
            )
            return []

        logger.debug("ASREngine: no live ASR field in ES index, using mock fallback")
        mock_results = await self.mock_fallback.search(query, top_k)
        for c in mock_results:
            c.metadata["is_fallback"] = True
        self._last_trace = EngineTraceInfo(
            engine=self.engine_type.value,
            retrieval_mode="fallback",
            fallback_reason="No ASR field in live ES index 'extracts'",
            database="mock",
            query_used=search_text,
        )
        return mock_results
