from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel

from app.core.logging import logger
from app.domain.candidate import Candidate
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput


class EngineTraceInfo(BaseModel):
    """Per-engine telemetry recorded after each search invocation."""

    engine: str  # e.g. 'visual', 'caption', 'reranker'
    retrieval_mode: str  # 'live', 'fake', 'fallback', 'disabled', 'empty_result', 'error', 'skipped'
    fallback_reason: str | None = None
    engine_latency_ms: float = 0.0
    result_count: int = 0
    database: str | None = None  # e.g. 'qdrant:embeddings', 'es:extracts'
    query_used: str | None = None  # the actual query text sent to the engine
    query_mode: str | None = None  # 'raw' or 'understood'
    query_understanding_fallback: bool = False
    query_understanding_fallback_reason: str | None = None
    embedding_mode: str | None = None  # 'remote', 'fake', 'clip'
    images_sent: int | None = None  # number of visual keyframe images sent to VLM
    event_id: str | None = None
    event_order: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    model: str | None = None
    estimated_cost_usd: float | None = None
    # Video-scoped retrieval marks its traces so they are not confused with the
    # global run. `db_filter` records the filter actually sent to the database.
    scope: str | None = None  # 'global' | 'video'
    video_id: str | None = None
    db_filter: dict[str, Any] | None = None


class RetrievalEngine(ABC):
    """Abstract Base Class for all Retrieval Engines."""

    engine_type: SearchEngineType
    _last_trace: EngineTraceInfo | None = None

    @abstractmethod
    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        """Internal search logic to be implemented by child engine classes."""

    async def search(self, query: SearchInput, top_k: int = 100) -> list[Candidate]:
        """Wrapper handling latency metrics, error isolation, and boundary validation."""
        self._last_trace = None
        start_time = time.perf_counter()
        try:
            results = await self._execute_search(query, top_k)
            latency_ms = (time.perf_counter() - start_time) * 1000.0

            # If _execute_search populated _last_trace, fill in latency and count
            if self._last_trace is not None:
                self._last_trace.engine_latency_ms = latency_ms
                self._last_trace.result_count = len(results)
            else:
                # Subclass did not set trace — create a minimal one
                self._last_trace = EngineTraceInfo(
                    engine=self.engine_type.value,
                    retrieval_mode="live",
                    engine_latency_ms=latency_ms,
                    result_count=len(results),
                )

            logger.info(
                f"[{self._last_trace.engine}] mode={self._last_trace.retrieval_mode} "
                f"count={self._last_trace.result_count} "
                f"latency={self._last_trace.engine_latency_ms:.1f}ms"
            )

            # Pooled caption retrieval already carries an independent rank per
            # evidence stream. Do not flatten/re-rank/truncate those pools
            # before global RRF; ordinary engines retain the top-k contract.
            has_independent_pools = any(
                cand.metadata.get("fusion_pool") for cand in results
            )
            if has_independent_pools:
                return results
            for idx, cand in enumerate(results[:top_k], start=1):
                cand.rank = idx
            return results[:top_k]

        except Exception as e:  # noqa: BLE001
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            self._last_trace = EngineTraceInfo(
                engine=self.engine_type.value,
                retrieval_mode="error",
                fallback_reason=str(e),
                engine_latency_ms=latency_ms,
                result_count=0,
            )
            logger.info(
                f"[{self._last_trace.engine}] mode={self._last_trace.retrieval_mode} "
                f"count=0 latency={self._last_trace.engine_latency_ms:.1f}ms"
            )
            logger.error(
                f"[{self.engine_type.value}] Search failed after {latency_ms:.2f}ms: {e}"
            )
            # Return empty list on failure so the rest of the multi-engine pipeline continues
            return []
