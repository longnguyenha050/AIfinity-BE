from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.domain.query import ParsedQuery
from app.fusion.rrf import FusedCandidate
from app.reranking.schemas import RerankedCandidate
from app.retrieval.base import EngineTraceInfo


@runtime_checkable
class Reranker(Protocol):
    """Common protocol for all reranker implementations."""

    @property
    def last_traces(self) -> list[EngineTraceInfo]:
        """Engine traces produced by the last rerank invocation (supports multi-stage)."""
        ...

    @property
    def requires_es_enrichment(self) -> bool:
        """Whether this rerank mode requires Elasticsearch metadata enrichment."""
        ...

    async def rerank(
        self,
        raw_query: str,
        candidates: list[FusedCandidate],
        top_k: int | None = None,
        parsed_query: ParsedQuery | None = None,
    ) -> list[RerankedCandidate]:
        """Rerank candidates and return scored candidates."""
        ...
