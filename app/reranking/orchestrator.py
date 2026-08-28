from __future__ import annotations

import time

from openai import AsyncOpenAI

from app.core.config import settings
from app.core.constants import DEFAULT_TOP_K_RERANK
from app.domain.query import ParsedQuery
from app.fusion.rrf import FusedCandidate
from app.reranking.hybrid import HybridReranker
from app.reranking.llm_text import TextLLMReranker
from app.reranking.schemas import RerankedCandidate, RerankMode
from app.reranking.vlm import VLMReranker
from app.retrieval.base import EngineTraceInfo


class RerankOrchestrator:
    """Central orchestrator dispatching to the configured reranker implementation."""

    def __init__(
        self,
        client: AsyncOpenAI | None = None,
        mode: RerankMode | None = None,
        vlm_top_k: int | None = None,
    ):
        self.client = client
        self._configured_mode = mode
        self.text_reranker = TextLLMReranker(client=client)
        self.vlm_reranker = VLMReranker(client=client, top_k=vlm_top_k)
        self.hybrid_reranker = HybridReranker(
            client=client,
            text_reranker=self.text_reranker,
            vlm_reranker=self.vlm_reranker,
        )
        self._off_trace: EngineTraceInfo | None = None

    @property
    def active_mode(self) -> RerankMode:
        return self._configured_mode or settings.RERANK_MODE

    @property
    def requires_es_enrichment(self) -> bool:
        return self.active_mode in {"text", "hybrid"}

    @property
    def last_traces(self) -> list[EngineTraceInfo]:
        mode = self.active_mode
        if mode == "off":
            return [self._off_trace] if self._off_trace else []
        if mode == "text":
            return self.text_reranker.last_traces
        if mode == "vlm":
            return self.vlm_reranker.last_traces
        if mode == "hybrid":
            return self.hybrid_reranker.last_traces
        return []

    @staticmethod
    def _normalized_rrf(candidates: list[FusedCandidate]) -> dict[str, float]:
        max_rrf = max((candidate.fused_score for candidate in candidates), default=0.0)
        return {
            candidate.candidate.candidate_id: (
                candidate.fused_score / max_rrf if max_rrf > 0 else 0.0
            )
            for candidate in candidates
        }

    async def rerank(
        self,
        raw_query: str,
        candidates: list[FusedCandidate],
        top_k: int | None = None,
        parsed_query: ParsedQuery | None = None,
    ) -> list[RerankedCandidate]:
        mode = self.active_mode

        if mode == "off":
            started = time.perf_counter()
            target_top_k = top_k or DEFAULT_TOP_K_RERANK
            selected = candidates[: min(target_top_k, len(candidates))]
            normalized = self._normalized_rrf(selected)
            self._off_trace = EngineTraceInfo(
                engine="rerank_orchestrator",
                retrieval_mode="disabled",
                fallback_reason="RERANK_MODE=off",
                engine_latency_ms=(time.perf_counter() - started) * 1000,
                result_count=len(selected),
                query_used=raw_query,
            )
            return [
                RerankedCandidate(
                    fused_candidate=item,
                    rrf_normalized_score=normalized[item.candidate.candidate_id],
                    text_llm_score=None,
                    text_rerank_score=None,
                    vlm_score=None,
                    final_score=normalized[item.candidate.candidate_id],
                    rerank_mode="off",
                    evidence=["Rerank disabled; preserved RRF order"],
                )
                for item in selected
            ]

        if mode == "text":
            return await self.text_reranker.rerank(
                raw_query=raw_query,
                candidates=candidates,
                top_k=top_k,
                parsed_query=parsed_query,
            )

        if mode == "vlm":
            return await self.vlm_reranker.rerank(
                raw_query=raw_query,
                candidates=candidates,
                top_k=top_k,
                parsed_query=parsed_query,
            )

        if mode == "hybrid":
            return await self.hybrid_reranker.rerank(
                raw_query=raw_query,
                candidates=candidates,
                top_k=top_k,
                parsed_query=parsed_query,
            )

        # Fallback for unrecognized mode
        return await self.text_reranker.rerank(
            raw_query=raw_query,
            candidates=candidates,
            top_k=top_k,
            parsed_query=parsed_query,
        )
