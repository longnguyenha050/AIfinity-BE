from __future__ import annotations

import time

from openai import AsyncOpenAI

from app.core.config import settings
from app.core.logging import logger
from app.domain.query import ParsedQuery
from app.fusion.rrf import FusedCandidate
from app.reranking.llm_text import TextLLMReranker
from app.reranking.schemas import RerankedCandidate
from app.reranking.vlm import VLMReranker
from app.retrieval.base import EngineTraceInfo


class HybridReranker:
    """Cascading 2-stage reranker: Text LLM filters Top-20, VLM visually verifies Top-5."""

    def __init__(
        self,
        client: AsyncOpenAI | None = None,
        text_reranker: TextLLMReranker | None = None,
        vlm_reranker: VLMReranker | None = None,
    ):
        self.client = client
        self.text_reranker = text_reranker or TextLLMReranker(client=client)
        self.vlm_reranker = vlm_reranker or VLMReranker(client=client)
        self._vlm_trace: EngineTraceInfo | None = None

    @property
    def requires_es_enrichment(self) -> bool:
        """Stage 1 requires Elasticsearch metadata extracts."""
        return True

    @property
    def last_traces(self) -> list[EngineTraceInfo]:
        """Combine traces from both text and vision stages."""
        traces: list[EngineTraceInfo] = []
        if self.text_reranker.last_traces:
            traces.extend(self.text_reranker.last_traces)
        if self._vlm_trace:
            traces.append(self._vlm_trace)
        return traces

    async def rerank(
        self,
        raw_query: str,
        candidates: list[FusedCandidate],
        top_k: int | None = None,
        parsed_query: ParsedQuery | None = None,
    ) -> list[RerankedCandidate]:
        self._vlm_trace = None
        target_top_k = top_k or settings.TEXT_RERANK_TOP_K

        # --- Stage 1: Text LLM Reranking on Top-20 ---
        text_results = await self.text_reranker.rerank(
            raw_query=raw_query,
            candidates=candidates,
            top_k=target_top_k,
            parsed_query=parsed_query,
        )

        if not text_results:
            return []

        # Check if text stage failed
        text_trace = (
            self.text_reranker.last_traces[0]
            if self.text_reranker.last_traces
            else None
        )
        text_failed = text_trace is not None and text_trace.retrieval_mode in {
            "error",
            "disabled",
        }

        if text_failed and settings.HYBRID_REQUIRE_TEXT_SUCCESS:
            logger.info(
                "Hybrid rerank skipping VLM because Text stage failed and HYBRID_REQUIRE_TEXT_SUCCESS=True"
            )
            return [
                RerankedCandidate(
                    fused_candidate=item.fused_candidate,
                    rrf_normalized_score=item.rrf_normalized_score,
                    text_llm_score=item.text_llm_score,
                    text_rerank_score=item.text_rerank_score,
                    vlm_score=None,
                    final_score=item.final_score,
                    rerank_mode="hybrid",
                    evidence=item.evidence,
                )
                for item in text_results
            ]

        # --- Stage 2: VLM Visual Verification on Top-5 ---
        vlm_k = min(self.vlm_reranker.top_k, len(text_results))
        top_subset = text_results[:vlm_k]
        remaining_subset = text_results[vlm_k:]

        started_vlm = time.perf_counter()
        (
            scores_by_id,
            valid_images,
            images_sent,
            _vlm_latency_ms,
            error,
        ) = await self.vlm_reranker.evaluate_visual_candidates(
            raw_query=raw_query,
            candidates=[item.fused_candidate for item in top_subset],
            parsed_query=parsed_query,
        )

        vlm_weight = max(0.0, min(1.0, float(settings.VLM_RERANK_WEIGHT)))
        hybrid_results: list[RerankedCandidate] = []

        for item in top_subset:
            cand_id = item.fused_candidate.candidate.candidate_id
            text_score = (
                item.text_rerank_score
                if item.text_rerank_score is not None
                else item.final_score
            )

            if cand_id in scores_by_id:
                v_score = scores_by_id[cand_id]
                final_score = (1 - vlm_weight) * text_score + vlm_weight * v_score
                evidence = item.evidence + [f"VLM visual score: {v_score:.2f}"]
            elif cand_id not in valid_images:
                v_score = None
                final_score = text_score
                evidence = item.evidence + [
                    "Candidate keyframe image missing; preserved text score"
                ]
            elif error:
                v_score = None
                final_score = text_score
                evidence = item.evidence + [
                    f"VLM visual stage failed ({error}); preserved text score"
                ]
            else:
                v_score = None
                final_score = text_score
                evidence = item.evidence + [
                    "VLM returned no score; preserved text score"
                ]

            hybrid_results.append(
                RerankedCandidate(
                    fused_candidate=item.fused_candidate,
                    rrf_normalized_score=item.rrf_normalized_score,
                    text_llm_score=item.text_llm_score,
                    text_rerank_score=item.text_rerank_score,
                    vlm_score=v_score,
                    final_score=final_score,
                    rerank_mode="hybrid",
                    evidence=evidence,
                )
            )

        # Candidates 6..20 keep their stage 1 text score
        for item in remaining_subset:
            hybrid_results.append(
                RerankedCandidate(
                    fused_candidate=item.fused_candidate,
                    rrf_normalized_score=item.rrf_normalized_score,
                    text_llm_score=item.text_llm_score,
                    text_rerank_score=item.text_rerank_score,
                    vlm_score=None,
                    final_score=item.final_score,
                    rerank_mode="hybrid",
                    evidence=item.evidence + ["Outside Top-VLM evaluation pool"],
                )
            )

        hybrid_results.sort(key=lambda x: x.final_score, reverse=True)

        if error:
            if not self.client:
                retrieval_mode = "disabled"
            elif images_sent == 0:
                retrieval_mode = "skipped"
            else:
                retrieval_mode = "error"
            fallback_reason = error
        elif images_sent > 0 and len(scores_by_id) == 0:
            retrieval_mode = "fallback"
            fallback_reason = "No valid VLM candidate scores returned by model"
        else:
            retrieval_mode = "live"
            fallback_reason = None
        self._vlm_trace = EngineTraceInfo(
            engine="vlm_reranker",
            retrieval_mode=retrieval_mode,
            fallback_reason=fallback_reason,
            engine_latency_ms=(time.perf_counter() - started_vlm) * 1000,
            result_count=len(top_subset),
            images_sent=images_sent,
            query_used=raw_query,
            database=f"azure_foundry:{settings.VLM_RERANK_DEPLOYMENT or settings.AZURE_FOUNDRY_DEPLOYMENT}",
            input_tokens=self.vlm_reranker.last_input_tokens if self.vlm_reranker.last_input_tokens > 0 else None,
            output_tokens=self.vlm_reranker.last_output_tokens if self.vlm_reranker.last_output_tokens > 0 else None,
            reasoning_tokens=self.vlm_reranker.last_reasoning_tokens if self.vlm_reranker.last_reasoning_tokens > 0 else None,
            model=f"azure_foundry:{settings.VLM_RERANK_DEPLOYMENT or settings.AZURE_FOUNDRY_DEPLOYMENT}",
        )
        return hybrid_results
