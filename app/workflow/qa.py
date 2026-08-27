from __future__ import annotations

from collections.abc import Awaitable, Callable

import httpx
from openai import AsyncOpenAI

from app.core.constants import (
    DEFAULT_TOP_K_FUSION,
    DEFAULT_TOP_K_RERANK,
    DEFAULT_TOP_K_RETRIEVAL,
)
from app.domain.query import ParsedQuery
from app.domain.result import QAResult
from app.fusion.dedup import dedup_candidates
from app.fusion.rrf import RRFFusion
from app.qa.service import QAService
from app.reranking.orchestrator import RerankOrchestrator
from app.reranking.protocol import Reranker
from app.retrieval.base import EngineTraceInfo
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.query_plan import build_search_input
from app.retrieval.registry import ParallelRetrievalRunner, RetrievalTrace
from app.retrieval.visual.qdrant_index import QdrantIndex


class QAWorkflow:
    def __init__(
        self,
        runner: ParallelRetrievalRunner | None = None,
        es_index: ElasticsearchIndex | None = None,
        qdrant_index: QdrantIndex | None = None,
        openai_client: AsyncOpenAI | None = None,
        http_client: httpx.AsyncClient | None = None,
        reranker: Reranker | None = None,
    ):
        self.runner = runner or ParallelRetrievalRunner(
            es_index=es_index, qdrant_index=qdrant_index, http_client=http_client
        )
        self.fusion = RRFFusion()
        self.reranker: Reranker = reranker or RerankOrchestrator(client=openai_client)
        self.qa_service = QAService(client=openai_client)
        self.last_trace: RetrievalTrace | None = None

    async def execute(
        self,
        parsed: ParsedQuery,
        retrieval_top_k: int = DEFAULT_TOP_K_RETRIEVAL,
        fusion_top_k: int = DEFAULT_TOP_K_FUSION,
        rerank_top_k: int = DEFAULT_TOP_K_RERANK,
        qa_top_k: int = 3,
        engine_top_ks: dict[str, int] | None = None,
        on_stage: Callable[[str], Awaitable[None]] | None = None,
    ) -> QAResult:
        eff_retrieval = retrieval_top_k or DEFAULT_TOP_K_RETRIEVAL
        eff_fusion = min(eff_retrieval, fusion_top_k or DEFAULT_TOP_K_FUSION)
        eff_rerank = min(eff_fusion, rerank_top_k or DEFAULT_TOP_K_RERANK)
        eff_qa = min(eff_rerank, qa_top_k or 3)

        search_input = build_search_input(parsed)

        trace = await self.runner.execute_retrieval(
            parsed.search_strategy,
            search_input,
            top_k=eff_retrieval,
            engine_top_ks=engine_top_ks,
        )
        self.last_trace = trace
        if on_stage:
            await on_stage("FUSING")
        fused = self.fusion.fuse(trace, top_k=eff_fusion)
        deduped = dedup_candidates(fused, frame_threshold=25, max_per_video=3)
        if on_stage:
            await on_stage("RERANKING")

        if deduped:
            if getattr(self.reranker, "requires_es_enrichment", True):
                enrichment_trace = await self.runner.enrich_qdrant_candidates(
                    [item.candidate for item in deduped[:eff_rerank]]
                )
                if enrichment_trace:
                    trace.engine_traces.append(enrichment_trace)

            reranked = await self.reranker.rerank(
                parsed.raw_query, deduped, top_k=eff_rerank, parsed_query=parsed
            )

            # Record reranker telemetry in trace (supports multi-stage)
            for r_trace in getattr(self.reranker, "last_traces", []):
                if r_trace:
                    trace.engine_traces.append(r_trace)
        else:
            reranked = []
        question_str = parsed.question or parsed.raw_query
        if on_stage:
            await on_stage("ANSWERING")
        qa_res = await self.qa_service.answer_question(
            question_str, reranked[:eff_qa], language=parsed.language
        )

        # Record QA solver trace
        if getattr(self.qa_service, "last_trace", None) is not None:
            trace.engine_traces.append(self.qa_service.last_trace)
        else:
            if qa_res.evidence_mode in {"error", "mock_error_fallback", "unconfigured"}:
                solver_mode = "error"
            elif qa_res.evidence_mode == "mock":
                solver_mode = "fallback"
            else:
                solver_mode = "live" if qa_res.confidence > 0 else "empty_result"
            trace.engine_traces.append(
                EngineTraceInfo(
                    engine="qa_solver",
                    retrieval_mode=solver_mode,
                    result_count=1 if qa_res.answer != "UNKNOWN" else 0,
                    fallback_reason=f"evidence_mode={qa_res.evidence_mode or 'none'}",
                    query_used=question_str,
                )
            )

        return qa_res
