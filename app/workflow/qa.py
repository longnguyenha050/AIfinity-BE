from __future__ import annotations

from collections.abc import Awaitable, Callable

import httpx
from openai import AsyncOpenAI

from app.domain.query import ParsedQuery
from app.domain.result import QAResult
from app.fusion.dedup import dedup_candidates
from app.fusion.rrf import RRFFusion
from app.qa.service import QAService
from app.reranking.llm_text import LLMTextReranker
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
    ):
        self.runner = runner or ParallelRetrievalRunner(
            es_index=es_index, qdrant_index=qdrant_index, http_client=http_client
        )
        self.fusion = RRFFusion()
        self.reranker = LLMTextReranker(client=openai_client)
        self.qa_service = QAService(client=openai_client)
        self.last_trace: RetrievalTrace | None = None

    async def execute(
        self,
        parsed: ParsedQuery,
        retrieval_top_k: int = 50,
        fusion_top_k: int = 50,
        rerank_top_k: int = 20,
        qa_top_k: int = 3,
        engine_top_ks: dict[str, int] | None = None,
        on_stage: Callable[[str], Awaitable[None]] | None = None,
    ) -> QAResult:
        eff_retrieval = retrieval_top_k or 50
        eff_fusion = min(eff_retrieval, fusion_top_k or 50)
        eff_rerank = min(eff_fusion, rerank_top_k or 20)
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

        enrichment_trace = await self.runner.enrich_qdrant_candidates(
            [item.candidate for item in deduped[:eff_rerank]]
        )
        if enrichment_trace:
            trace.engine_traces.append(enrichment_trace)
        if on_stage:
            await on_stage("RERANKING")
        reranked = await self.reranker.rerank(
            parsed.raw_query, deduped, top_k=eff_rerank
        )

        # Record reranker trace
        rerank_trace = getattr(self.reranker, "_last_trace", None)
        if rerank_trace:
            trace.engine_traces.append(rerank_trace)

        question_str = parsed.question or parsed.raw_query
        if on_stage:
            await on_stage("ANSWERING")
        qa_res = await self.qa_service.answer_question(question_str, reranked[:eff_qa])

        # Record QA solver trace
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
