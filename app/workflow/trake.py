from __future__ import annotations

from collections.abc import Awaitable, Callable

import httpx

from app.core.constants import DEFAULT_TOP_K_FUSION, DEFAULT_TOP_K_RETRIEVAL
from app.domain.query import ParsedQuery
from app.domain.result import TRAKEResult
from app.fusion.rrf import RRFFusion
from app.retrieval.base import EngineTraceInfo
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.query_plan import build_search_input
from app.retrieval.registry import ParallelRetrievalRunner, RetrievalTrace
from app.retrieval.visual.qdrant_index import QdrantIndex
from app.trake.service import TRAKEService


class TRAKEWorkflow:
    def __init__(
        self,
        runner: ParallelRetrievalRunner | None = None,
        es_index: ElasticsearchIndex | None = None,
        qdrant_index: QdrantIndex | None = None,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.runner = runner or ParallelRetrievalRunner(
            es_index=es_index, qdrant_index=qdrant_index, http_client=http_client
        )
        self.fusion = RRFFusion()
        self.trake_service = TRAKEService(runner=self.runner)
        self.last_trace: RetrievalTrace | None = None

    async def execute(
        self,
        parsed: ParsedQuery,
        retrieval_top_k: int = DEFAULT_TOP_K_RETRIEVAL,
        fusion_top_k: int = DEFAULT_TOP_K_FUSION,
        engine_top_ks: dict[str, int] | None = None,
        on_stage: Callable[[str], Awaitable[None]] | None = None,
    ) -> TRAKEResult:
        eff_retrieval = retrieval_top_k or DEFAULT_TOP_K_RETRIEVAL
        eff_fusion = min(eff_retrieval, fusion_top_k or DEFAULT_TOP_K_FUSION)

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

        res = await self.trake_service.solve_trake(parsed, fused)

        trace.engine_traces.append(
            EngineTraceInfo(
                engine="trake_solver",
                retrieval_mode="live" if res.frame_ids else "empty_result",
                result_count=len(res.frame_ids),
                query_used=parsed.raw_query,
            )
        )

        return res
