from __future__ import annotations

from collections.abc import Awaitable, Callable

import httpx
from openai import AsyncOpenAI

from app.core.constants import DEFAULT_TOP_K_FUSION, DEFAULT_TOP_K_RETRIEVAL
from app.domain.enums import SearchEngineType
from app.domain.query import ParsedQuery
from app.domain.result import TRAKEResult
from app.retrieval.base import EngineTraceInfo
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.registry import ParallelRetrievalRunner, RetrievalTrace
from app.retrieval.visual.qdrant_index import QdrantIndex
from app.trake.engines import MultiQueryVisualEngine
from app.trake.service import TRAKEService
from app.trake.settings import trake_settings


class TRAKEWorkflow:
    """TRAKE v2: the service owns retrieval (per-event), voting, DP, and rows.

    Unlike KIS/QA, no single upfront retrieval pass happens here — the solver
    issues one retrieval per decomposed event, which is the whole point
    (video-level voting needs independent per-event evidence).
    """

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
        # Swap in the TRAKE-owned visual engine (multi-phrasing search) without
        # touching the shared VisualEngine that KIS and QA run. The runner
        # rebuilds default engines per request, so the swap is applied through
        # its factory rather than by mutating `engines` once.
        if runner is None:
            build_default = self.runner._build_default_engines

            def _build_with_trake_visual() -> dict:
                engines = build_default()
                engines[SearchEngineType.VISUAL] = MultiQueryVisualEngine(
                    qdrant_index=qdrant_index,
                    es_index=es_index,
                    http_client=http_client,
                    enrich_qdrant_candidates=es_index is None,
                )
                return engines

            self.runner._build_default_engines = _build_with_trake_visual  # type: ignore[method-assign]
        self.trake_service = TRAKEService(
            runner=self.runner,
            openai_client=openai_client,
            qdrant_index=qdrant_index,
        )
        self.last_trace: RetrievalTrace | None = None

    async def execute(
        self,
        parsed: ParsedQuery,
        retrieval_top_k: int = DEFAULT_TOP_K_RETRIEVAL,
        fusion_top_k: int = DEFAULT_TOP_K_FUSION,
        engine_top_ks: dict[str, int] | None = None,
        on_stage: Callable[[str], Awaitable[None]] | None = None,
    ) -> TRAKEResult:
        del fusion_top_k, engine_top_ks  # per-event depth is TRAKE-specific

        if on_stage:
            await on_stage("FUSING")

        # Per-event lists must be deep enough for video voting to reach the
        # true video; honor a larger explicit request, never a smaller one.
        res = await self.trake_service.solve(
            parsed,
            event_top_k=max(retrieval_top_k or 0, trake_settings.TRAKE_EVENT_TOP_K),
        )

        self.last_trace = self.trake_service.last_trace or RetrievalTrace()
        self.last_trace.engine_traces.append(
            EngineTraceInfo(
                engine="trake_solver",
                retrieval_mode="live" if res.sequences else "empty_result",
                result_count=len(res.sequences),
                query_used=parsed.raw_query,
            )
        )
        return res
