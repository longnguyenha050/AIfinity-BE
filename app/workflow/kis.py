from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import httpx
from openai import AsyncOpenAI

from app.core.constants import (
    DEFAULT_TOP_K_FUSION,
    DEFAULT_TOP_K_RERANK,
    DEFAULT_TOP_K_RETRIEVAL,
)
from app.domain.query import EventQuery, ParsedQuery
from app.domain.result import KISCandidate, KISResult
from app.fusion.event_video import aggregate_event_candidates
from app.fusion.rrf import FusedCandidate, RRFFusion
from app.reranking.orchestrator import RerankOrchestrator
from app.reranking.protocol import Reranker
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.query_plan import (
    build_event_search_input,
    build_search_input,
    build_video_scoped_search_input,
    build_video_scoped_strategy,
)
from app.retrieval.registry import ParallelRetrievalRunner, RetrievalTrace
from app.retrieval.visual.qdrant_index import QdrantIndex


class KISWorkflow:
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
        self.last_trace: RetrievalTrace | None = None
        # Video-scoped runs record the candidate count at each pipeline stage.
        # Populated by execute(); None for global runs.
        self.last_candidate_counts: dict[str, int] | None = None

    async def execute(
        self,
        parsed: ParsedQuery,
        retrieval_top_k: int = DEFAULT_TOP_K_RETRIEVAL,
        fusion_top_k: int = DEFAULT_TOP_K_FUSION,
        rerank_top_k: int = DEFAULT_TOP_K_RERANK,
        engine_top_ks: dict[str, int] | None = None,
        top_k: int | None = None,
        video_id: str | None = None,
        on_stage: Callable[[str], Awaitable[None]] | None = None,
    ) -> KISResult:
        eff_retrieval = retrieval_top_k or top_k or DEFAULT_TOP_K_RETRIEVAL
        eff_fusion = min(eff_retrieval, fusion_top_k or DEFAULT_TOP_K_FUSION)
        eff_rerank = min(eff_fusion, rerank_top_k or DEFAULT_TOP_K_RERANK)

        is_multi_event = video_id is None and len(parsed.event_queries) > 1
        event_results: list[tuple[EventQuery, list[FusedCandidate]]] = []
        if video_id is not None:
            # Video-scoped deep retrieval: one restricted search over exactly
            # three sources — SigLIP visual, Qwen caption vector, caption.caption.
            trace = await self.runner.execute_retrieval(
                build_video_scoped_strategy(),
                build_video_scoped_search_input(parsed, video_id),
                top_k=eff_retrieval,
                engine_top_ks=engine_top_ks,
            )
        elif is_multi_event:
            traces = await asyncio.gather(
                *(
                    self.runner.execute_retrieval(
                        parsed.search_strategy,
                        build_event_search_input(parsed, event),
                        top_k=eff_retrieval,
                        engine_top_ks=engine_top_ks,
                    )
                    for event in parsed.event_queries
                )
            )
            trace = RetrievalTrace()
            trace_fields = (
                "visual", "caption_qwen", "caption_caption", "caption_scene",
                "caption_actions", "caption_relations", "caption_unique_clues",
                "caption", "ocr", "asr", "object",
            )
            for event, event_trace in zip(parsed.event_queries, traces):
                event_results.append(
                    (event, self.fusion.fuse(event_trace, top_k=eff_fusion))
                )
                for field in trace_fields:
                    getattr(trace, field).extend(getattr(event_trace, field))
                for engine_trace in event_trace.engine_traces:
                    engine_trace.event_id = event.event_id
                    engine_trace.event_order = event.order
                    trace.engine_traces.append(engine_trace)
        else:
            search_input = (
                build_event_search_input(parsed, parsed.event_queries[0])
                if parsed.event_queries
                else build_search_input(parsed)
            )
            trace = await self.runner.execute_retrieval(
                parsed.search_strategy,
                search_input,
                top_k=eff_retrieval,
                engine_top_ks=engine_top_ks,
            )
        self.last_trace = trace
        if on_stage:
            await on_stage("FUSING")
        fused = (
            aggregate_event_candidates(event_results, top_k=eff_fusion)
            if is_multi_event
            else self.fusion.fuse(trace, top_k=eff_fusion)
        )
        self.last_candidate_counts = {
            "fused_unique_frames": len(fused),
        }

        def _make_thumbnail_url(cand) -> str:
            if cand.image_path and (
                cand.image_path.startswith("http://")
                or cand.image_path.startswith("https://")
            ):
                return cand.image_path
            url = f"/api/v1/keyframes/{cand.video_id}/{cand.frame_id}/image"
            try:
                keyframe_index = int(cand.metadata.get("keyframe_index"))
            except (TypeError, ValueError):
                keyframe_index = None
            return f"{url}?keyframe_index={keyframe_index}" if keyframe_index else url

        if on_stage:
            await on_stage("RERANKING")

        if fused:
            if getattr(self.reranker, "requires_es_enrichment", True):
                enrichment_trace = await self.runner.enrich_qdrant_candidates(
                    [item.candidate for item in fused[:eff_rerank]]
                )
                if enrichment_trace:
                    trace.engine_traces.append(enrichment_trace)

            reranked = await self.reranker.rerank(
                parsed.raw_query, fused, top_k=eff_rerank, parsed_query=parsed
            )

            # Record reranker telemetry in trace (supports multi-stage)
            for r_trace in getattr(self.reranker, "last_traces", []):
                if r_trace:
                    trace.engine_traces.append(r_trace)

            final_cands = []
            for r in reranked:
                cand = r.fused_candidate.candidate
                final_cands.append(
                    KISCandidate(
                        video_id=cand.video_id,
                        frame_id=cand.frame_id,
                        score=r.final_score,
                        fused_score=r.fused_candidate.fused_score,
                        rrf_normalized_score=r.rrf_normalized_score,
                        llm_score=r.llm_score,
                        text_llm_score=r.text_llm_score,
                        text_rerank_score=r.text_rerank_score,
                        vlm_score=r.vlm_score,
                        rerank_mode=r.rerank_mode,
                        rerank_score=r.final_score,
                        evidence=r.evidence,
                        timestamp=cand.timestamp
                        if cand.timestamp is not None
                        else cand.metadata.get("pts_time"),
                        watch_url=cand.metadata.get("watch_url"),
                        keyframe_index=cand.metadata.get("keyframe_index"),
                        image_path=cand.image_path,
                        thumbnail_url=_make_thumbnail_url(cand),
                        source=cand.source.value
                        if hasattr(cand.source, "value")
                        else str(cand.source),
                        metadata=cand.metadata,
                    )
                )
        else:
            final_cands = []
            for c in fused:
                cand = c.candidate
                final_cands.append(
                    KISCandidate(
                        video_id=cand.video_id,
                        frame_id=cand.frame_id,
                        score=c.fused_score,
                        fused_score=c.fused_score,
                        rrf_normalized_score=None,
                        llm_score=None,
                        rerank_score=None,
                        evidence=[],
                        timestamp=cand.timestamp
                        if cand.timestamp is not None
                        else cand.metadata.get("pts_time"),
                        watch_url=cand.metadata.get("watch_url"),
                        keyframe_index=cand.metadata.get("keyframe_index"),
                        image_path=cand.image_path,
                        thumbnail_url=_make_thumbnail_url(cand),
                        source=cand.source.value
                        if hasattr(cand.source, "value")
                        else str(cand.source),
                        metadata=cand.metadata,
                    )
                )
        return KISResult(results=final_cands)
