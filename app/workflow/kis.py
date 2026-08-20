from __future__ import annotations

from collections.abc import Awaitable, Callable

import httpx
from openai import AsyncOpenAI

from app.domain.query import ParsedQuery
from app.domain.result import KISCandidate, KISResult
from app.fusion.dedup import dedup_candidates
from app.fusion.rrf import RRFFusion
from app.reranking.llm_text import LLMTextReranker
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.query_plan import build_search_input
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
    ):
        self.runner = runner or ParallelRetrievalRunner(
            es_index=es_index, qdrant_index=qdrant_index, http_client=http_client
        )
        self.fusion = RRFFusion()
        self.reranker = LLMTextReranker(client=openai_client)
        self.last_trace: RetrievalTrace | None = None

    async def execute(
        self,
        parsed: ParsedQuery,
        retrieval_top_k: int = 50,
        fusion_top_k: int = 50,
        rerank_top_k: int = 20,
        engine_top_ks: dict[str, int] | None = None,
        top_k: int | None = None,
        on_stage: Callable[[str], Awaitable[None]] | None = None,
    ) -> KISResult:
        eff_retrieval = retrieval_top_k or top_k or 50
        eff_fusion = min(eff_retrieval, fusion_top_k or 50)
        eff_rerank = min(eff_fusion, rerank_top_k or 20)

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

        if deduped:
            # ES extracts are only needed by the text reranker. Enrich the
            # exact rerank set, not every Qdrant candidate returned by every
            # pool; this keeps the cross-DB lookup bounded at Top-20.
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
            # Record reranker telemetry in trace
            rerank_trace = getattr(self.reranker, "_last_trace", None)
            if rerank_trace:
                trace.engine_traces.append(rerank_trace)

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
            for c in deduped:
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
