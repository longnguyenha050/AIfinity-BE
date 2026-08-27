"""Video-scoped retrieval: deep retrieval restricted to a single video.

Orchestrates cache lookup/persist around the existing KIS workflow with a
``video_id`` filter, producing a ``VideoScopedResult`` whose candidates carry
video-local ranks and whose trace is stored separately from the parent query's
global trace.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from app.core.config import settings
from app.core.constants import (
    DEFAULT_TOP_K_FUSION,
    DEFAULT_TOP_K_RERANK,
    DEFAULT_TOP_K_RETRIEVAL,
)
from app.domain.enums import QueryState, TaskType
from app.domain.result import KISCandidate
from app.domain.video_scoped import (
    CandidateCounts,
    FusionTrace,
    RerankTrace,
    VideoRetrievalRequest,
    VideoScopedResult,
    VideoScopedTrace,
)
from app.retrieval.base import EngineTraceInfo
from app.retrieval.visual.qdrant_index import QdrantIndex
from app.state.repository import QueryStateRepository
from app.telemetry.token_usage import compute_token_usage_summary
from app.workflow.router import WorkflowRouter

VIDEO_RUN_TTL_SECONDS = 30 * 60

# Traces that are not retrieval engines; excluded from retrieved-by-engine counts.
_NON_RETRIEVAL_ENGINES = {
    "text_llm_reranker",
    "vlm_reranker",
    "hybrid_reranker",
    "rerank_orchestrator",
    "es_enrichment",
}

_ALLOWED_STATES = {
    QueryState.QUERY_APPROVED,
    QueryState.SEARCHING,
    QueryState.COMPLETED,
    QueryState.COMPLETED_WITH_ERRORS,
}


class QueryNotReadyError(Exception):
    """The parent query has no approved/run parsed plan."""


class UnsupportedTaskTypeError(Exception):
    """Video-scoped retrieval applies only to KIS queries."""


class VideoScopedRetrievalService:
    """Cache-aware orchestrator for video-scoped retrieval."""

    def __init__(
        self,
        repo: QueryStateRepository,
        workflow_router: WorkflowRouter,
        qdrant_index: QdrantIndex | None = None,
    ):
        self.repo = repo
        self.workflow_router = workflow_router
        # Resolves video duration for the result timeline; falls back to a
        # settings-configured client when the endpoint does not inject one.
        self.qdrant_index = qdrant_index or QdrantIndex()

    # ------------------------------------------------------------------
    # Config & cache keying
    # ------------------------------------------------------------------

    @staticmethod
    def _effective_config(
        record: Any, request: VideoRetrievalRequest
    ) -> dict[str, Any]:
        """Resolve request body against the parent query's stored config."""
        retrieval_top_k = (
            request.retrieval_top_k
            or record.retrieval_top_k
            or DEFAULT_TOP_K_RETRIEVAL
        )
        fusion_top_k = (
            request.fusion_top_k or record.fusion_top_k or DEFAULT_TOP_K_FUSION
        )
        rerank_top_k = (
            request.rerank_top_k or record.rerank_top_k or DEFAULT_TOP_K_RERANK
        )
        rerank_mode = request.rerank_mode or "off"
        strategy = None
        if record.parsed_query is not None:
            strategy_model = getattr(record.parsed_query, "search_strategy", None)
            if strategy_model is not None:
                strategy = strategy_model.model_dump()
        return {
            "retrieval_top_k": retrieval_top_k,
            "fusion_top_k": fusion_top_k,
            "rerank_top_k": rerank_top_k,
            "rerank_mode": rerank_mode,
            "enabled_engines": strategy,
        }

    def _config_version(self, config: dict[str, Any]) -> str:
        """Hash of the effective config; changes invalidate cached runs.

        Includes per-request top-ks, enabled engines, the effective rerank
        mode, and the rerank-affecting settings so that a config change on the
        backend also invalidates old cache entries.
        """
        payload = {
            **config,
            "rerank_settings": {
                "RERANK_MODE": settings.RERANK_MODE,
                "TEXT_RERANK_TOP_K": settings.TEXT_RERANK_TOP_K,
                "TEXT_RERANK_CONTEXT_TOP_K": settings.TEXT_RERANK_CONTEXT_TOP_K,
                "TEXT_RERANK_WEIGHT": settings.TEXT_RERANK_WEIGHT,
                "VLM_RERANK_TOP_K": settings.VLM_RERANK_TOP_K,
                "VLM_RERANK_DEPLOYMENT": settings.VLM_RERANK_DEPLOYMENT,
                "VLM_RERANK_WEIGHT": settings.VLM_RERANK_WEIGHT,
            },
        }
        raw = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _cache_key(query_id: str, video_id: str, language: str, version: str) -> str:
        return f"{query_id}|{video_id}|{language}|{version}"

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def retrieve(
        self,
        query_id: str,
        video_id: str,
        request: VideoRetrievalRequest,
    ) -> VideoScopedResult:
        """Run (or return cached) video-scoped retrieval for one video."""
        record = await self.repo.get_query(query_id)  # raises QueryNotFoundError

        if record.parsed_query is None or record.state not in _ALLOWED_STATES:
            raise QueryNotReadyError(
                f"Query '{query_id}' has no approved/run parsed plan "
                f"(state={record.state.value})."
            )
        if record.parsed_query.task_type != TaskType.KIS:
            raise UnsupportedTaskTypeError(
                f"Video-scoped retrieval requires a KIS query; got "
                f"{record.parsed_query.task_type}."
            )

        config = self._effective_config(record, request)
        version = self._config_version(config)
        cache_key = self._cache_key(query_id, video_id, record.language, version)

        if not request.force_refresh:
            cached = await self.repo.get_video_retrieval_run(cache_key)
            if cached is not None:
                return self._from_cached(cached)

        cache_status: str = "bypass" if request.force_refresh else "miss"
        started_at = datetime.now(timezone.utc)
        trace = VideoScopedTrace(
            query_id=query_id,
            video_id=video_id,
            retrieval_config=config,
            cache_status=cache_status,  # type: ignore[arg-type]
            started_at=started_at,
        )

        try:
            result = await self.workflow_router.execute_workflow(
                record.parsed_query,
                retrieval_top_k=config["retrieval_top_k"],
                fusion_top_k=config["fusion_top_k"],
                rerank_top_k=config["rerank_top_k"],
                rerank_mode=config["rerank_mode"],
                video_id=video_id,
            )
        except Exception as exc:  # noqa: BLE001 - pipeline failures are traced
            trace.error = str(exc)
            trace.completed_at = datetime.now(timezone.utc)
            trace.duration_ms = round(
                (trace.completed_at - started_at).total_seconds() * 1000, 3
            )
            # Do not cache errored runs so a later retry re-runs the pipeline.
            return VideoScopedResult(
                query_id=query_id,
                video_id=video_id,
                cache_status=trace.cache_status,  # type: ignore[arg-type]
                results=[],
                trace=trace,
            )

        results = result.results or []
        # Video-local rank starts at 1.
        for idx, cand in enumerate(results, start=1):
            cand.rank = idx

        wf_trace = self.workflow_router.last_trace
        engine_traces: list[EngineTraceInfo] = list(
            wf_trace.engine_traces if wf_trace is not None else []
        )
        for et in engine_traces:
            et.scope = "video"
            et.video_id = video_id
            et.db_filter = {"video_id": video_id}

        counts = self.workflow_router.last_candidate_counts or {}
        fused_unique = counts.get("fused_unique_frames", len(results))

        retrieved_by_engine: dict[str, int] = {}
        for et in engine_traces:
            if et.engine in _NON_RETRIEVAL_ENGINES:
                continue
            retrieved_by_engine[et.engine] = (
                retrieved_by_engine.get(et.engine, 0) + et.result_count
            )

        rerank_traces = [
            et
            for et in engine_traces
            if et.engine in _NON_RETRIEVAL_ENGINES and et.engine != "es_enrichment"
        ]
        rerank_latency = sum(et.engine_latency_ms for et in rerank_traces)
        rerank_model = next(
            (et.model for et in rerank_traces if et.model), None
        )
        rerank_tokens = compute_token_usage_summary(
            parsed_query=None, engine_traces=engine_traces
        )

        trace.completed_at = datetime.now(timezone.utc)
        trace.duration_ms = round(
            (trace.completed_at - started_at).total_seconds() * 1000, 3
        )
        trace.engine_traces = engine_traces
        trace.fusion = FusionTrace(
            rrf_k=60,
            weights={"default": 1.0},
            source_counts=dict(retrieved_by_engine),
            input_frames=sum(retrieved_by_engine.values()),
            output_frames=fused_unique,
        )
        trace.rerank = RerankTrace(
            mode=config["rerank_mode"],
            model=rerank_model,
            latency_ms=round(rerank_latency, 3),
            input_frames=fused_unique,
            output_frames=len(results),
            input_tokens=rerank_tokens.reranker.input_tokens
            if rerank_tokens.reranker
            else None,
            output_tokens=rerank_tokens.reranker.output_tokens
            if rerank_tokens.reranker
            else None,
            estimated_cost_usd=rerank_tokens.reranker.estimated_cost_usd
            if rerank_tokens.reranker
            else None,
        )
        trace.candidate_counts = CandidateCounts(
            retrieved_by_engine=dict(retrieved_by_engine),
            fused_unique_frames=fused_unique,
            reranked_frames=len(results),
        )
        trace.token_usage = rerank_tokens

        # Resolve the video duration so the frontend can position results on a
        # timeline. Best-effort: a failure falls back to 0 (timeline hidden).
        try:
            video_duration = await self.qdrant_index.get_video_duration(video_id)
        except Exception:  # noqa: BLE001 - timeline is non-critical
            video_duration = 0.0

        scoped = VideoScopedResult(
            query_id=query_id,
            video_id=video_id,
            cache_status=trace.cache_status,  # type: ignore[arg-type]
            results=results,
            trace=trace,
            video_duration_seconds=video_duration,
        )
        await self._persist(cache_key, version, config, scoped)
        return scoped

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    async def _persist(
        self,
        cache_key: str,
        version: str,
        config: dict[str, Any],
        scoped: VideoScopedResult,
    ) -> None:
        """Write a successful run row (last-write-wins) with a 30-min TTL."""
        trace = scoped.trace
        completed_at = trace.completed_at or datetime.now(timezone.utc)
        expires_at = completed_at + timedelta(seconds=VIDEO_RUN_TTL_SECONDS)
        config_repr = config if trace.cache_status == "miss" or trace.cache_status == "bypass" else trace.retrieval_config
        run = {
            "run_id": str(uuid.uuid4()),
            "query_id": scoped.query_id,
            "video_id": scoped.video_id,
            "cache_key": cache_key,
            "config_version": version,
            "cache_status": trace.cache_status,
            "retrieval_top_k": config.get("retrieval_top_k"),
            "fusion_top_k": config.get("fusion_top_k"),
            "rerank_top_k": config.get("rerank_top_k"),
            "rerank_mode": config.get("rerank_mode"),
            "config_json": json.dumps(config_repr, ensure_ascii=False),
            "engine_traces_json": json.dumps(
                [et.model_dump(mode="json") for et in trace.engine_traces],
                ensure_ascii=False,
            ),
            "fusion_json": trace.fusion.model_dump_json(),
            "rerank_json": trace.rerank.model_dump_json(),
            "candidate_counts_json": trace.candidate_counts.model_dump_json(),
            "results_json": json.dumps(
                [c.model_dump(mode="json") for c in scoped.results],
                ensure_ascii=False,
            ),
            "token_usage_json": (
                trace.token_usage.model_dump_json()
                if trace.token_usage is not None
                else None
            ),
            "video_duration_seconds": scoped.video_duration_seconds,
            "error": trace.error,
            "started_at": trace.started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "duration_ms": trace.duration_ms,
            "expires_at": expires_at.isoformat(),
        }
        await self.repo.save_video_retrieval_run(run)

    def _from_cached(self, row: dict[str, Any]) -> VideoScopedResult:
        """Rebuild a VideoScopedResult from a stored run row."""
        trace = VideoScopedTrace(
            query_id=row["query_id"],
            video_id=row["video_id"],
            retrieval_config=json.loads(row["config_json"] or "{}"),
            cache_status="hit",  # type: ignore[arg-type]
            started_at=datetime.fromisoformat(row["started_at"]),
            completed_at=datetime.fromisoformat(row["completed_at"]),
            duration_ms=row["duration_ms"],
            engine_traces=[
                EngineTraceInfo.model_validate(item)
                for item in json.loads(row["engine_traces_json"] or "[]")
            ],
            fusion=FusionTrace.model_validate(
                json.loads(row["fusion_json"] or "{}")
            ),
            rerank=RerankTrace.model_validate(json.loads(row["rerank_json"] or "{}")),
            candidate_counts=CandidateCounts.model_validate(
                json.loads(row["candidate_counts_json"] or "{}")
            ),
            error=row.get("error"),
            token_usage=(
                compute_token_usage_summary(
                    parsed_query=None,
                    engine_traces=[
                        EngineTraceInfo.model_validate(item)
                        for item in json.loads(row["engine_traces_json"] or "[]")
                    ],
                )
                if row.get("token_usage_json")
                else None
            ),
        )
        results = [
            KISCandidate.model_validate(item)
            for item in json.loads(row["results_json"] or "[]")
        ]
        return VideoScopedResult(
            query_id=row["query_id"],
            video_id=row["video_id"],
            cache_status="hit",  # type: ignore[arg-type]
            results=results,
            trace=trace,
            video_duration_seconds=float(row.get("video_duration_seconds") or 0),
        )
