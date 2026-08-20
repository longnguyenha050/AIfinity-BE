import asyncio
import time

import httpx
from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.logging import logger
from app.domain.candidate import Candidate
from app.domain.enums import SearchEngineType
from app.domain.query import SearchStrategy
from app.domain.retrieval import SearchInput
from app.retrieval.asr.engine import ASREngine
from app.retrieval.base import EngineTraceInfo, RetrievalEngine
from app.retrieval.caption.engine import CaptionEngine
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.object.engine import ObjectEngine
from app.retrieval.ocr.engine import OCREngine
from app.retrieval.visual.engine import VisualEngine
from app.retrieval.visual.qdrant_index import QdrantIndex


class RetrievalTrace(BaseModel):
    """Audit trace storing raw retrieval candidate outputs from each engine and engine telemetry."""

    visual: list[Candidate] = Field(default_factory=list)
    # Independent caption evidence pools. They intentionally do not get
    # collapsed into `caption` before global RRF.
    caption_qwen: list[Candidate] = Field(default_factory=list)
    caption_caption: list[Candidate] = Field(default_factory=list)
    caption_scene: list[Candidate] = Field(default_factory=list)
    caption_actions: list[Candidate] = Field(default_factory=list)
    caption_relations: list[Candidate] = Field(default_factory=list)
    caption_unique_clues: list[Candidate] = Field(default_factory=list)
    caption: list[Candidate] = Field(default_factory=list)
    ocr: list[Candidate] = Field(default_factory=list)
    asr: list[Candidate] = Field(default_factory=list)
    object: list[Candidate] = Field(default_factory=list)
    engine_traces: list[EngineTraceInfo] = Field(default_factory=list)

    def get_all_candidates(self) -> list[Candidate]:
        """Flatten candidates from all search engines."""
        return (
            self.visual
            + self.caption_qwen
            + self.caption_caption
            + self.caption_scene
            + self.caption_actions
            + self.caption_relations
            + self.caption_unique_clues
            + self.caption
            + self.ocr
            + self.asr
            + self.object
        )


class ParallelRetrievalRunner:
    """Orchestrates parallel execution of active search engines with asyncio.gather."""

    def __init__(
        self,
        engines: dict[SearchEngineType, RetrievalEngine] | None = None,
        es_index: ElasticsearchIndex | None = None,
        qdrant_index: QdrantIndex | None = None,
        http_client: httpx.AsyncClient | None = None,
    ):
        self._uses_default_live_engines = engines is None
        self._es_index = es_index
        self._qdrant_index = qdrant_index
        self._http_client = http_client
        if engines is not None:
            self.engines = engines
        else:
            # Engine implementations retain request telemetry in `_last_trace`
            # (and CaptionEngine also has `_pool_traces`).  Do not share those
            # mutable objects between concurrent HTTP requests. DB/HTTP clients
            # themselves remain shared and pooled.
            self.engines = self._build_default_engines()

    def _build_default_engines(self) -> dict[SearchEngineType, RetrievalEngine]:
        return {
            SearchEngineType.VISUAL: VisualEngine(
                qdrant_index=self._qdrant_index,
                es_index=self._es_index,
                http_client=self._http_client,
                enrich_qdrant_candidates=self._es_index is None,
            ),
            SearchEngineType.CAPTION: CaptionEngine(
                es_index=self._es_index,
                qdrant_index=self._qdrant_index,
                http_client=self._http_client,
                enrich_qdrant_candidates=self._es_index is None,
            ),
            SearchEngineType.OCR: OCREngine(es_index=self._es_index),
            SearchEngineType.OBJECT: ObjectEngine(es_index=self._es_index),
            SearchEngineType.ASR: ASREngine(),
        }

    async def execute_retrieval(
        self,
        strategy: SearchStrategy,
        search_input: SearchInput,
        top_k: int = 100,
        engine_top_ks: dict[str, int] | None = None,
        engine_timeout: float | None = None,
    ) -> RetrievalTrace:
        """Run all enabled engines in parallel with individual timeouts and error isolation."""
        resolved_engine_timeout = (
            engine_timeout or settings.RETRIEVAL_ENGINE_TIMEOUT_SECONDS
        )
        # Fresh engines make per-request telemetry concurrency-safe, while
        # retaining the shared Qdrant/Elasticsearch/HTTP connection pools.
        engines = (
            self._build_default_engines()
            if self._uses_default_live_engines
            else self.engines
        )
        active_tasks = []
        active_engine_types: list[SearchEngineType] = []
        active_engines: list[RetrievalEngine] = []

        for source_type, engine in engines.items():
            # Full mode includes every source backed by live data. ASR has no
            # live index yet, so it is deliberately excluded.
            is_enabled = (
                source_type != SearchEngineType.ASR
                if settings.FULL_RETRIEVAL_ENABLED and self._uses_default_live_engines
                else getattr(strategy, source_type.value, False)
            )
            if is_enabled:
                active_engine_types.append(source_type)
                active_engines.append(engine)
                # Wrap search call in asyncio.wait_for for strict per-engine timeout
                source_top_k = (engine_top_ks or {}).get(source_type.value, top_k)
                task = asyncio.wait_for(
                    engine.search(search_input, top_k=source_top_k),
                    timeout=resolved_engine_timeout,
                )
                active_tasks.append(task)

        if not active_tasks:
            logger.warning("No search engines enabled in SearchStrategy!")
            return RetrievalTrace()

        logger.info(
            f"Executing parallel retrieval across {len(active_tasks)} engines: {[e.value for e in active_engine_types]}"
        )

        results = await asyncio.gather(*active_tasks, return_exceptions=True)

        trace_dict: dict[str, list[Candidate]] = {
            "visual": [],
            "caption_qwen": [],
            "caption_caption": [],
            "caption_scene": [],
            "caption_actions": [],
            "caption_relations": [],
            "caption_unique_clues": [],
            "caption": [],
            "ocr": [],
            "asr": [],
            "object": [],
        }

        engine_traces: list[EngineTraceInfo] = []

        for source_type, engine, result in zip(
            active_engine_types, active_engines, results
        ):
            if isinstance(result, Exception):
                reason = (
                    f"Engine timed out after {resolved_engine_timeout:.1f}s"
                    if isinstance(result, TimeoutError)
                    else str(result) or result.__class__.__name__
                )
                logger.error(
                    f"Engine [{source_type.value}] encountered exception during parallel gather: {reason}"
                )
                trace_dict[source_type.value] = []
                engine_traces.append(
                    EngineTraceInfo(
                        engine=source_type.value,
                        retrieval_mode="error",
                        fallback_reason=reason,
                        engine_latency_ms=resolved_engine_timeout * 1000
                        if isinstance(result, TimeoutError)
                        else 0.0,
                        result_count=0,
                    )
                )
            elif isinstance(result, list):
                if source_type == SearchEngineType.CAPTION:
                    for candidate in result:
                        pool = candidate.metadata.get("fusion_pool")
                        if pool in trace_dict:
                            trace_dict[pool].append(candidate)
                        else:
                            # Backward compatibility for injected/custom
                            # caption engines which do not expose a pool.
                            trace_dict["caption"].append(candidate)
                else:
                    trace_dict[source_type.value] = result
                pool_traces = getattr(engine, "_pool_traces", None)
                if pool_traces:
                    engine_traces.extend(pool_traces)
                elif engine._last_trace:
                    engine_traces.append(engine._last_trace)
            else:
                trace_dict[source_type.value] = []

        # Attach the query-policy decision once, after all engine-specific
        # telemetry has been collected. This makes Debug Drawer evidence
        # unambiguous without duplicating policy in every engine.
        for engine_trace in engine_traces:
            engine_trace.query_mode = search_input.query_mode
            engine_trace.query_understanding_fallback = (
                search_input.query_understanding_fallback
            )
            engine_trace.query_understanding_fallback_reason = (
                search_input.query_understanding_fallback_reason
            )

        return RetrievalTrace(**trace_dict, engine_traces=engine_traces)

    async def enrich_qdrant_candidates(
        self, candidates: list[Candidate]
    ) -> EngineTraceInfo | None:
        """Enrich selected Qdrant candidates with one deduplicated ES `_mget`."""
        if not settings.is_es_configured or self._es_index is None:
            return None

        point_ids = list(
            dict.fromkeys(
                str(candidate.metadata["point_id"])
                for candidate in candidates
                if candidate.metadata.get("point_id")
            )
        )
        if not point_ids:
            return None

        started_at = time.perf_counter()
        index_name = getattr(self._es_index, "index_name", "extracts")
        try:
            extracts = await self._es_index.mget_extracts(point_ids)
            for candidate in candidates:
                point_id = candidate.metadata.get("point_id")
                extract = extracts.get(str(point_id)) if point_id else None
                if not extract:
                    continue
                for field_name in ("caption", "object", "ocr"):
                    if extract.get(field_name) is not None:
                        candidate.metadata[field_name] = extract[field_name]
            return EngineTraceInfo(
                engine="es_enrichment",
                retrieval_mode="live",
                engine_latency_ms=(time.perf_counter() - started_at) * 1000,
                result_count=len(extracts),
                database=f"es:{index_name}[_mget]",
                query_used=f"{len(point_ids)} selected Qdrant candidates",
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cross-DB batch enrichment failed: %s", exc)
            return EngineTraceInfo(
                engine="es_enrichment",
                retrieval_mode="error",
                fallback_reason=str(exc),
                engine_latency_ms=(time.perf_counter() - started_at) * 1000,
                result_count=0,
                database=f"es:{index_name}[_mget]",
            )
