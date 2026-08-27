import asyncio
import time
from typing import Any, ClassVar

import httpx

from app.core.config import settings
from app.core.logging import logger
from app.domain.candidate import Candidate, create_candidate
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.base import EngineTraceInfo, RetrievalEngine
from app.retrieval.caption.encoder import (
    CaptionTextEncoder,
    FakeCaptionEncoder,
    RemoteCaptionEncoder,
)
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.mock.engine import MockCaptionEngine
from app.retrieval.visual.qdrant_index import QdrantIndex


class CaptionEngine(RetrievalEngine):
    """Caption search engine supporting BM25 sparse text retrieval, Qwen dense vector retrieval, or hybrid."""

    engine_type = SearchEngineType.CAPTION

    # Every searchable ES field receives its own independent candidate pool.
    # Do not put `^boost` suffixes here: each stream calls Elasticsearch
    # `match` on exactly one field, where that suffix becomes a literal,
    # unmapped field name and silently returns zero hits. Pool weighting is
    # handled later by global RRF.
    ES_STREAM_FIELDS: ClassVar[dict[str, list[str]]] = {
        "caption_caption": ["caption.caption"],
        "caption_scene": ["caption.scene"],
        "caption_actions": ["caption.actions"],
        "caption_relations": ["caption.relations"],
        "caption_unique_clues": ["caption.unique_clues"],
    }

    def __init__(
        self,
        es_index: ElasticsearchIndex | None = None,
        qdrant_index: QdrantIndex | None = None,
        encoder: CaptionTextEncoder | None = None,
        http_client: httpx.AsyncClient | None = None,
        enrich_qdrant_candidates: bool = True,
    ):
        self.es_index = es_index or ElasticsearchIndex()
        self.qdrant_index = qdrant_index or QdrantIndex()
        self.enrich_qdrant_candidates = enrich_qdrant_candidates

        if encoder is not None:
            self.encoder = encoder
        elif settings.CAPTION_FAKE_ENABLED:
            self.encoder = FakeCaptionEncoder()
        else:
            self.encoder = RemoteCaptionEncoder(http_client=http_client)

        self.mock_fallback = MockCaptionEngine()
        self._pool_traces: list[EngineTraceInfo] = []

    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        self._pool_traces = []
        dense_search_text = (
            (query.semantic_queries[0] if query.semantic_queries else "")
            or (query.retrieval_query if query.query_mode == "raw" else "")
        )
        search_text = (
            dense_search_text
            or (query.keywords[0] if query.keywords else "")
            or query.retrieval_query
        )

        index_name = getattr(self.es_index, "index_name", "extracts")
        collection_name = getattr(self.qdrant_index, "collection_name", "embeddings")
        # Video-scoped retrieval passes the video_id via metadata_filter.
        vid_filter = (
            query.metadata_filter.get("video_id")
            if query.metadata_filter
            else None
        )

        if not search_text:
            logger.warning(
                "CaptionEngine search text is empty, returning no candidates"
            )
            self._last_trace = EngineTraceInfo(
                engine=self.engine_type.value,
                retrieval_mode="empty_result",
                query_used="",
            )
            return []

        dense_candidates: list[Candidate] = []
        sparse_candidates: list[Candidate] = []
        sparse_pools: list[list[Candidate]] = []
        fallback_reason: str | None = None
        db_names: list[str] = []

        # Start independent ES field searches immediately. These run in parallel
        # with Qwen encoding/Qdrant caption retrieval below.
        async def timed_es_search(
            query_text: str, fields: list[str]
        ) -> tuple[list[dict], float, Exception | None]:
            started_at = time.perf_counter()
            try:
                matches = await self.es_index.search_text(
                    query_text=query_text, fields=fields, top_k=top_k,
                    video_id=vid_filter,
                )
                return matches, (time.perf_counter() - started_at) * 1000, None
            except Exception as exc:  # noqa: BLE001
                return [], (time.perf_counter() - started_at) * 1000, exc

        # Production ES uses `_msearch`: field pools remain independent for
        # RRF but share one HTTP round-trip. Mocks retain the old per-call path
        # so focused engine tests can stay small.
        # `AsyncMock(spec=ElasticsearchIndex)` reports `isinstance(...,
        # ElasticsearchIndex) == True`; only the concrete production wrapper
        # supports a real `_msearch` response here.
        use_msearch = (
            settings.ES_MSEARCH_ENABLED and type(self.es_index) is ElasticsearchIndex
        )
        sparse_specs: list[tuple[str, str]] = []
        sparse_tasks: list[
            tuple[str, str, asyncio.Task[tuple[list[dict], float, Exception | None]]]
        ] = []
        if settings.is_es_configured:
            db_names.append(f"es:{index_name}")
            stream_queries = {
                "caption_caption": query.caption_caption_queries
                or ([search_text] if query.query_mode == "raw" else []),
                "caption_scene": query.caption_scene_queries
                or ([search_text] if query.query_mode == "raw" else []),
                "caption_actions": query.caption_actions
                or ([search_text] if query.query_mode == "raw" else []),
                "caption_relations": query.caption_relations
                or ([search_text] if query.query_mode == "raw" else []),
                "caption_unique_clues": query.caption_unique_clues
                or ([search_text] if query.query_mode == "raw" else []),
            }
            for stream, query_texts in stream_queries.items():
                for query_text in query_texts:
                    if not query_text.strip():
                        continue
                    if use_msearch:
                        sparse_specs.append((stream, query_text))
                    else:
                        sparse_tasks.append(
                            (
                                stream,
                                query_text,
                                asyncio.create_task(
                                    timed_es_search(
                                        query_text, self.ES_STREAM_FIELDS[stream]
                                    )
                                ),
                            )
                        )
                if not query_texts:
                    # Keep every planned field visible in Debug Drawer; an
                    # absent LLM extraction must not look like a silent bug.
                    self._pool_traces.append(
                        EngineTraceInfo(
                            engine=stream,
                            retrieval_mode="disabled",
                            fallback_reason="No field-specific query extracted by Query Understanding",
                            database=f"es:{index_name}",
                        )
                    )

        # Start the one `_msearch` request before dense Qwen retrieval.  It
        # must overlap embed → Qdrant rather than accidentally turning the
        # caption engine into a sequential waterfall.
        msearch_task: asyncio.Task[list[dict]] | None = None
        msearch_started_at: float | None = None
        if use_msearch and sparse_specs:
            msearch_started_at = time.perf_counter()
            msearch_task = asyncio.create_task(
                self.es_index.msearch_text(
                    [
                        (query_text, self.ES_STREAM_FIELDS[stream], top_k)
                        for stream, query_text in sparse_specs
                    ],
                    video_id=vid_filter,
                )
            )

        # 1. Dense Vector Retrieval on Qdrant (using="caption", Qwen 1024d)
        if settings.is_caption_vector_configured and dense_search_text:
            dense_started_at = time.perf_counter()
            try:
                db_names.append(f"qdrant:{collection_name}[caption]")
                logger.debug(
                    f"CaptionEngine executing dense vector search for: {dense_search_text}"
                )
                query_vec = await self.encoder.encode_text(dense_search_text)
                matches = await self.qdrant_index.search(
                    query_vec,
                    top_k=top_k,
                    using_vector="caption",
                    video_id=vid_filter,
                )
                raw_emb_mode = getattr(self.encoder, "embedding_mode", "remote")
                embedding_mode = (
                    raw_emb_mode if isinstance(raw_emb_mode, str) else "remote"
                )

                if matches:
                    # Cross-DB enrichment via Elasticsearch _mget
                    if (
                        self.enrich_qdrant_candidates
                        and settings.is_es_configured
                        and self.es_index
                    ):
                        doc_ids = [m["point_id"] for m in matches if m.get("point_id")]
                        if doc_ids:
                            try:
                                extracted_map = await self.es_index.mget_extracts(
                                    doc_ids
                                )
                                for m in matches:
                                    pid = m.get("point_id")
                                    if pid and pid in extracted_map:
                                        ext = extracted_map[pid]
                                        if ext.get("caption"):
                                            m["caption"] = ext["caption"]
                                        if ext.get("object"):
                                            m["object"] = ext["object"]
                                        if ext.get("ocr"):
                                            m["ocr"] = ext["ocr"]
                            except Exception as me:  # noqa: BLE001 - optional enrichment
                                logger.warning(
                                    f"CaptionEngine cross-DB mget failed: {me}"
                                )

                    for m in matches:
                        m["is_fallback"] = False
                        m["retrieval_backend"] = "qdrant_caption"
                        m["fusion_pool"] = "caption_qwen"
                        m["embedding_model"] = settings.CAPTION_EMBED_MODEL
                        m["embedding_mode"] = embedding_mode
                        cand = create_candidate(
                            video_id=m["video_id"],
                            frame_id=m["frame_id"],
                            source=self.engine_type,
                            score=m.get("score", 0.0),
                            rank=m.get("rank", 1),
                            keyframe_id=m.get("keyframe_id"),
                            timestamp=m.get("timestamp"),
                            image_path=m.get("image_path"),
                            metadata=m,
                        )
                        dense_candidates.append(cand)
                    logger.info(
                        f"CaptionEngine retrieved {len(dense_candidates)} dense candidates from Qdrant"
                    )
                self._pool_traces.append(
                    EngineTraceInfo(
                        engine="caption_qwen",
                        retrieval_mode="live" if dense_candidates else "empty_result",
                        engine_latency_ms=(time.perf_counter() - dense_started_at)
                        * 1000,
                        result_count=len(dense_candidates),
                        database=f"qdrant:{collection_name}[caption]",
                        query_used=dense_search_text,
                        embedding_mode=embedding_mode,
                    )
                )
            except Exception as e:  # noqa: BLE001 - external service fallback boundary
                logger.warning(f"CaptionEngine dense vector query failed ({e})")
                fallback_reason = f"Qdrant caption vector error: {e}"
                self._pool_traces.append(
                    EngineTraceInfo(
                        engine="caption_qwen",
                        retrieval_mode="error",
                        fallback_reason=fallback_reason,
                        engine_latency_ms=(time.perf_counter() - dense_started_at)
                        * 1000,
                        database=f"qdrant:{collection_name}[caption]",
                        query_used=dense_search_text,
                    )
                )
        else:
            self._pool_traces.append(
                EngineTraceInfo(
                    engine="caption_qwen",
                    retrieval_mode="disabled",
                    fallback_reason=(
                        "No Qwen embedding query extracted by Query Understanding"
                        if settings.is_caption_vector_configured and not dense_search_text
                        else "Caption vector retrieval is disabled or encoder is unconfigured"
                    ),
                    database=f"qdrant:{collection_name}[caption]",
                    query_used=dense_search_text or None,
                )
            )

        # 2. Sparse ES retrieval per caption field. Every field pool keeps an
        # independent rank and is fused below with Qwen dense candidates.
        if sparse_tasks or sparse_specs:
            try:
                stream_results: list[
                    tuple[str, str, list[dict[str, Any]], float, Exception | None]
                ]
                if use_msearch:
                    assert msearch_task is not None and msearch_started_at is not None
                    msearch_results = await msearch_task
                    elapsed_ms = (time.perf_counter() - msearch_started_at) * 1000
                    stream_results = [
                        (
                            stream,
                            query_text,
                            item.get("hits", []),
                            elapsed_ms,
                            RuntimeError(str(item["error"]))
                            if item.get("error")
                            else None,
                        )
                        for (stream, query_text), item in zip(
                            sparse_specs, msearch_results
                        )
                    ]
                else:
                    task_results = await asyncio.gather(
                        *(task_info[2] for task_info in sparse_tasks)
                    )
                    stream_results = [
                        (stream, query_text, matches, elapsed_ms, error)
                        for (stream, query_text, _), (
                            matches,
                            elapsed_ms,
                            error,
                        ) in zip(sparse_tasks, task_results)
                    ]
                stream_candidate_maps: dict[str, dict[tuple[str, int], Candidate]] = {}
                stream_timings: dict[str, list[float]] = {}
                stream_queries_used: dict[str, list[str]] = {}
                for stream, stream_query, matches, elapsed_ms, error in stream_results:
                    pool_name = stream
                    stream_timings.setdefault(pool_name, []).append(elapsed_ms)
                    stream_queries_used.setdefault(pool_name, []).append(stream_query)
                    if error is not None:
                        logger.warning(
                            f"CaptionEngine ES {stream} query failed ({error})"
                        )
                        fallback_reason = (
                            fallback_reason or f"ES {stream} query error: {error}"
                        )
                        self._pool_traces.append(
                            EngineTraceInfo(
                                engine=pool_name,
                                retrieval_mode="error",
                                fallback_reason=str(error),
                                engine_latency_ms=stream_timings[pool_name][-1],
                                database=f"es:{index_name}",
                                query_used=stream_query,
                            )
                        )
                        continue
                    stream_candidates: list[Candidate] = []
                    for m in matches:
                        m["is_fallback"] = False
                        m["retrieval_backend"] = f"es_{stream}"
                        m["fusion_pool"] = pool_name
                        cand = create_candidate(
                            video_id=m["video_id"],
                            frame_id=m["frame_id"],
                            source=self.engine_type,
                            score=m.get("score", 0.0),
                            rank=m.get("rank", 1),
                            keyframe_id=m.get("keyframe_id"),
                            timestamp=m.get("timestamp"),
                            image_path=m.get("image_path"),
                            metadata=m,
                        )
                        stream_candidates.append(cand)
                    candidate_map = stream_candidate_maps.setdefault(pool_name, {})
                    for candidate in stream_candidates:
                        key = (candidate.video_id, candidate.frame_id)
                        previous = candidate_map.get(key)
                        if (
                            previous is None
                            or candidate.rank < previous.rank
                            or candidate.score > previous.score
                        ):
                            candidate_map[key] = candidate

                for pool_name, candidate_map in stream_candidate_maps.items():
                    candidates = list(candidate_map.values())
                    if candidates:
                        sparse_pools.append(candidates)
                        sparse_candidates.extend(candidates)
                    logger.info(
                        f"CaptionEngine retrieved {len(candidates)} {pool_name} candidates from ES"
                    )
                    self._pool_traces.append(
                        EngineTraceInfo(
                            engine=pool_name,
                            retrieval_mode="live" if candidates else "empty_result",
                            engine_latency_ms=max(stream_timings[pool_name]),
                            result_count=len(candidates),
                            database=f"es:{index_name}",
                            query_used=" | ".join(stream_queries_used[pool_name]),
                        )
                    )
                if not sparse_candidates and not dense_candidates:
                    fallback_reason = fallback_reason or "ES returned 0 hits"
            except Exception as e:  # noqa: BLE001 - external service fallback boundary
                logger.warning(f"CaptionEngine ES query failed ({e})")
                fallback_reason = fallback_reason or f"ES query error: {e}"

        # 3. Do not fuse here. Preserve every pool and its local rank so the
        # system has exactly one global RRF across visual/Qwen/ES/OCR/object.
        pooled_candidates = dense_candidates + sparse_candidates
        if pooled_candidates:
            raw_emb_mode = getattr(self.encoder, "embedding_mode", "remote")
            self._last_trace = EngineTraceInfo(
                engine=self.engine_type.value,
                retrieval_mode="live",
                database="+".join(db_names),
                query_used=search_text,
                embedding_mode=raw_emb_mode
                if isinstance(raw_emb_mode, str)
                else "remote",
            )
            return pooled_candidates

        # 4. Fallback or Empty Result
        if settings.ENGINE_FALLBACK_TO_MOCK:
            logger.info("CaptionEngine falling back to MockCaptionEngine")
            mock_results = await self.mock_fallback.search(query, top_k)
            for c in mock_results:
                c.metadata["is_fallback"] = True
            self._last_trace = EngineTraceInfo(
                engine=self.engine_type.value,
                retrieval_mode="fallback",
                fallback_reason=fallback_reason or "DB not configured",
                database="mock",
                query_used=search_text,
            )
            return mock_results

        self._last_trace = EngineTraceInfo(
            engine=self.engine_type.value,
            retrieval_mode="empty_result"
            if fallback_reason in ("ES returned 0 hits", None)
            else "error",
            fallback_reason=fallback_reason,
            database="+".join(db_names) if db_names else "none",
            query_used=search_text,
        )
        return []
