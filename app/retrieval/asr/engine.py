from __future__ import annotations

from app.core.config import settings
from app.core.logging import logger
from app.domain.candidate import Candidate, create_candidate
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.base import EngineTraceInfo, RetrievalEngine
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.mock.engine import MockASREngine


class ASREngine(RetrievalEngine):
    """Search ASR chunks and map them onto real indexed keyframes."""

    engine_type = SearchEngineType.ASR

    def __init__(self, es_index: ElasticsearchIndex | None = None):
        self.es_index = es_index or ElasticsearchIndex()
        self.mock_fallback = MockASREngine()

    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        search_text = (
            (query.asr_keywords[0] if query.asr_keywords else "")
            or query.retrieval_query
            or (query.keywords[0] if query.keywords else "")
        ).strip()
        database = f"es:{settings.ASR_ELASTICSEARCH_INDEX}+{self.es_index.index_name}"
        if not search_text:
            self._last_trace = EngineTraceInfo(
                engine=self.engine_type.value,
                retrieval_mode="empty_result",
                database=database,
                query_used="",
            )
            return []

        fallback_reason: str | None = None
        if settings.is_es_configured and settings.ASR_ELASTICSEARCH_INDEX:
            try:
                # Pull extra chunks because several transcript chunks can map
                # to the same nearest keyframe and are deduplicated below.
                chunks = await self.es_index.search_asr_chunks(
                    search_text,
                    top_k=max(top_k * 3, top_k),
                    index_name=settings.ASR_ELASTICSEARCH_INDEX,
                )
                resolved = await self.es_index.resolve_asr_chunks_to_keyframes(chunks)
                candidates: list[Candidate] = []
                seen: set[tuple[str, int]] = set()
                max_score = max(
                    (float(chunk.get("asr_score") or 0.0) for chunk, _ in resolved),
                    default=1.0,
                ) or 1.0
                for chunk, keyframe in resolved:
                    video_id = str(keyframe.get("video_id") or chunk["video_id"])
                    frame_id = int(keyframe["frame_id"])
                    identity = (video_id, frame_id)
                    if identity in seen:
                        continue
                    seen.add(identity)

                    raw_score = float(chunk.get("asr_score") or 0.0)
                    score = raw_score / max_score
                    keyframe_index = keyframe.get("keyframe_index")
                    metadata = {
                        **keyframe,
                        "is_fallback": False,
                        "retrieval_backend": "es_asr",
                        "asr_score": raw_score,
                        "asr": {
                            "point_id": chunk.get("asr_point_id") or chunk.get("point_id"),
                            "text": chunk.get("text"),
                            "chunk_index": chunk.get("chunk_index"),
                            "segment_indices": chunk.get("segment_indices"),
                            "start_ms": chunk.get("start_ms"),
                            "end_ms": chunk.get("end_ms"),
                        },
                    }
                    candidates.append(create_candidate(
                        video_id=video_id,
                        frame_id=frame_id,
                        source=self.engine_type,
                        score=score,
                        rank=len(candidates) + 1,
                        keyframe_id=keyframe.get("full_keyframe_id"),
                        timestamp=keyframe.get("pts_time"),
                        image_path=keyframe.get("relative_keyframe_path"),
                        metadata={
                            **metadata,
                            "keyframe_index": keyframe_index,
                            "watch_url": keyframe.get("watch_url") or chunk.get("watch_url"),
                        },
                    ))
                    if len(candidates) >= top_k:
                        break

                self._last_trace = EngineTraceInfo(
                    engine=self.engine_type.value,
                    retrieval_mode="live" if candidates else "empty_result",
                    database=database,
                    query_used=search_text,
                )
                return candidates
            except Exception as exc:  # noqa: BLE001
                fallback_reason = f"ASR Elasticsearch query error: {exc}"
                logger.warning(fallback_reason)

        if settings.ENGINE_FALLBACK_TO_MOCK:
            mock_results = await self.mock_fallback.search(query, top_k)
            for candidate in mock_results:
                candidate.metadata["is_fallback"] = True
            self._last_trace = EngineTraceInfo(
                engine=self.engine_type.value,
                retrieval_mode="fallback",
                fallback_reason=fallback_reason or "ASR Elasticsearch is not configured",
                database="mock",
                query_used=search_text,
            )
            return mock_results

        self._last_trace = EngineTraceInfo(
            engine=self.engine_type.value,
            retrieval_mode="error" if fallback_reason else "disabled",
            fallback_reason=fallback_reason or "ASR Elasticsearch is not configured",
            database=database,
            query_used=search_text,
        )
        return []
