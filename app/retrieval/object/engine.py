import asyncio
from typing import ClassVar

from app.core.config import settings
from app.core.logging import logger
from app.domain.candidate import Candidate, create_candidate
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.base import EngineTraceInfo, RetrievalEngine
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.mock.engine import MockObjectEngine


class ObjectEngine(RetrievalEngine):
    """Retrieve complete English object labels from ES keyword field."""

    engine_type = SearchEngineType.OBJECT
    ES_SEARCH_FIELDS: ClassVar[list[str]] = ["object.objects_list"]

    def __init__(self, es_index: ElasticsearchIndex | None = None):
        self.es_index = es_index or ElasticsearchIndex()
        self.mock_fallback = MockObjectEngine()

    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        # Each English canonical label is queried independently. Do not
        # tokenize phrases such as "grape basket": this is a keyword array.
        terms = list(
            dict.fromkeys(
                value.casefold().strip()
                for value in query.object_queries
                if value.strip()
            )
        )
        index_name = getattr(self.es_index, "index_name", "extracts")
        db_name = f"es:{index_name}"

        if not terms:
            self._last_trace = EngineTraceInfo(
                engine=self.engine_type.value,
                retrieval_mode="disabled",
                fallback_reason="No object_queries extracted by Query Understanding",
                database=db_name,
            )
            return []

        query_str = " | ".join(terms)
        fallback_reason: str | None = None
        # Video-scoped retrieval passes the video_id via metadata_filter.
        vid_filter = (
            query.metadata_filter.get("video_id")
            if query.metadata_filter
            else None
        )
        if settings.is_es_configured:
            try:
                results = await asyncio.gather(
                    *(
                        self.es_index.search_terms(
                            terms=[term],
                            field="object.objects_list",
                            top_k=top_k,
                            video_id=vid_filter,
                        )
                        for term in terms
                    ),
                    return_exceptions=True,
                )
                candidates_by_key: dict[tuple[str, int], Candidate] = {}
                errors: list[str] = []
                for term, matches in zip(terms, results):
                    if isinstance(matches, BaseException):
                        errors.append(f"{term}: {matches}")
                        continue
                    for match in matches:
                        match["is_fallback"] = False
                        match["fusion_pool"] = "object"
                        candidate = create_candidate(
                            video_id=match["video_id"],
                            frame_id=match["frame_id"],
                            source=self.engine_type,
                            score=match.get("score", 0.0),
                            rank=match.get("rank", 1),
                            keyframe_id=match.get("keyframe_id"),
                            timestamp=match.get("timestamp"),
                            image_path=match.get("image_path"),
                            metadata=match,
                        )
                        key = (candidate.video_id, candidate.frame_id)
                        current = candidates_by_key.get(key)
                        if (
                            current is None
                            or candidate.rank < current.rank
                            or candidate.score > current.score
                        ):
                            candidates_by_key[key] = candidate

                # Multiple exact-label queries can each return top_k results.
                # Keep one bounded object pool before global RRF so an object
                # heavy query cannot dominate latency or candidate volume.
                candidates = sorted(
                    candidates_by_key.values(),
                    key=lambda candidate: (candidate.rank, -candidate.score),
                )[:top_k]
                if candidates:
                    self._last_trace = EngineTraceInfo(
                        engine=self.engine_type.value,
                        retrieval_mode="live",
                        database=db_name,
                        query_used=query_str,
                        result_count=len(candidates),
                    )
                    return candidates
                fallback_reason = "; ".join(errors) or "ES returned 0 hits"
            except Exception as exc:  # noqa: BLE001
                logger.warning("ObjectEngine ES query failed: %s", exc)
                fallback_reason = f"ES query error: {exc}"

        if settings.ENGINE_FALLBACK_TO_MOCK:
            fallback_results = await self.mock_fallback.search(query, top_k)
            for candidate in fallback_results:
                candidate.metadata["is_fallback"] = True
            self._last_trace = EngineTraceInfo(
                engine=self.engine_type.value,
                retrieval_mode="fallback",
                fallback_reason=fallback_reason or "ES not configured",
                database="mock",
                query_used=query_str,
            )
            return fallback_results

        self._last_trace = EngineTraceInfo(
            engine=self.engine_type.value,
            retrieval_mode="empty_result"
            if fallback_reason == "ES returned 0 hits"
            else "error",
            fallback_reason=fallback_reason,
            database=db_name,
            query_used=query_str,
        )
        return []
