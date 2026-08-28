"""One policy boundary for mapping a user query to retrieval engines."""

from app.core.config import settings
from app.domain.query import EventQuery, ParsedQuery, SearchStrategy
from app.domain.retrieval import SearchInput


def _unique_nonempty(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        normalized = value.strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result


def build_search_input(parsed: ParsedQuery) -> SearchInput:
    """Build the exact input sent to every retrieval pool.

    Raw mode is intentionally broad: it is used only when Query Understanding
    was explicitly disabled or unavailable. Understood mode is selective:
    absent field-specific extractions disable that pool instead of silently
    injecting the whole query and adding BM25 noise.
    """
    raw_query = parsed.raw_query.strip()
    use_understanding = (
        settings.QUERY_UNDERSTANDING_ENABLED
        and parsed.understanding_source not in {"mock", "raw_fallback", "disabled"}
    )
    return _build_search_input(parsed, raw_query, use_understanding)


def build_video_scoped_search_input(
    parsed: ParsedQuery, video_id: str
) -> SearchInput:
    """Build the video-scoped retrieval input restricted to a single video.

    Only three sources are used: SigLIP visual (Qdrant), Qwen caption vector
    (Qdrant), and caption.caption (Elasticsearch). All other caption streams,
    OCR, object, and ASR pools are intentionally left empty.
    """
    raw_query = parsed.raw_query.strip()
    use_understanding = (
        settings.QUERY_UNDERSTANDING_ENABLED
        and parsed.understanding_source not in {"mock", "raw_fallback", "disabled"}
    )
    metadata_filter = {"video_id": video_id}

    if not use_understanding:
        return SearchInput(
            retrieval_query=raw_query,
            query_mode="raw",
            visual_queries=[raw_query],
            semantic_queries=[raw_query],
            keywords=[raw_query],
            caption_caption_queries=[raw_query],
            metadata_filter=metadata_filter,
        )

    retrieval_query = parsed.retrieval_query.strip() or raw_query
    siglip_embedding_query = parsed.siglip_embedding_query.strip() or retrieval_query
    qwen_embedding_query = parsed.qwen_embedding_query.strip()
    caption_caption_queries = _unique_nonempty(parsed.caption_caption_queries)
    return SearchInput(
        retrieval_query=retrieval_query,
        query_mode="understood",
        visual_queries=[siglip_embedding_query],
        semantic_queries=[qwen_embedding_query] if qwen_embedding_query else [],
        keywords=caption_caption_queries,
        caption_caption_queries=caption_caption_queries,
        metadata_filter=metadata_filter,
    )


def build_video_scoped_strategy() -> SearchStrategy:
    """Engines enabled for video-scoped retrieval.

    Only SigLIP visual and the caption engine run; OCR, object, and ASR are
    excluded regardless of the parent query plan.
    """
    return SearchStrategy(visual=True, caption=True, ocr=False, asr=False, object=False)


def build_event_search_input(
    parsed: ParsedQuery, event: EventQuery, video_id: str | None = None
) -> SearchInput:
    """Map one understood KIS event to an isolated retrieval request.

    When ``video_id`` is provided, the search is restricted to that video.
    """
    fallback = event.raw_event.strip() or parsed.raw_query.strip()
    caption_queries = _unique_nonempty(event.caption_caption_queries)
    qwen_query = event.qwen_query.strip()
    metadata_filter = {"video_id": video_id} if video_id else {}
    return SearchInput(
        retrieval_query=qwen_query or fallback,
        query_mode="understood",
        visual_queries=[event.siglip_query.strip() or fallback],
        keywords=caption_queries,
        semantic_queries=[qwen_query] if qwen_query else [],
        caption_caption_queries=caption_queries,
        caption_scene_queries=_unique_nonempty(event.caption_scene_queries),
        caption_actions=_unique_nonempty(event.caption_actions),
        caption_relations=_unique_nonempty(event.caption_relations),
        caption_unique_clues=_unique_nonempty(event.caption_unique_clues),
        ocr_queries=_unique_nonempty(event.ocr_queries),
        object_queries=_unique_nonempty(event.object_queries),
        metadata_filter=metadata_filter,
    )


def _build_search_input(
    parsed: ParsedQuery,
    raw_query: str,
    use_understanding: bool,
) -> SearchInput:
    """Shared builder for the global (non-scoped) retrieval input."""
    if not use_understanding:
        return SearchInput(
            retrieval_query=raw_query,
            query_mode="raw",
            query_understanding_fallback=(
                settings.QUERY_UNDERSTANDING_ENABLED
                and parsed.understanding_source in {"mock", "raw_fallback"}
            ),
            query_understanding_fallback_reason=parsed.understanding_fallback_reason,
            visual_queries=[raw_query],
            keywords=[raw_query],
            ocr_queries=[raw_query],
            # Object labels are keyword phrases. Raw fallback cannot reliably
            # derive them, so do not issue a misleading exact terms query.
            object_queries=[],
            asr_keywords=[raw_query],
            semantic_queries=[raw_query],
            caption_caption_queries=[raw_query],
            caption_scene_queries=[raw_query],
            caption_actions=[raw_query],
            caption_relations=[raw_query],
            caption_unique_clues=[raw_query],
        )

    retrieval_query = parsed.retrieval_query.strip() or raw_query
    siglip_embedding_query = parsed.siglip_embedding_query.strip() or retrieval_query
    qwen_embedding_query = parsed.qwen_embedding_query.strip()
    # ES fields must preserve Vietnamese wording. Parsed action/entity fields
    # are explicitly requested in that language by the QU prompt.
    caption_caption_queries = _unique_nonempty(parsed.caption_caption_queries)
    return SearchInput(
        retrieval_query=retrieval_query,
        query_mode="understood",
        visual_queries=[siglip_embedding_query],
        keywords=caption_caption_queries,
        ocr_queries=_unique_nonempty(parsed.ocr_queries),
        object_queries=_unique_nonempty(parsed.object_queries),
        asr_keywords=[],
        semantic_queries=[qwen_embedding_query] if qwen_embedding_query else [],
        caption_caption_queries=caption_caption_queries,
        caption_scene_queries=_unique_nonempty(parsed.caption_scene_queries),
        caption_actions=_unique_nonempty(parsed.caption_actions),
        caption_relations=_unique_nonempty(parsed.caption_relations),
        caption_unique_clues=_unique_nonempty(parsed.caption_unique_clues),
    )
