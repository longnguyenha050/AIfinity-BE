"""One policy boundary for mapping a user query to retrieval engines."""

from app.core.config import settings
from app.domain.query import ParsedQuery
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
    # ES fields must preserve Vietnamese wording. Parsed action/entity fields
    # are explicitly requested in that language by the QU prompt.
    caption_caption_queries = _unique_nonempty(parsed.caption_caption_queries) or [
        raw_query
    ]
    return SearchInput(
        retrieval_query=retrieval_query,
        query_mode="understood",
        visual_queries=[retrieval_query],
        keywords=caption_caption_queries,
        ocr_queries=_unique_nonempty(parsed.ocr_queries),
        object_queries=_unique_nonempty(parsed.object_queries),
        asr_keywords=[],
        semantic_queries=[retrieval_query],
        caption_caption_queries=caption_caption_queries,
        caption_scene_queries=_unique_nonempty(parsed.caption_scene_queries),
        caption_actions=_unique_nonempty(parsed.caption_actions),
        caption_relations=_unique_nonempty(parsed.caption_relations),
        caption_unique_clues=_unique_nonempty(parsed.caption_unique_clues),
    )
