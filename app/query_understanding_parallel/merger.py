from __future__ import annotations

from app.domain.enums import TaskType
from app.domain.query import EventQuery, Language, ParsedQuery, SearchStrategy
from app.query_understanding_parallel.schemas import (
    BranchResult,
    EmbeddingRewrite,
    ESQueryPlan,
    EventESPlan,
    EventSegment,
)

FIELD_MAPPING = {
    "caption.caption": "caption_caption_queries",
    "caption.scene": "caption_scene_queries",
    "caption.actions": "caption_actions",
    "caption.relations": "caption_relations",
    "caption.unique_clues": "caption_unique_clues",
    "ocr.ocr_concat": "ocr_queries",
    "object.objects_list": "object_queries",
}

CAPTION_FIELDS = {
    "caption.caption",
    "caption.scene",
    "caption.actions",
    "caption.relations",
    "caption.unique_clues",
}


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value.strip() for value in values if value.strip()))


def build_event_query(
    segment: EventSegment,
    siglip: BranchResult,
    qwen: BranchResult,
    es: BranchResult,
) -> EventQuery:
    siglip_value = siglip.value if isinstance(siglip.value, EmbeddingRewrite) else None
    qwen_value = qwen.value if isinstance(qwen.value, EmbeddingRewrite) else None
    es_value = es.value if isinstance(es.value, (ESQueryPlan, EventESPlan)) else None
    field_values: dict[str, list[str]] = {
        target: [] for target in FIELD_MAPPING.values()
    }
    if es_value:
        clauses = list(es_value.fields)
        # Backward compatibility for responses produced with the former full
        # ESQueryPlan schema. Providers could follow the KIS instruction and
        # place the event fields under event_queries instead of at top level.
        if isinstance(es_value, ESQueryPlan):
            matching_plan = next(
                (
                    plan
                    for plan in es_value.event_queries
                    if plan.event_id == segment.event_id
                ),
                None,
            )
            if matching_plan is None and len(es_value.event_queries) == 1:
                matching_plan = es_value.event_queries[0]
            if matching_plan is not None:
                clauses.extend(matching_plan.fields)
        for clause in clauses:
            field_values[FIELD_MAPPING[clause.field]].extend(clause.values)
    for target, values in field_values.items():
        field_values[target] = _unique(values)
    if len(field_values["caption_caption_queries"]) > 1:
        field_values["caption_caption_queries"] = [
            " ".join(field_values["caption_caption_queries"])
        ]
    return EventQuery(
        event_id=segment.event_id,
        order=segment.order,
        raw_event=segment.raw_event,
        siglip_query=siglip_value.query if siglip_value else segment.raw_event,
        qwen_query=qwen_value.query if qwen_value else segment.raw_event,
        is_anchor=segment.is_anchor,
        **field_values,
    )


class ParallelQueryMerger:
    @staticmethod
    def merge(
        *,
        raw_query: str,
        language: Language,
        task_type_override: TaskType | None,
        siglip: BranchResult,
        qwen: BranchResult,
        es: BranchResult,
        provider_model: str,
    ) -> ParsedQuery:
        siglip_value = (
            siglip.value if isinstance(siglip.value, EmbeddingRewrite) else None
        )
        qwen_value = qwen.value if isinstance(qwen.value, EmbeddingRewrite) else None
        es_value = es.value if isinstance(es.value, ESQueryPlan) else None

        field_values: dict[str, list[str]] = {
            target: [] for target in FIELD_MAPPING.values()
        }
        emitted_fields: set[str] = set()
        if es_value is not None:
            for clause in es_value.fields:
                emitted_fields.add(clause.field)
                target = FIELD_MAPPING[clause.field]
                field_values[target].extend(clause.values)
        for target, values in field_values.items():
            field_values[target] = _unique(values)

        # caption.caption is one complete document field. If the model emits
        # duplicates, retain one deterministic complete query.
        if len(field_values["caption_caption_queries"]) > 1:
            field_values["caption_caption_queries"] = [
                " ".join(field_values["caption_caption_queries"])
            ]

        successful_branches = [
            name
            for name, result in (("siglip", siglip), ("qwen", qwen), ("es", es))
            if result.metric.status == "success"
        ]
        failures = [
            f"{name}: {result.metric.error}"
            for name, result in (("siglip", siglip), ("qwen", qwen), ("es", es))
            if result.metric.status == "error" and result.metric.error
        ]

        siglip_query = (
            siglip_value.query
            if siglip_value
            else qwen_value.query
            if qwen_value
            else raw_query
        )
        qwen_query = (
            qwen_value.query
            if qwen_value
            else siglip_value.query
            if siglip_value
            else raw_query
        )
        task_type = task_type_override or (
            es_value.task_type if es_value else TaskType.KIS
        )
        question = es_value.question if es_value and task_type == TaskType.QA else None
        events = es_value.events if es_value and task_type == TaskType.TRAKE else []

        event_queries: list[EventQuery] = []
        if es_value and task_type == TaskType.KIS:
            plans = sorted(es_value.event_queries[:3], key=lambda item: item.order)
            anchor_seen = False
            for order, plan in enumerate(plans):
                event_fields: dict[str, list[str]] = {
                    target: [] for target in FIELD_MAPPING.values()
                }
                for clause in plan.fields:
                    emitted_fields.add(clause.field)
                    event_fields[FIELD_MAPPING[clause.field]].extend(clause.values)
                for target, values in event_fields.items():
                    event_fields[target] = _unique(values)
                if len(event_fields["caption_caption_queries"]) > 1:
                    event_fields["caption_caption_queries"] = [
                        " ".join(event_fields["caption_caption_queries"])
                    ]
                is_anchor = plan.is_anchor and not anchor_seen
                anchor_seen = anchor_seen or is_anchor
                event_queries.append(
                    EventQuery(
                        event_id=plan.event_id,
                        order=order,
                        raw_event=plan.raw_event,
                        siglip_query=plan.siglip_query,
                        qwen_query=plan.qwen_query,
                        is_anchor=is_anchor,
                        **event_fields,
                    )
                )
            if event_queries and not anchor_seen:
                event_queries[-1].is_anchor = True

        strategy = SearchStrategy(
            visual=bool(siglip_query),
            caption=bool(qwen_query) or bool(emitted_fields & CAPTION_FIELDS),
            ocr="ocr.ocr_concat" in emitted_fields,
            object="object.objects_list" in emitted_fields,
            asr=bool(es_value and "asr" in es_value.requested_modalities),
        )
        metrics = {
            name: result.metric.model_dump()
            for name, result in (("siglip", siglip), ("qwen", qwen), ("es", es))
        }

        return ParsedQuery(
            raw_query=raw_query,
            language=language,
            task_type=task_type,
            retrieval_query=qwen_query,
            siglip_embedding_query=siglip_query,
            qwen_embedding_query=qwen_query,
            question=question,
            events=events,
            event_queries=event_queries,
            search_strategy=strategy,
            need_external_image=bool(es_value and es_value.need_external_image),
            confidence=es_value.confidence if es_value else 0.5,
            understanding_source="llm" if successful_branches else "raw_fallback",
            understanding_model=provider_model if successful_branches else None,
            understanding_fallback_reason="; ".join(failures) or None,
            understanding_branch_metrics=metrics,
            **field_values,
        )
