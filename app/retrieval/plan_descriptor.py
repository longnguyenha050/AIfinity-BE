from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.core.config import settings
from app.domain.enums import SearchEngineType, TaskType
from app.domain.query import (
    ParsedQuery,
    RetrievalPlanDescriptor,
    RetrievalPlanEngine,
    RetrievalPlanField,
)


@dataclass(frozen=True)
class FieldSpec:
    key: str
    label: str
    value_type: Literal["text", "list"]
    engine_id: str | None
    task_types: frozenset[TaskType] | None = None


FIELD_SPECS = (
    FieldSpec("siglip_embedding_query", "siglip_embedding_query", "text", "visual"),
    FieldSpec("qwen_embedding_query", "qwen_embedding_query", "text", "caption"),
    FieldSpec("caption_caption_queries", "caption.caption", "list", "caption"),
    FieldSpec("caption_scene_queries", "caption.scene", "list", "caption"),
    FieldSpec("caption_actions", "caption.actions", "list", "caption"),
    FieldSpec("caption_relations", "caption.relations", "list", "caption"),
    FieldSpec("caption_unique_clues", "caption.unique_clues", "list", "caption"),
    FieldSpec("ocr_queries", "ocr.ocr_concat", "list", "ocr"),
    FieldSpec("object_queries", "object.objects_list", "list", "object"),
    FieldSpec("question", "question", "text", None, frozenset({TaskType.QA})),
    FieldSpec("events", "events", "list", None, frozenset({TaskType.TRAKE})),
)


def _has_value(parsed: ParsedQuery, key: str) -> bool:
    value = getattr(parsed, key, None)
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(isinstance(item, str) and item.strip() for item in value)
    return value is not None


def _has_event_value(parsed: ParsedQuery, key: str) -> bool:
    return any(
        isinstance(value, list)
        and any(isinstance(item, str) and item.strip() for item in value)
        for event in parsed.event_queries
        for value in [getattr(event, key, None)]
    )


def _field_descriptor(spec: FieldSpec) -> RetrievalPlanField:
    return RetrievalPlanField(
        key=spec.key,
        label=spec.label,
        value_type=spec.value_type,
        engine_id=spec.engine_id,
        task_types=list(spec.task_types or ()),
    )


def _channels(parsed: ParsedQuery, engine_id: str) -> list[str]:
    if engine_id == "visual":
        return ["siglip"] if _has_value(parsed, "siglip_embedding_query") else []
    if engine_id == "caption":
        channels: list[str] = []
        if settings.is_caption_vector_configured and _has_value(parsed, "qwen_embedding_query"):
            channels.append("caption_qwen")
        for field, channel in (
            ("caption_caption_queries", "caption_caption"),
            ("caption_scene_queries", "caption_scene"),
            ("caption_actions", "caption_actions"),
            ("caption_relations", "caption_relations"),
            ("caption_unique_clues", "caption_unique_clues"),
        ):
            if _has_value(parsed, field) or _has_event_value(parsed, field):
                channels.append(channel)
        return channels
    return [engine_id]


def build_retrieval_plan_descriptor(parsed: ParsedQuery) -> RetrievalPlanDescriptor:
    availability = {
        SearchEngineType.VISUAL.value: settings.is_visual_retrieval_configured,
        SearchEngineType.CAPTION.value: settings.is_es_configured or settings.is_caption_vector_configured,
        SearchEngineType.OCR.value: settings.is_es_configured,
        SearchEngineType.OBJECT.value: settings.is_es_configured,
        SearchEngineType.ASR.value: settings.is_es_configured and bool(settings.ASR_ELASTICSEARCH_INDEX),
    }
    reasons = {
        SearchEngineType.VISUAL.value: "Qdrant/SigLIP retrieval is not configured",
        SearchEngineType.CAPTION.value: "Caption Qdrant and Elasticsearch retrieval are not configured",
        SearchEngineType.OCR.value: "Elasticsearch retrieval is not configured",
        SearchEngineType.OBJECT.value: "Elasticsearch retrieval is not configured",
        SearchEngineType.ASR.value: "The ASR Elasticsearch index is not configured",
    }
    engines: list[RetrievalPlanEngine] = []
    for engine_id, strategy_enabled in parsed.search_strategy.model_dump().items():
        enabled = bool(strategy_enabled)
        # Plugin engines are available by definition when their strategy key is
        # supplied; built-in engines additionally honor deployment capability.
        available = availability.get(engine_id, True)
        # Hide irrelevant unavailable engines, but retain any engine explicitly selected by QU.
        if not available and not enabled:
            continue
        engines.append(
            RetrievalPlanEngine(
                id=engine_id,
                enabled=enabled,
                available=available,
                channels=_channels(parsed, engine_id),
                unavailable_reason=None if available else reasons.get(engine_id),
            )
        )

    applicable = [
        spec
        for spec in FIELD_SPECS
        if spec.task_types is None or parsed.task_type in spec.task_types
    ]
    actual = [_field_descriptor(spec) for spec in applicable if _has_value(parsed, spec.key)]
    available_fields = [
        _field_descriptor(spec) for spec in FIELD_SPECS if not _has_value(parsed, spec.key)
    ]
    return RetrievalPlanDescriptor(
        engines=engines,
        fields=actual,
        available_fields=available_fields,
    )
