from __future__ import annotations

import asyncio
import time
from typing import TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel

from app.core.config import settings
from app.core.logging import logger
from app.domain.enums import TaskType
from app.domain.query import Language, ParsedQuery
from app.query_understanding.service import QueryUnderstandingService
from app.query_understanding_parallel.merger import (
    ParallelQueryMerger,
    build_event_query,
)
from app.query_understanding_parallel.prompts import (
    SIGLIP_PROMPT,
    get_es_plan_prompt,
    get_event_es_prompt,
    get_event_split_prompt,
    get_qwen_prompt,
)
from app.query_understanding_parallel.schemas import (
    BranchMetric,
    BranchResult,
    EmbeddingRewrite,
    ESQueryPlan,
    EventDecomposition,
    EventESPlan,
    EventSegment,
)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class ParallelQueryUnderstandingService(QueryUnderstandingService):
    """Run focused embedding rewrites and sparse ES planning concurrently."""

    def __init__(self, client: AsyncOpenAI | None = None):
        super().__init__(client=client)

    @staticmethod
    def _usage(response) -> tuple[int | None, int | None, int | None]:
        usage = getattr(response, "usage", None)
        if usage is None:
            return None, None, None
        details = getattr(usage, "completion_tokens_details", None)
        return (
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
            getattr(details, "reasoning_tokens", None) if details else None,
        )

    async def _run_branch(
        self,
        *,
        branch: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[SchemaT],
        timeout_seconds: float,
        max_tokens: int,
    ) -> BranchResult:
        if self.client is None:
            return BranchResult(
                metric=BranchMetric(
                    status="disabled",
                    model=f"{self.provider}:{self.model}",
                    error="Azure AI Foundry client unavailable",
                )
            )

        started = time.perf_counter()
        retries = max(0, settings.QUERY_UNDERSTANDING_MAX_RETRIES)
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                options: dict[str, object] = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "response_format": response_schema,
                    "max_completion_tokens": max_tokens,
                    "timeout": timeout_seconds,
                }
                if self.model.startswith("gpt-5"):
                    options["reasoning_effort"] = (
                        settings.QUERY_UNDERSTANDING_REASONING_EFFORT
                    )
                    options["verbosity"] = settings.QUERY_UNDERSTANDING_VERBOSITY
                else:
                    options["temperature"] = 0

                response = await asyncio.wait_for(
                    self.client.beta.chat.completions.parse(
                        **options  # type: ignore[arg-type]
                    ),
                    timeout=timeout_seconds + 0.5,
                )
                value = response.choices[0].message.parsed
                if not isinstance(value, response_schema):
                    raise TypeError(f"{branch} returned no valid structured output")
                input_tokens, output_tokens, reasoning_tokens = self._usage(response)
                return BranchResult(
                    value=value,
                    metric=BranchMetric(
                        status="success",
                        latency_ms=(time.perf_counter() - started) * 1000,
                        attempts=attempt + 1,
                        model=f"{self.provider}:{self.model}",
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        reasoning_tokens=reasoning_tokens,
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - isolated branch fallback
                last_error = exc
                logger.warning(
                    "Parallel QU branch %s attempt %s failed: %s",
                    branch,
                    attempt + 1,
                    exc,
                )
                if attempt < retries:
                    await asyncio.sleep(0.1 * (attempt + 1))

        return BranchResult(
            metric=BranchMetric(
                status="error",
                latency_ms=(time.perf_counter() - started) * 1000,
                attempts=retries + 1,
                model=f"{self.provider}:{self.model}",
                error=str(last_error) if last_error else "Unknown branch error",
            )
        )

    async def parse_query(
        self,
        query_str: str,
        task_type_override: TaskType | None = None,
        language: Language = "vi",
    ) -> ParsedQuery:
        if not settings.QUERY_UNDERSTANDING_ENABLED or self.client is None:
            reason = (
                "Query Understanding is disabled by configuration"
                if not settings.QUERY_UNDERSTANDING_ENABLED
                else "Azure AI Foundry endpoint or API key is not configured"
            )
            parsed = self._raw_fallback(
                query_str, task_type_override, reason, language
            )
            parsed.understanding_source = (
                "disabled" if not settings.QUERY_UNDERSTANDING_ENABLED else "raw_fallback"
            )
            return parsed

        selected_task = task_type_override.value if task_type_override else "auto"
        common_user_prompt = (
            f"User query: {query_str}\n"
            f"Dataset language: {language}\n"
            f"Selected task type: {selected_task}"
        )
        started = time.perf_counter()
        siglip_task = self._run_branch(
            branch="siglip",
            system_prompt=SIGLIP_PROMPT,
            user_prompt=common_user_prompt,
            response_schema=EmbeddingRewrite,
            timeout_seconds=settings.QUERY_UNDERSTANDING_SIGLIP_TIMEOUT_SECONDS,
            max_tokens=settings.QUERY_UNDERSTANDING_SIGLIP_MAX_TOKENS,
        )
        qwen_task = self._run_branch(
            branch="qwen",
            system_prompt=get_qwen_prompt(language),
            user_prompt=common_user_prompt,
            response_schema=EmbeddingRewrite,
            timeout_seconds=settings.QUERY_UNDERSTANDING_QWEN_TIMEOUT_SECONDS,
            max_tokens=settings.QUERY_UNDERSTANDING_QWEN_MAX_TOKENS,
        )
        es_task = self._run_branch(
            branch="es",
            system_prompt=get_es_plan_prompt(language),
            user_prompt=common_user_prompt,
            response_schema=ESQueryPlan,
            timeout_seconds=settings.QUERY_UNDERSTANDING_ES_TIMEOUT_SECONDS,
            max_tokens=settings.QUERY_UNDERSTANDING_ES_MAX_TOKENS,
        )
        split_task = self._run_branch(
            branch="event_split",
            system_prompt=get_event_split_prompt(language),
            user_prompt=common_user_prompt,
            response_schema=EventDecomposition,
            timeout_seconds=settings.QUERY_UNDERSTANDING_ES_TIMEOUT_SECONDS,
            max_tokens=settings.QUERY_UNDERSTANDING_ES_MAX_TOKENS,
        )
        siglip, qwen, es, split = await asyncio.gather(
            siglip_task, qwen_task, es_task, split_task
        )

        parsed = ParallelQueryMerger.merge(
            raw_query=query_str,
            language=language,
            task_type_override=task_type_override,
            siglip=siglip,
            qwen=qwen,
            es=es,
            provider_model=f"{self.provider}:{self.model}",
        )
        split_value = (
            split.value if isinstance(split.value, EventDecomposition) else None
        )
        if parsed.task_type == TaskType.KIS:
            segments = split_value.events if split_value else []
            if not segments and parsed.event_queries:
                segments = [
                    EventSegment(
                        event_id=event.event_id,
                        order=event.order,
                        raw_event=event.raw_event,
                        is_anchor=event.is_anchor,
                    )
                    for event in parsed.event_queries
                ]
            if not segments:
                segments = [
                    EventSegment(
                        event_id="event_1",
                        order=0,
                        raw_event=query_str,
                        is_anchor=True,
                    )
                ]
            ordered_segments = sorted(segments[:3], key=lambda item: item.order)
            anchor_index = next(
                (index for index, item in enumerate(ordered_segments) if item.is_anchor),
                len(ordered_segments) - 1,
            )
            segments = [
                EventSegment(
                    event_id=f"event_{index + 1}",
                    order=index,
                    raw_event=segment.raw_event,
                    is_anchor=index == anchor_index,
                )
                for index, segment in enumerate(ordered_segments)
            ]

            if len(segments) == 1:
                parsed.event_queries = [
                    build_event_query(segments[0], siglip, qwen, es)
                ]
            else:
                async def enrich_event(segment: EventSegment):
                    event_prompt = (
                        f"User query: {segment.raw_event}\n"
                        f"Dataset language: {language}\n"
                        "Selected task type: KIS\n"
                        f"Event ID: {segment.event_id}"
                    )
                    return await asyncio.gather(
                        self._run_branch(
                            branch=f"{segment.event_id}.siglip",
                            system_prompt=SIGLIP_PROMPT,
                            user_prompt=event_prompt,
                            response_schema=EmbeddingRewrite,
                            timeout_seconds=settings.QUERY_UNDERSTANDING_SIGLIP_TIMEOUT_SECONDS,
                            max_tokens=settings.QUERY_UNDERSTANDING_SIGLIP_MAX_TOKENS,
                        ),
                        self._run_branch(
                            branch=f"{segment.event_id}.qwen",
                            system_prompt=get_qwen_prompt(language),
                            user_prompt=event_prompt,
                            response_schema=EmbeddingRewrite,
                            timeout_seconds=settings.QUERY_UNDERSTANDING_QWEN_TIMEOUT_SECONDS,
                            max_tokens=settings.QUERY_UNDERSTANDING_QWEN_MAX_TOKENS,
                        ),
                        self._run_branch(
                            branch=f"{segment.event_id}.es",
                            system_prompt=get_event_es_prompt(language),
                            user_prompt=event_prompt,
                            response_schema=EventESPlan,
                            timeout_seconds=settings.QUERY_UNDERSTANDING_ES_TIMEOUT_SECONDS,
                            max_tokens=settings.QUERY_UNDERSTANDING_ES_MAX_TOKENS,
                        ),
                    )

                event_branch_results = await asyncio.gather(
                    *(enrich_event(segment) for segment in segments)
                )
                parsed.event_queries = [
                    build_event_query(segment, *branch_results)
                    for segment, branch_results in zip(segments, event_branch_results)
                ]
                parsed.understanding_branch_metrics["events"] = {
                    segment.event_id: {
                        name: result.metric.model_dump()
                        for name, result in zip(
                            ("siglip", "qwen", "es"), branch_results
                        )
                    }
                    for segment, branch_results in zip(
                        segments, event_branch_results
                    )
                }
            # Initial strategy is computed before per-event enrichment. Merge
            # the final event fields back into it so sparse pools actually run.
            parsed.search_strategy.caption = parsed.search_strategy.caption or any(
                event.caption_caption_queries
                or event.caption_scene_queries
                or event.caption_actions
                or event.caption_relations
                or event.caption_unique_clues
                for event in parsed.event_queries
            )
            parsed.search_strategy.ocr = parsed.search_strategy.ocr or any(
                event.ocr_queries for event in parsed.event_queries
            )
            parsed.search_strategy.object = parsed.search_strategy.object or any(
                event.object_queries for event in parsed.event_queries
            )
        parsed.understanding_branch_metrics["event_split"] = split.metric.model_dump()
        parsed.understanding_branch_metrics["total"] = {
            "status": "success"
            if parsed.understanding_source == "llm"
            else "error",
            "latency_ms": (time.perf_counter() - started) * 1000,
        }
        if parsed.understanding_source != "llm":
            fallback = self._raw_fallback(
                query_str,
                task_type_override,
                parsed.understanding_fallback_reason
                or "All parallel Query Understanding branches failed",
                language,
            )
            fallback.understanding_branch_metrics = parsed.understanding_branch_metrics
            return fallback
        return parsed
