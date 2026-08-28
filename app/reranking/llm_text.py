from __future__ import annotations

import json
import time
from typing import Any

from openai import AsyncOpenAI

from app.core.config import settings
from app.core.logging import logger
from app.domain.query import ParsedQuery
from app.fusion.rrf import FusedCandidate
from app.reranking.llm_prompts import (
    LLM_RERANK_USER_PROMPT,
    get_llm_rerank_system_prompt,
)
from app.reranking.schemas import RerankedCandidate
from app.retrieval.base import EngineTraceInfo


def _compact(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return value[:limit]
    if isinstance(value, list):
        return [_compact(item, limit) for item in value[:4]]
    if isinstance(value, dict):
        return {
            key: _compact(item, limit)
            for key, item in value.items()
            if key
            in {
                "caption",
                "scene",
                "actions",
                "relations",
                "unique_clues",
                "ocr_concat",
                "objects_list",
            }
        }
    return value


def _relevant_evidence(value: Any) -> Any:
    """Select rerank fields without applying an arbitrary per-field cutoff."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return [_relevant_evidence(item) for item in value]
    if isinstance(value, dict):
        return {
            key: _relevant_evidence(item)
            for key, item in value.items()
            if key
            in {
                "caption",
                "scene",
                "actions",
                "relations",
                "unique_clues",
                "ocr_concat",
                "objects_list",
            }
            and item not in (None, "", [], {})
        }
    return value


class TextLLMReranker:
    """Fast Azure text reranker; it never reads or sends keyframe images."""

    def __init__(self, client: AsyncOpenAI | None = None):
        self.client = client
        self._last_trace: EngineTraceInfo | None = None

    @property
    def requires_es_enrichment(self) -> bool:
        """Text LLM requires Elasticsearch metadata extracts."""
        return True

    @property
    def last_traces(self) -> list[EngineTraceInfo]:
        """Engine traces produced by the last rerank invocation."""
        return [self._last_trace] if self._last_trace else []

    @staticmethod
    def _normalized_rrf(candidates: list[FusedCandidate]) -> dict[str, float]:
        max_rrf = max((candidate.fused_score for candidate in candidates), default=0.0)
        return {
            candidate.candidate.candidate_id: (
                candidate.fused_score / max_rrf if max_rrf > 0 else 0.0
            )
            for candidate in candidates
        }

    @staticmethod
    def _trim_to_budget(value: Any, budget: int) -> Any:
        """Keep structured evidence intact unless its serialized form is excessive."""
        serialized = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        if len(serialized) <= budget:
            return value
        if isinstance(value, dict):
            field_limit = max(80, budget // max(1, len(value)) - 16)
            return {key: _compact(item, field_limit) for key, item in value.items()}
        return _compact(value, budget)

    @staticmethod
    def _payload(candidates: list[FusedCandidate]) -> list[dict[str, Any]]:
        payload: list[dict[str, Any]] = []
        for index, fused in enumerate(candidates):
            candidate = fused.candidate
            metadata = candidate.metadata or {}
            caption = _relevant_evidence(metadata.get("caption"))
            ocr = _relevant_evidence(metadata.get("ocr"))
            objects = _relevant_evidence(metadata.get("object"))
            evidence = {"c": caption, "o": ocr, "b": objects}
            payload.append(
                {
                    "i": index,
                    **TextLLMReranker._trim_to_budget(
                        evidence, settings.TEXT_RERANK_MAX_CANDIDATE_CHARS
                    ),
                }
            )
        return payload

    @staticmethod
    def _requirements(parsed: ParsedQuery | None) -> dict[str, list[str]]:
        if parsed is None:
            return {}
        return {
            "a": [
                *parsed.caption_caption_queries,
                *parsed.caption_scene_queries,
                *parsed.caption_actions,
                *parsed.caption_relations,
                *parsed.caption_unique_clues,
            ],
            "o": parsed.ocr_queries,
            "b": parsed.object_queries,
        }

    async def rerank(
        self,
        raw_query: str,
        candidates: list[FusedCandidate],
        top_k: int | None = None,
        parsed_query: ParsedQuery | None = None,
    ) -> list[RerankedCandidate]:
        started = time.perf_counter()
        target_top_k = top_k or settings.TEXT_RERANK_TOP_K
        selected = candidates[: min(target_top_k, len(candidates))]
        context_candidates = selected[: min(
            settings.TEXT_RERANK_CONTEXT_TOP_K, len(selected)
        )]
        normalized = self._normalized_rrf(selected)

        if not selected:
            self._last_trace = EngineTraceInfo(
                engine="text_llm_reranker",
                retrieval_mode="empty_result",
                result_count=0,
                database=f"azure_foundry:{settings.AZURE_FOUNDRY_DEPLOYMENT}",
            )
            return []

        if not self.client:
            reason = "Azure AI Foundry client unavailable"
            self._last_trace = EngineTraceInfo(
                engine="text_llm_reranker",
                retrieval_mode="disabled",
                fallback_reason=reason,
                result_count=len(selected),
                database=f"azure_foundry:{settings.AZURE_FOUNDRY_DEPLOYMENT}",
            )
            return [
                RerankedCandidate(
                    fused_candidate=item,
                    rrf_normalized_score=normalized[item.candidate.candidate_id],
                    text_llm_score=None,
                    text_rerank_score=normalized[item.candidate.candidate_id],
                    final_score=normalized[item.candidate.candidate_id],
                    rerank_mode="text",
                    evidence=[reason],
                )
                for item in selected
            ]

        try:
            prompt = LLM_RERANK_USER_PROMPT.format(
                query=raw_query,
                requirements_json=json.dumps(
                    self._requirements(parsed_query),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                candidates_json=json.dumps(
                    self._payload(context_candidates),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            )
            options: dict[str, Any] = {
                "model": settings.AZURE_FOUNDRY_DEPLOYMENT,
                "messages": [
                    {
                        "role": "system",
                        "content": get_llm_rerank_system_prompt(
                            parsed_query.language if parsed_query else "vi"
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "response_format": {"type": "json_object"},
                "max_completion_tokens": settings.TEXT_RERANK_MAX_COMPLETION_TOKENS,
                "timeout": settings.TEXT_RERANK_TIMEOUT_SECONDS,
            }
            if settings.AZURE_FOUNDRY_DEPLOYMENT.startswith("gpt-5"):
                options["reasoning_effort"] = settings.TEXT_RERANK_REASONING_EFFORT
                options["verbosity"] = "low"
            else:
                options["temperature"] = 0

            response = await self.client.chat.completions.create(**options)
            usage = getattr(response, "usage", None)
            input_tokens = getattr(usage, "prompt_tokens", None) if usage else None
            output_tokens = getattr(usage, "completion_tokens", None) if usage else None
            completion_details = getattr(usage, "completion_tokens_details", None) if usage else None
            reasoning_tokens = getattr(completion_details, "reasoning_tokens", None) if completion_details else None

            content = response.choices[0].message.content
            data = json.loads(content or "{}")
            scores: dict[int, dict[str, Any]] = {}
            for item in data.get("e", []):
                if isinstance(item, dict) and "i" in item and "s" in item:
                    try:
                        index = int(item["i"])
                    except (TypeError, ValueError):
                        continue
                    scores[index] = item

            weight = max(0.0, min(1.0, float(settings.TEXT_RERANK_WEIGHT)))
            reranked: list[RerankedCandidate] = []
            context_size = len(context_candidates)
            for index, item in enumerate(selected):
                cand_id = item.candidate.candidate_id
                rrf_norm = normalized[cand_id]
                score_item = scores.get(index)
                if score_item is not None:
                    try:
                        llm_raw = float(score_item.get("s", 0.0))
                    except (TypeError, ValueError):
                        llm_raw = 0.0
                    llm_score = max(0.0, min(1.0, llm_raw))
                    text_score = (1 - weight) * rrf_norm + weight * llm_score
                    evidence = [f"Text LLM score: {llm_score:.2f}"]
                else:
                    llm_score = None
                    text_score = rrf_norm
                    evidence = [
                        "Outside Text LLM context; preserved normalized RRF score"
                        if index >= context_size
                        else "Candidate preserved with normalized RRF score"
                    ]

                reranked.append(
                    RerankedCandidate(
                        fused_candidate=item,
                        rrf_normalized_score=rrf_norm,
                        text_llm_score=llm_score,
                        text_rerank_score=text_score,
                        final_score=text_score,
                        rerank_mode="text",
                        evidence=evidence,
                    )
                )

            reranked.sort(key=lambda x: x.final_score, reverse=True)
            self._last_trace = EngineTraceInfo(
                engine="text_llm_reranker",
                retrieval_mode="live",
                engine_latency_ms=(time.perf_counter() - started) * 1000,
                result_count=len(reranked),
                query_used=raw_query,
                database=f"azure_foundry:{settings.AZURE_FOUNDRY_DEPLOYMENT}",
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                reasoning_tokens=reasoning_tokens,
                model=f"azure_foundry:{settings.AZURE_FOUNDRY_DEPLOYMENT}",
            )
            return reranked
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Text LLM reranking failed, falling back to RRF: {exc}")
            self._last_trace = EngineTraceInfo(
                engine="text_llm_reranker",
                retrieval_mode="error",
                fallback_reason=str(exc),
                engine_latency_ms=(time.perf_counter() - started) * 1000,
                result_count=len(selected),
                query_used=raw_query,
                database=f"azure_foundry:{settings.AZURE_FOUNDRY_DEPLOYMENT}",
            )
            return [
                RerankedCandidate(
                    fused_candidate=item,
                    rrf_normalized_score=normalized[item.candidate.candidate_id],
                    text_llm_score=None,
                    text_rerank_score=normalized[item.candidate.candidate_id],
                    final_score=normalized[item.candidate.candidate_id],
                    rerank_mode="text",
                    evidence=["Text LLM rerank failed; preserved RRF order"],
                )
                for item in selected
            ]


# Backward-compatibility alias
LLMTextReranker = TextLLMReranker
