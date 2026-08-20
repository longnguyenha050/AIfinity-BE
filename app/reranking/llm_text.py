from __future__ import annotations

import json
import time
from typing import Any

from openai import AsyncOpenAI

from app.core.config import settings
from app.core.logging import logger
from app.fusion.rrf import FusedCandidate
from app.reranking.llm_prompts import LLM_RERANK_SYSTEM_PROMPT, LLM_RERANK_USER_PROMPT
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


class LLMTextReranker:
    """Fast Azure text reranker; it never reads or sends keyframe images."""

    def __init__(self, client: AsyncOpenAI | None = None):
        self.client = client
        self._last_trace: EngineTraceInfo | None = None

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
    def _payload(candidates: list[FusedCandidate]) -> list[dict[str, Any]]:
        payload: list[dict[str, Any]] = []
        for index, fused in enumerate(candidates):
            candidate = fused.candidate
            metadata = candidate.metadata or {}
            caption = _compact(metadata.get("caption"), 260)
            ocr = _compact(metadata.get("ocr"), 100)
            objects = _compact(metadata.get("object"), 100)
            payload.append(
                {
                    # A compact ordinal avoids repeating opaque candidate IDs in
                    # both prompt and completion.  It is mapped back locally.
                    "i": index,
                    "c": caption,
                    "o": ocr,
                    "b": objects,
                }
            )
        return payload

    async def rerank(
        self, raw_query: str, candidates: list[FusedCandidate], top_k: int | None = None
    ) -> list[RerankedCandidate]:
        started = time.perf_counter()
        selected = candidates[
            : min(top_k or settings.LLM_RERANK_TOP_K, len(candidates))
        ]
        normalized = self._normalized_rrf(selected)
        if not selected:
            self._last_trace = EngineTraceInfo(
                engine="llm_reranker", retrieval_mode="empty_result", result_count=0
            )
            return []
        if not settings.LLM_RERANK_ENABLED or not self.client:
            reason = (
                "LLM text reranking disabled"
                if not settings.LLM_RERANK_ENABLED
                else "Azure AI Foundry client unavailable"
            )
            self._last_trace = EngineTraceInfo(
                engine="llm_reranker",
                retrieval_mode="disabled",
                fallback_reason=reason,
                result_count=len(selected),
            )
            return [
                RerankedCandidate(
                    fused_candidate=item,
                    rrf_normalized_score=normalized[item.candidate.candidate_id],
                    final_score=normalized[item.candidate.candidate_id],
                    evidence=[reason],
                )
                for item in selected
            ]

        try:
            prompt = LLM_RERANK_USER_PROMPT.format(
                query=raw_query,
                candidates_json=json.dumps(
                    self._payload(selected), ensure_ascii=False, separators=(",", ":")
                ),
            )
            options: dict[str, Any] = {
                "model": settings.AZURE_FOUNDRY_DEPLOYMENT,
                "messages": [
                    {"role": "system", "content": LLM_RERANK_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "response_format": {"type": "json_object"},
                "max_completion_tokens": settings.LLM_RERANK_MAX_COMPLETION_TOKENS,
                "timeout": settings.LLM_RERANK_TIMEOUT_SECONDS,
            }
            if settings.AZURE_FOUNDRY_DEPLOYMENT.startswith("gpt-5"):
                options["reasoning_effort"] = settings.LLM_RERANK_REASONING_EFFORT
                options["verbosity"] = "low"
            else:
                options["temperature"] = 0
            response = await self.client.chat.completions.create(**options)
            content = response.choices[0].message.content
            data = json.loads(content or "{}")
            scores: dict[int, dict[str, Any]] = {}
            for item in data.get("e", []):
                index = item.get("i")
                if isinstance(index, int) and 0 <= index < len(selected):
                    scores[index] = item
            if not scores:
                raise ValueError("LLM returned no valid rerank scores")
            weight = max(0.0, min(1.0, settings.LLM_RERANK_WEIGHT))
            reranked: list[RerankedCandidate] = []
            for index, fused in enumerate(selected):
                candidate_id = fused.candidate.candidate_id
                item = scores.get(index)
                if item is None:
                    continue
                llm_score = max(0.0, min(1.0, float(item.get("s", 0.0))))
                rrf_normalized = normalized[candidate_id]
                reranked.append(
                    RerankedCandidate(
                        fused_candidate=fused,
                        llm_score=llm_score,
                        rrf_normalized_score=rrf_normalized,
                        final_score=round(
                            (1 - weight) * rrf_normalized + weight * llm_score, 6
                        ),
                    )
                )
            # Preserve recall if the model omits a candidate, but label that it was not evaluated.
            returned = {
                item.fused_candidate.candidate.candidate_id for item in reranked
            }
            reranked.extend(
                RerankedCandidate(
                    fused_candidate=item,
                    rrf_normalized_score=normalized[item.candidate.candidate_id],
                    final_score=normalized[item.candidate.candidate_id],
                    evidence=["LLM did not evaluate this candidate"],
                )
                for item in selected
                if item.candidate.candidate_id not in returned
            )
            reranked.sort(key=lambda item: item.final_score, reverse=True)
            self._last_trace = EngineTraceInfo(
                engine="llm_reranker",
                retrieval_mode="live",
                engine_latency_ms=(time.perf_counter() - started) * 1000,
                result_count=len(reranked),
                query_used=raw_query,
                database=f"azure_foundry:{settings.AZURE_FOUNDRY_DEPLOYMENT}",
            )
            return reranked
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM text rerank failed: %s", exc)
            self._last_trace = EngineTraceInfo(
                engine="llm_reranker",
                retrieval_mode="error",
                fallback_reason=str(exc),
                engine_latency_ms=(time.perf_counter() - started) * 1000,
                result_count=len(selected),
                query_used=raw_query,
            )
            return [
                RerankedCandidate(
                    fused_candidate=item,
                    rrf_normalized_score=normalized[item.candidate.candidate_id],
                    final_score=normalized[item.candidate.candidate_id],
                    evidence=["LLM rerank failed; preserved RRF order"],
                )
                for item in selected
            ]
