from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from typing import Any

from openai import AsyncOpenAI

from app.core.config import settings
from app.core.logging import logger
from app.domain.query import ParsedQuery
from app.fusion.rrf import FusedCandidate
from app.keyframes.image_resolver import resolve_candidate_images_batch
from app.reranking.schemas import RerankedCandidate
from app.reranking.vlm_prompts import (
    VLM_RERANK_SYSTEM_PROMPT,
    build_vlm_content_blocks,
)
from app.retrieval.base import EngineTraceInfo


class VLMReranker:
    """Vision-Language Model reranker using keyframe images for visual verification."""

    def __init__(self, client: AsyncOpenAI | None = None, top_k: int | None = None):
        self.client = client
        self._top_k = top_k
        self._last_trace: EngineTraceInfo | None = None
        self.last_input_tokens: int = 0
        self.last_output_tokens: int = 0
        self.last_reasoning_tokens: int = 0

    @property
    def top_k(self) -> int:
        return self._top_k or settings.VLM_RERANK_TOP_K

    @property
    def requires_es_enrichment(self) -> bool:
        """VLM-only mode does not require Elasticsearch metadata extracts."""
        return False

    @property
    def last_traces(self) -> list[EngineTraceInfo]:
        """Engine traces produced by the last rerank invocation."""
        return [self._last_trace] if self._last_trace else []

    @staticmethod
    def _normalized_rrf(candidates: list[FusedCandidate]) -> dict[str, float]:
        if not candidates:
            return {}
        max_rrf = max(c.fused_score for c in candidates)
        if max_rrf <= 0:
            return {c.candidate.candidate_id: 1.0 for c in candidates}
        return {c.candidate.candidate_id: c.fused_score / max_rrf for c in candidates}
    async def evaluate_visual_candidates(
        self,
        raw_query: str,
        candidates: Sequence[FusedCandidate],
        parsed_query: ParsedQuery | None = None,
    ) -> tuple[dict[str, float], dict[str, str], int, float, str | None]:
        """Evaluate a sequence of candidates visually using VLM.

        Returns:
            scores_by_id: map of candidate_id -> float score (0.0 to 1.0)
            valid_images_by_id: map of candidate_id -> data_url
            images_sent: number of images sent to VLM
            latency_ms: time taken for VLM call
            error: error message string if any, otherwise None
        """
        started = time.perf_counter()
        if not candidates:
            return {}, {}, 0, 0.0, None

        if not self.client:
            return {}, {}, 0, 0.0, "Azure AI Foundry client unavailable"

        # 1. Resolve images
        image_data_urls = await resolve_candidate_images_batch(
            [item.candidate for item in candidates]
        )

        # 2. Filter strictly for candidates that have valid images.
        # Candidate indices are local to each request batch and mapped back to
        # stable candidate IDs after the model responds.
        image_candidates: list[tuple[FusedCandidate, str]] = []
        valid_images: dict[str, str] = {}

        for item in candidates:
            cand_id = item.candidate.candidate_id
            url = image_data_urls.get(cand_id)
            if url:
                image_candidates.append((item, url))
                valid_images[cand_id] = url

        images_sent = len(image_candidates)
        if images_sent == 0:
            return (
                {},
                {},
                0,
                (time.perf_counter() - started) * 1000,
                "No candidate keyframe images found on disk",
            )

        batch_size = max(1, int(settings.VLM_RERANK_BATCH_SIZE))
        concurrency = max(1, int(settings.VLM_RERANK_CONCURRENCY))
        batches = [
            image_candidates[index : index + batch_size]
            for index in range(0, len(image_candidates), batch_size)
        ]
        semaphore = asyncio.Semaphore(concurrency)
        deployment = (
            settings.VLM_RERANK_DEPLOYMENT or settings.AZURE_FOUNDRY_DEPLOYMENT
        )

        async def evaluate_batch(
            batch_index: int,
            batch: list[tuple[FusedCandidate, str]],
        ) -> tuple[dict[str, float], str | None]:
            indexed_batch = [
                (local_index, fused, data_url)
                for local_index, (fused, data_url) in enumerate(batch)
            ]
            index_to_id = {
                local_index: fused.candidate.candidate_id
                for local_index, fused, _ in indexed_batch
            }
            content_blocks = build_vlm_content_blocks(
                raw_query=raw_query,
                parsed_query=parsed_query,
                image_candidates=indexed_batch,
            )
            options: dict[str, Any] = {
                "model": deployment,
                "messages": [
                    {"role": "system", "content": VLM_RERANK_SYSTEM_PROMPT},
                    {"role": "user", "content": content_blocks},
                ],
                "response_format": {"type": "json_object"},
                "max_completion_tokens": settings.VLM_RERANK_MAX_COMPLETION_TOKENS,
                "timeout": settings.VLM_RERANK_TIMEOUT_SECONDS,
            }
            if deployment.startswith("gpt-5"):
                options["reasoning_effort"] = settings.VLM_RERANK_REASONING_EFFORT
                options["verbosity"] = "low"
            else:
                options["temperature"] = 0

            attempts = max(0, int(settings.VLM_RERANK_MAX_RETRIES)) + 1
            async with semaphore:
                for attempt in range(1, attempts + 1):
                    try:
                        response = await self.client.chat.completions.create(**options)
                        usage = getattr(response, "usage", None)
                        def _get_tok(obj, attr):
                            val = getattr(obj, attr, 0)
                            return val if isinstance(val, int) else 0
                        in_tok = _get_tok(usage, "prompt_tokens") if usage else 0
                        out_tok = _get_tok(usage, "completion_tokens") if usage else 0
                        details = getattr(usage, "completion_tokens_details", None) if usage else None
                        reas_tok = _get_tok(details, "reasoning_tokens") if details else 0

                        content = response.choices[0].message.content
                        data = json.loads(content or "{}")
                        batch_scores: dict[str, float] = {}
                        for score_item in data.get("e", []):
                            if not (
                                isinstance(score_item, dict)
                                and "i" in score_item
                                and "s" in score_item
                            ):
                                continue
                            try:
                                local_index = int(score_item["i"])
                                score_value = float(score_item["s"])
                            except (TypeError, ValueError):
                                continue
                            candidate_id = index_to_id.get(local_index)
                            if candidate_id:
                                batch_scores[candidate_id] = max(
                                    0.0, min(1.0, score_value)
                                )
                        return batch_scores, in_tok, out_tok, reas_tok, None
                    except Exception as exc:  # noqa: BLE001 - isolate each batch
                        logger.warning(
                            "VLM batch %s/%s attempt %s/%s failed: %s",
                            batch_index,
                            len(batches),
                            attempt,
                            attempts,
                            exc,
                        )
                        if attempt < attempts:
                            await asyncio.sleep(0.2 * attempt)
                        else:
                            return {}, 0, 0, 0, str(exc)
            return {}, 0, 0, 0, "VLM batch exited without a result"

        batch_results = await asyncio.gather(
            *(
                evaluate_batch(batch_index, batch)
                for batch_index, batch in enumerate(batches, start=1)
            )
        )
        scores_by_id: dict[str, float] = {}
        errors: list[str] = []
        total_input_tokens = 0
        total_output_tokens = 0
        total_reasoning_tokens = 0

        for batch_scores, in_tok, out_tok, reas_tok, batch_error in batch_results:
            scores_by_id.update(batch_scores)
            total_input_tokens += in_tok
            total_output_tokens += out_tok
            total_reasoning_tokens += reas_tok
            if batch_error:
                errors.append(batch_error)
        error = (
            f"{len(errors)}/{len(batches)} VLM batches failed: {'; '.join(errors)}"
            if errors
            else None
        )
        latency_ms = (time.perf_counter() - started) * 1000
        self.last_input_tokens = total_input_tokens
        self.last_output_tokens = total_output_tokens
        self.last_reasoning_tokens = total_reasoning_tokens
        return (
            scores_by_id,
            valid_images,
            images_sent,
            latency_ms,
            error,
        )

    async def rerank(
        self,
        raw_query: str,
        candidates: list[FusedCandidate],
        top_k: int | None = None,
        parsed_query: ParsedQuery | None = None,
    ) -> list[RerankedCandidate]:
        started = time.perf_counter()
        target_top_k = top_k or settings.TEXT_RERANK_TOP_K
        selected_pool = candidates[: min(target_top_k, len(candidates))]
        normalized = self._normalized_rrf(selected_pool)

        if not selected_pool:
            self._last_trace = EngineTraceInfo(
                engine="vlm_reranker",
                retrieval_mode="empty_result",
                result_count=0,
                database=f"azure_foundry:{settings.VLM_RERANK_DEPLOYMENT or settings.AZURE_FOUNDRY_DEPLOYMENT}",
            )
            return []

        # Select Top-K for visual verification (e.g. Top-5)
        vlm_k = min(self.top_k, len(selected_pool))
        vlm_subset = selected_pool[:vlm_k]
        remaining_subset = selected_pool[vlm_k:]

        (
            scores_by_id,
            valid_images,
            images_sent,
            _vlm_latency_ms,
            error,
        ) = await self.evaluate_visual_candidates(
            raw_query=raw_query,
            candidates=vlm_subset,
            parsed_query=parsed_query,
        )

        weight = max(0.0, min(1.0, float(settings.VLM_RERANK_WEIGHT)))
        vlm_reranked: list[RerankedCandidate] = []

        for item in vlm_subset:
            cand_id = item.candidate.candidate_id
            rrf_norm = normalized[cand_id]

            if cand_id in scores_by_id:
                v_score = scores_by_id[cand_id]
                final_score = (1 - weight) * rrf_norm + weight * v_score
                evidence = [f"VLM visual score: {v_score:.2f}"]
            elif cand_id not in valid_images:
                v_score = None
                final_score = rrf_norm
                evidence = ["Candidate keyframe image missing; preserved RRF score"]
            elif error:
                v_score = None
                final_score = rrf_norm
                evidence = [f"VLM evaluation failed ({error}); preserved RRF score"]
            else:
                v_score = None
                final_score = rrf_norm
                evidence = ["VLM returned no score; preserved RRF score"]
            vlm_reranked.append(
                RerankedCandidate(
                    fused_candidate=item,
                    rrf_normalized_score=rrf_norm,
                    vlm_score=v_score,
                    final_score=final_score,
                    rerank_mode="vlm",
                    evidence=evidence,
                )
            )

        # Candidates outside Top-VLM pool
        for item in remaining_subset:
            cand_id = item.candidate.candidate_id
            rrf_norm = normalized[cand_id]
            vlm_reranked.append(
                RerankedCandidate(
                    fused_candidate=item,
                    rrf_normalized_score=rrf_norm,
                    vlm_score=None,
                    final_score=rrf_norm,
                    rerank_mode="vlm",
                    evidence=["Outside Top-VLM evaluation pool"],
                )
            )

        vlm_reranked.sort(key=lambda x: x.final_score, reverse=True)

        if error:
            if not self.client:
                retrieval_mode = "disabled"
            elif images_sent == 0:
                retrieval_mode = "skipped"
            else:
                retrieval_mode = "error"
            fallback_reason = error
        elif images_sent > 0 and len(scores_by_id) == 0:
            retrieval_mode = "fallback"
            fallback_reason = "No valid VLM candidate scores returned by model"
        else:
            retrieval_mode = "live"
            fallback_reason = None
        self._last_trace = EngineTraceInfo(
            engine="vlm_reranker",
            retrieval_mode=retrieval_mode,
            fallback_reason=fallback_reason,
            engine_latency_ms=(time.perf_counter() - started) * 1000,
            result_count=len(vlm_reranked),
            images_sent=images_sent,
            query_used=raw_query,
            database=f"azure_foundry:{settings.VLM_RERANK_DEPLOYMENT or settings.AZURE_FOUNDRY_DEPLOYMENT}",
            input_tokens=self.last_input_tokens if self.last_input_tokens > 0 else None,
            output_tokens=self.last_output_tokens if self.last_output_tokens > 0 else None,
            reasoning_tokens=self.last_reasoning_tokens if self.last_reasoning_tokens > 0 else None,
            model=f"azure_foundry:{settings.VLM_RERANK_DEPLOYMENT or settings.AZURE_FOUNDRY_DEPLOYMENT}",
        )
        return vlm_reranked
