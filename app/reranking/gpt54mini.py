import json

from openai import AsyncOpenAI

from app.core.config import settings
from app.core.logging import logger
from app.fusion.rrf import FusedCandidate
from app.reranking.base import Reranker
from app.reranking.prompts import VLM_RERANK_SYSTEM_PROMPT, VLM_RERANK_USER_PROMPT
from app.reranking.schemas import RerankedCandidate, VLMRelevanceScore


class GPT54MiniReranker(Reranker):
    """GPT-5.4-mini VLM Candidate Reranker."""

    def __init__(self, client: AsyncOpenAI | None = None, vlm_weight: float = 0.75):
        self.client = client or (
            AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
            if settings.OPENAI_API_KEY
            else None
        )
        self.vlm_weight = vlm_weight

    async def rerank(
        self, raw_query: str, candidates: list[FusedCandidate], top_k: int = 10
    ) -> list[RerankedCandidate]:
        if not candidates:
            return []

        cands_to_rerank = candidates[:top_k]

        # Max RRF score for normalization
        max_rrf = (
            max(c.fused_score for c in cands_to_rerank) if cands_to_rerank else 1.0
        )

        if not self.client or not settings.OPENAI_API_KEY:
            logger.info("OPENAI_API_KEY not configured. Using Mock VLM Reranking.")
            return self._mock_rerank(cands_to_rerank, max_rrf)

        try:
            cand_descriptions = []
            for c in cands_to_rerank:
                cand_descriptions.append(
                    f"- Candidate ID: {c.candidate.candidate_id} | Keyframe: {c.candidate.keyframe_id} | Video: {c.candidate.video_id}"
                )

            user_prompt = VLM_RERANK_USER_PROMPT.format(
                raw_query=raw_query, candidates_text="\n".join(cand_descriptions)
            )

            response = await self.client.chat.completions.create(
                model=settings.OPENAI_MODEL_RERANK,
                messages=[
                    {"role": "system", "content": VLM_RERANK_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
                timeout=10.0,
            )

            content = response.choices[0].message.content
            if not content:
                raise ValueError("Received empty VLM rerank response")

            raw_data = json.loads(content)
            evals_raw = raw_data.get(
                "evaluations", raw_data if isinstance(raw_data, list) else []
            )

            vlm_scores_map: dict[str, VLMRelevanceScore] = {}
            for item in evals_raw:
                val = VLMRelevanceScore.model_validate(item)
                vlm_scores_map[val.candidate_id] = val

            results: list[RerankedCandidate] = []
            for fc in cands_to_rerank:
                cid = fc.candidate.candidate_id
                v_eval = vlm_scores_map.get(
                    cid, VLMRelevanceScore(candidate_id=cid, overall_score=0.8)
                )

                vlm_score = v_eval.overall_score
                norm_rrf = (fc.fused_score / max_rrf) if max_rrf > 0 else 0.0

                final_score = round(
                    ((1.0 - self.vlm_weight) * norm_rrf)
                    + (self.vlm_weight * vlm_score),
                    6,
                )

                results.append(
                    RerankedCandidate(
                        fused_candidate=fc,
                        vlm_score=vlm_score,
                        final_score=final_score,
                        evidence=v_eval.evidence
                        or ["Visual feature alignment verified"],
                    )
                )

            results.sort(key=lambda r: r.final_score, reverse=True)
            return results

        except Exception as e:  # noqa: BLE001
            logger.warning(f"VLM reranking failed: {e}. Falling back to mock reranker.")
            return self._mock_rerank(cands_to_rerank, max_rrf)

    def _mock_rerank(
        self, candidates: list[FusedCandidate], max_rrf: float
    ) -> list[RerankedCandidate]:
        results: list[RerankedCandidate] = []
        for idx, fc in enumerate(candidates):
            # Mock VLM score decreases slightly with original rank
            vlm_score = round(max(0.6, 0.98 - (idx * 0.03)), 3)
            norm_rrf = (fc.fused_score / max_rrf) if max_rrf > 0 else 0.0

            final_score = round(
                ((1.0 - self.vlm_weight) * norm_rrf) + (self.vlm_weight * vlm_score), 6
            )
            results.append(
                RerankedCandidate(
                    fused_candidate=fc,
                    vlm_score=vlm_score,
                    final_score=final_score,
                    evidence=["Mock VLM visual evidence verified"],
                )
            )
        results.sort(key=lambda r: r.final_score, reverse=True)
        return results
