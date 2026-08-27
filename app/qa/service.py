from __future__ import annotations

from pathlib import Path
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel

from app.core.config import settings
from app.core.logging import logger
from app.domain.candidate import Candidate
from app.domain.query import Language
from app.domain.result import QAResult
from app.keyframes.image_resolver import (
    encode_image_to_data_url,
    resolve_candidate_image_data_url,
)
from app.reranking.schemas import RerankedCandidate


class QAInput(BaseModel):
    question: str
    candidates: list[RerankedCandidate]


class QAOutput(BaseModel):
    selected_candidate_id: str
    answer: str
    confidence: float
    answer_visible: bool = True


QA_SYSTEM_PROMPT = """You are an expert Question Answering VLM engine for video search (AIC 2026).
Your task is to analyze candidate keyframes and metadata against the question and provide a direct concise answer.

RULES:
1. Answer must be SHORT (e.g. single number for counting, color name, exact visible text, concise noun).
2. DO NOT provide reasoning or explanation.
3. If answer cannot be visually or textually confirmed, output "UNKNOWN".
4. Output MUST be valid JSON matching QAOutput schema.
"""


def _qa_system_prompt(language: Language) -> str:
    answer_language = "English" if language == "en" else "Vietnamese"
    return QA_SYSTEM_PROMPT + f"\nAnswer in {answer_language}, except exact OCR text and proper nouns."


def _encode_image_to_data_url(image_source: Path | str | None) -> str | None:
    return encode_image_to_data_url(image_source)


def _candidate_result_fields(candidate: Candidate) -> dict[str, Any]:
    metadata = candidate.metadata or {}
    raw_keyframe_index = metadata.get("keyframe_index")
    try:
        keyframe_index = (
            int(raw_keyframe_index) if raw_keyframe_index is not None else None
        )
    except (TypeError, ValueError):
        keyframe_index = None
    image_url = candidate.image_path
    if not image_url or not image_url.startswith(("http://", "https://")):
        image_url = f"/api/v1/keyframes/{candidate.video_id}/{candidate.frame_id}/image"
        if keyframe_index is not None:
            image_url += f"?keyframe_index={keyframe_index}"
    return {
        "timestamp": (
            candidate.timestamp
            if candidate.timestamp is not None
            else metadata.get("pts_time")
        ),
        "watch_url": metadata.get("watch_url"),
        "keyframe_index": keyframe_index,
        "image_url": image_url,
        "metadata": metadata,
    }


class QAService:
    """QA VLM Solver picking evidence candidate keyframe and formulating exact short answer using OpenAI Native Pydantic Parse API."""

    def __init__(self, client: AsyncOpenAI | None = None):
        self.client = client

    async def answer_question(
        self,
        question: str,
        top_candidates: list[RerankedCandidate],
        language: Language = "vi",
    ) -> QAResult:
        if not top_candidates:
            return QAResult(
                video_id="UNKNOWN",
                frame_id=0,
                answer="UNKNOWN",
                confidence=0.0,
                evidence_mode="none",
            )

        candidates_subset = top_candidates

        if not self.client:
            logger.info("No Azure AI Foundry client configured for QA Service.")
            best_cand = candidates_subset[0].fused_candidate.candidate
            if settings.ENGINE_FALLBACK_TO_MOCK:
                return QAResult(
                    video_id=best_cand.video_id,
                    frame_id=best_cand.frame_id,
                    answer="blue",
                    confidence=0.92,
                    evidence_mode="mock",
                    **_candidate_result_fields(best_cand),
                )
            return QAResult(
                video_id=best_cand.video_id,
                frame_id=best_cand.frame_id,
                answer="UNKNOWN",
                confidence=0.0,
                evidence_mode="unconfigured",
                **_candidate_result_fields(best_cand),
            )

        try:
            cand_descriptions = []
            user_content_blocks: list[dict[str, Any]] = []
            images_sent = 0

            for c in candidates_subset:
                cand = c.fused_candidate.candidate
                meta = cand.metadata or {}
                caption = meta.get("caption")
                ocr = meta.get("ocr")
                objs = meta.get("object")

                details = []
                if caption:
                    details.append(f"Caption: {caption}")
                if ocr:
                    details.append(f"OCR: {ocr}")
                if objs:
                    details.append(f"Objects: {objs}")
                details_str = (" | " + " | ".join(details)) if details else ""

                desc = (
                    f"- Candidate ID: {cand.candidate_id} | Video: {cand.video_id} | "
                    f"Frame: {cand.frame_id} | Time: {cand.timestamp}s{details_str}"
                )
                cand_descriptions.append(desc)

                data_url = resolve_candidate_image_data_url(cand)
                if data_url:
                    images_sent += 1
                    user_content_blocks.append(
                        {
                            "type": "text",
                            "text": f"Visual frame for Candidate ID {cand.candidate_id}:",
                        }
                    )
                    user_content_blocks.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url, "detail": "low"},
                        }
                    )

            evidence_mode = "visual" if images_sent > 0 else "text_only"
            logger.info(
                f"QA Service analyzing {len(candidates_subset)} candidates "
                f"(images_sent={images_sent}, mode={evidence_mode})"
            )

            prompt_text = f"Question: '{question}'\n\nCandidates:\n" + "\n".join(
                cand_descriptions
            )

            if user_content_blocks:
                user_content_blocks.insert(0, {"type": "text", "text": prompt_text})
                user_message_content: Any = user_content_blocks
            else:
                user_message_content = prompt_text

            response = await self.client.beta.chat.completions.parse(
                model=settings.AZURE_FOUNDRY_DEPLOYMENT,
                messages=[
                    {"role": "system", "content": _qa_system_prompt(language)},
                    {"role": "user", "content": user_message_content},
                ],
                response_format=QAOutput,
                temperature=0.0,
                timeout=15.0,
            )
            usage = getattr(response, "usage", None)
            input_tokens = getattr(usage, "prompt_tokens", None) if usage else None
            output_tokens = getattr(usage, "completion_tokens", None) if usage else None
            completion_details = getattr(usage, "completion_tokens_details", None) if usage else None
            reasoning_tokens = getattr(completion_details, "reasoning_tokens", None) if completion_details else None

            qa_out = response.choices[0].message.parsed
            if not qa_out:
                raise ValueError("Received empty Pydantic response from QA VLM parse")
            # Match selected candidate ID to retrieve video_id & frame_id.
            # Never silently attach an answer to a different frame.
            selected_cand = None
            for c in candidates_subset:
                if (
                    c.fused_candidate.candidate.candidate_id
                    == qa_out.selected_candidate_id
                ):
                    selected_cand = c.fused_candidate.candidate
                    break
            if selected_cand is None:
                raise ValueError(
                    f"QA selected unknown candidate: {qa_out.selected_candidate_id}"
                )

            answer = qa_out.answer if qa_out.answer_visible else "UNKNOWN"
            confidence = qa_out.confidence if qa_out.answer_visible else 0.0

            from app.retrieval.base import EngineTraceInfo
            self.last_trace = EngineTraceInfo(
                engine="qa_solver",
                retrieval_mode="live" if confidence > 0 else "empty_result",
                result_count=1 if answer != "UNKNOWN" else 0,
                fallback_reason=f"evidence_mode={evidence_mode or 'none'}",
                query_used=question,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                reasoning_tokens=reasoning_tokens,
                model=f"azure_foundry:{settings.AZURE_FOUNDRY_DEPLOYMENT}",
                images_sent=images_sent,
            )

            return QAResult(
                video_id=selected_cand.video_id,
                frame_id=selected_cand.frame_id,
                answer=answer,
                confidence=confidence,
                evidence_mode=evidence_mode,
                **_candidate_result_fields(selected_cand),
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"QA VLM solver failed: {e}")
            best_cand = candidates_subset[0].fused_candidate.candidate
            if settings.ENGINE_FALLBACK_TO_MOCK:
                return QAResult(
                    video_id=best_cand.video_id,
                    frame_id=best_cand.frame_id,
                    answer="blue",
                    confidence=0.92,
                    evidence_mode="mock_error_fallback",
                    **_candidate_result_fields(best_cand),
                )
            return QAResult(
                video_id=best_cand.video_id,
                frame_id=best_cand.frame_id,
                answer="UNKNOWN",
                confidence=0.0,
                evidence_mode="error",
                **_candidate_result_fields(best_cand),
            )
