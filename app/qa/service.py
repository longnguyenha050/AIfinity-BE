from openai import AsyncOpenAI
from pydantic import BaseModel

from app.core.config import settings
from app.core.logging import logger
from app.domain.result import QAResult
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
Your task is to analyze visual candidates against the question and provide a direct concise answer.

RULES:
1. Answer must be SHORT (e.g. single number for counting, color name, exact visible text, concise noun).
2. DO NOT provide reasoning or explanation.
3. If answer cannot be visually confirmed, output "UNKNOWN".
4. Output MUST be valid JSON matching QAOutput schema.
"""


class QAService:
    """QA VLM Solver picking evidence candidate keyframe and formulating exact short answer using OpenAI Native Pydantic Parse API."""

    def __init__(self, client: AsyncOpenAI | None = None):
        self.client = client or (
            AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
            if settings.OPENAI_API_KEY
            else None
        )

    async def answer_question(
        self, question: str, top_candidates: list[RerankedCandidate]
    ) -> QAResult:
        if not top_candidates:
            return QAResult(
                video_id="UNKNOWN", frame_id=0, answer="UNKNOWN", confidence=0.0
            )

        candidates_subset = top_candidates[:3]

        if not self.client or not settings.OPENAI_API_KEY:
            logger.info("OPENAI_API_KEY not configured. Using Mock QA Service.")
            best_cand = candidates_subset[0].fused_candidate.candidate
            return QAResult(
                video_id=best_cand.video_id,
                frame_id=best_cand.frame_id,
                answer="blue",
                confidence=0.92,
            )

        try:
            cand_text = "\n".join(
                [
                    f"Candidate ID: {c.fused_candidate.candidate.candidate_id} | Video: {c.fused_candidate.candidate.video_id} | Frame: {c.fused_candidate.candidate.frame_id}"
                    for c in candidates_subset
                ]
            )

            user_prompt = f"Question: '{question}'\n\nCandidates:\n{cand_text}"

            response = await self.client.beta.chat.completions.parse(
                model=settings.OPENAI_MODEL_QA,
                messages=[
                    {"role": "system", "content": QA_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=QAOutput,
                temperature=0.0,
                timeout=10.0,
            )

            qa_out = response.choices[0].message.parsed
            if not qa_out:
                raise ValueError("Received empty Pydantic response from QA VLM parse")

            # Match selected candidate ID to retrieve video_id & frame_id
            selected_cand = candidates_subset[0].fused_candidate.candidate
            for c in candidates_subset:
                if (
                    c.fused_candidate.candidate.candidate_id
                    == qa_out.selected_candidate_id
                ):
                    selected_cand = c.fused_candidate.candidate
                    break

            return QAResult(
                video_id=selected_cand.video_id,
                frame_id=selected_cand.frame_id,
                answer=qa_out.answer,
                confidence=qa_out.confidence,
            )

        except Exception as e:  # noqa: BLE001
            logger.warning(f"QA VLM solver failed: {e}. Falling back to top candidate.")
            best_cand = candidates_subset[0].fused_candidate.candidate
            return QAResult(
                video_id=best_cand.video_id,
                frame_id=best_cand.frame_id,
                answer="UNKNOWN",
                confidence=0.5,
            )
