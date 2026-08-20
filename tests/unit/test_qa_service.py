from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.domain.candidate import create_candidate
from app.domain.enums import SearchEngineType
from app.fusion.rrf import FusedCandidate
from app.qa.service import QAOutput, QAService
from app.reranking.schemas import RerankedCandidate


def _reranked_candidates(count: int) -> list[RerankedCandidate]:
    return [
        RerankedCandidate(
            fused_candidate=FusedCandidate(
                candidate=create_candidate(
                    video_id="L01_V001",
                    frame_id=index,
                    source=SearchEngineType.CAPTION,
                    score=1.0 / index,
                    rank=index,
                ),
                fused_score=1.0 / index,
            ),
            final_score=1.0 / index,
        )
        for index in range(1, count + 1)
    ]


@pytest.mark.asyncio
async def test_qa_service_honors_workflow_candidate_limit():
    candidates = _reranked_candidates(5)
    selected = candidates[4].fused_candidate.candidate
    parsed = QAOutput(
        selected_candidate_id=selected.candidate_id,
        answer="xanh",
        confidence=0.8,
    )
    client = SimpleNamespace(
        beta=SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    parse=AsyncMock(
                        return_value=SimpleNamespace(
                            choices=[
                                SimpleNamespace(message=SimpleNamespace(parsed=parsed))
                            ]
                        )
                    )
                )
            )
        )
    )

    result = await QAService(client=client).answer_question("Màu gì?", candidates)

    assert result.frame_id == 5
    assert result.answer == "xanh"
