import asyncio

import pytest

from app.domain.candidate import Candidate, create_candidate
from app.domain.enums import SearchEngineType, TaskType
from app.domain.query import EventQuery, ParsedQuery, SearchStrategy
from app.domain.retrieval import SearchInput
from app.reranking.orchestrator import RerankOrchestrator
from app.retrieval.base import RetrievalEngine
from app.retrieval.registry import ParallelRetrievalRunner, RetrievalTrace
from app.workflow.kis import KISWorkflow


class SameVideoVisualEngine(RetrievalEngine):
    engine_type = SearchEngineType.VISUAL

    async def _execute_search(
        self, query: SearchInput, top_k: int
    ) -> list[Candidate]:
        return [
            create_candidate(
                video_id="V001",
                frame_id=frame_id,
                timestamp=timestamp,
                source=self.engine_type,
                score=1.0 - rank / 10,
                rank=rank,
            )
            for rank, (frame_id, timestamp) in enumerate(
                ((100, 4.0), (105, 4.2), (110, 4.4), (115, 4.6)), start=1
            )
        ][:top_k]


@pytest.mark.asyncio
async def test_kis_keeps_all_fused_frames_from_the_same_video():
    runner = ParallelRetrievalRunner(
        engines={SearchEngineType.VISUAL: SameVideoVisualEngine()}
    )
    workflow = KISWorkflow(
        runner=runner,
        reranker=RerankOrchestrator(mode="off"),
    )
    parsed = ParsedQuery(
        raw_query="same video frames",
        task_type=TaskType.KIS,
        retrieval_query="same video frames",
        search_strategy=SearchStrategy(
            visual=True, caption=False, ocr=False, asr=False, object=False
        ),
        understanding_source="disabled",
    )

    result = await workflow.execute(
        parsed,
        retrieval_top_k=4,
        fusion_top_k=4,
        rerank_top_k=4,
    )

    assert [candidate.frame_id for candidate in result.results] == [100, 105, 110, 115]


class EventRecordingRunner:
    def __init__(self):
        self.in_flight = 0
        self.max_in_flight = 0

    async def execute_retrieval(self, strategy, search_input, **kwargs):
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(0.02)
        frame_id = 10 if search_input.retrieval_query == "event one" else 20
        self.in_flight -= 1
        return RetrievalTrace(
            visual=[
                create_candidate(
                    video_id="V_MULTI",
                    frame_id=frame_id,
                    timestamp=float(frame_id),
                    source=SearchEngineType.VISUAL,
                    score=1,
                    rank=1,
                )
            ]
        )

    async def enrich_qdrant_candidates(self, candidates):
        return None


@pytest.mark.asyncio
async def test_kis_retrieves_multiple_events_in_parallel():
    runner = EventRecordingRunner()
    workflow = KISWorkflow(runner=runner, reranker=RerankOrchestrator(mode="off"))
    parsed = ParsedQuery(
        raw_query="event one then event two",
        task_type=TaskType.KIS,
        retrieval_query="event one then event two",
        event_queries=[
            EventQuery(
                event_id="e1", order=0, raw_event="event one", qwen_query="event one"
            ),
            EventQuery(
                event_id="e2", order=1, raw_event="event two", qwen_query="event two"
            ),
        ],
        search_strategy=SearchStrategy(
            visual=True, caption=False, ocr=False, asr=False, object=False
        ),
    )

    result = await workflow.execute(parsed, retrieval_top_k=10, fusion_top_k=10, rerank_top_k=10)

    assert runner.max_in_flight == 2
    assert len(result.results) == 2
    assert result.results[0].metadata["event_coverage"] == 1.0
