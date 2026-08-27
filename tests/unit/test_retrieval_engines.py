import pytest

from app.core.config import settings
from app.domain.enums import SearchEngineType
from app.domain.query import SearchStrategy
from app.domain.retrieval import SearchInput
from app.retrieval.mock.engine import (
    MockASREngine,
    MockCaptionEngine,
    MockObjectEngine,
    MockOCREngine,
    MockVisualEngine,
)
from app.retrieval.registry import ParallelRetrievalRunner, RetrievalTrace


@pytest.mark.asyncio
async def test_individual_mock_engines():
    search_in = SearchInput(
        retrieval_query="woman in red shirt", keywords=["woman", "red shirt"]
    )

    visual_eng = MockVisualEngine()
    vis_res = await visual_eng.search(search_in, top_k=5)
    assert len(vis_res) == 5
    assert vis_res[0].source == SearchEngineType.VISUAL
    assert vis_res[0].rank == 1

    ocr_eng = MockOCREngine()
    ocr_res = await ocr_eng.search(search_in, top_k=3)
    assert len(ocr_res) == 3
    assert ocr_res[0].source == SearchEngineType.OCR

    caption_eng = MockCaptionEngine()
    cap_res = await caption_eng.search(search_in, top_k=5)
    assert len(cap_res) == 5

    asr_eng = MockASREngine()
    asr_res = await asr_eng.search(search_in, top_k=5)
    assert len(asr_res) == 5

    object_eng = MockObjectEngine()
    obj_res = await object_eng.search(search_in, top_k=5)
    assert len(obj_res) == 5


@pytest.mark.asyncio
async def test_parallel_retrieval_runner_execution():
    mock_engines = {
        SearchEngineType.VISUAL: MockVisualEngine(),
        SearchEngineType.CAPTION: MockCaptionEngine(),
        SearchEngineType.OCR: MockOCREngine(),
        SearchEngineType.ASR: MockASREngine(),
        SearchEngineType.OBJECT: MockObjectEngine(),
    }
    runner = ParallelRetrievalRunner(engines=mock_engines)
    # Strategy with visual=True, caption=True, ocr=True, asr=False, object=False
    strategy = SearchStrategy(
        visual=True, caption=True, ocr=True, asr=False, object=False
    )
    search_input = SearchInput(
        retrieval_query="Vinamilk signboard", keywords=["Vinamilk"]
    )

    trace: RetrievalTrace = await runner.execute_retrieval(
        strategy, search_input, top_k=5
    )

    assert len(trace.visual) == 5
    assert len(trace.caption) == 5
    assert len(trace.ocr) == 5
    assert len(trace.asr) == 0  # Disabled
    assert len(trace.object) == 0  # Disabled

    all_cands = trace.get_all_candidates()
    assert len(all_cands) == 15


@pytest.mark.asyncio
async def test_live_runner_honors_review_strategy_when_full_retrieval_is_enabled(monkeypatch):
    engines = {
        SearchEngineType.VISUAL: MockVisualEngine(),
        SearchEngineType.CAPTION: MockCaptionEngine(),
        SearchEngineType.OCR: MockOCREngine(),
        SearchEngineType.OBJECT: MockObjectEngine(),
    }
    runner = ParallelRetrievalRunner(engines=engines)
    runner._uses_default_live_engines = True
    monkeypatch.setattr(runner, "_build_default_engines", lambda: engines)
    monkeypatch.setattr(settings, "FULL_RETRIEVAL_ENABLED", True)

    trace = await runner.execute_retrieval(
        SearchStrategy(visual=True, caption=False, ocr=False, asr=False, object=False),
        SearchInput(retrieval_query="review selection"),
        top_k=5,
    )

    assert len(trace.visual) == 5
    assert len(trace.caption) == 0
    assert len(trace.ocr) == 0
    assert len(trace.object) == 0


@pytest.mark.asyncio
async def test_parallel_retrieval_runner_applies_top_k_per_engine():
    class RecordingVisualEngine(MockVisualEngine):
        received_top_k: int | None = None

        async def search(self, query: SearchInput, top_k: int = 100):
            self.received_top_k = top_k
            return await super().search(query, top_k)

    class RecordingCaptionEngine(MockCaptionEngine):
        received_top_k: int | None = None

        async def search(self, query: SearchInput, top_k: int = 100):
            self.received_top_k = top_k
            return await super().search(query, top_k)

    visual = RecordingVisualEngine()
    caption = RecordingCaptionEngine()
    runner = ParallelRetrievalRunner(
        engines={
            SearchEngineType.VISUAL: visual,
            SearchEngineType.CAPTION: caption,
        }
    )
    strategy = SearchStrategy(
        visual=True, caption=True, ocr=False, asr=False, object=False
    )

    trace = await runner.execute_retrieval(
        strategy,
        SearchInput(retrieval_query="different limits"),
        top_k=99,
        engine_top_ks={"visual": 2, "caption": 7},
    )

    assert visual.received_top_k == 2
    assert caption.received_top_k == 7
    assert len(trace.visual) == 2
    assert len(trace.caption) == 7


@pytest.mark.asyncio
async def test_parallel_retrieval_runner_error_isolation():
    class FailingEngine(MockVisualEngine):
        async def _execute_search(self, query: SearchInput, top_k: int):
            raise RuntimeError("Database connection timeout!")

    mock_engines = {
        SearchEngineType.VISUAL: FailingEngine(),
        SearchEngineType.CAPTION: MockCaptionEngine(),
    }
    runner = ParallelRetrievalRunner(engines=mock_engines)

    strategy = SearchStrategy(
        visual=True, caption=True, ocr=False, asr=False, object=False
    )
    search_input = SearchInput(retrieval_query="test query")

    trace = await runner.execute_retrieval(strategy, search_input, top_k=5)

    # Failing visual engine returns 0 candidates without raising Exception to runner
    assert len(trace.visual) == 0
    # Succeeding caption engine returns candidates normally
    assert len(trace.caption) == 5
