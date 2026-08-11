import pytest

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
from app.retrieval.visual.encoder import ClipEncoder
from app.retrieval.visual.faiss_index import FAISSIndex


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
async def test_clip_encoder_and_faiss_index():
    encoder = ClipEncoder()
    vec = await encoder.encode_text("person riding bicycle")
    assert vec.shape == (512,)
    # Vector should be normalized (norm ~ 1.0)
    import numpy as np

    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-3)

    faiss_idx = FAISSIndex(
        index_path="non_existent.faiss", metadata_path="non_existent.json"
    )
    assert faiss_idx.load() is False
    assert len(faiss_idx.search(vec)) == 0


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
