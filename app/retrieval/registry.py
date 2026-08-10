import asyncio

from pydantic import BaseModel, Field

from app.core.logging import logger
from app.domain.candidate import Candidate
from app.domain.enums import SearchEngineType
from app.domain.query import SearchStrategy
from app.domain.retrieval import SearchInput
from app.retrieval.asr.engine import ASREngine
from app.retrieval.base import RetrievalEngine
from app.retrieval.caption.engine import CaptionEngine
from app.retrieval.object.engine import ObjectEngine
from app.retrieval.ocr.engine import OCREngine
from app.retrieval.visual.engine import VisualEngine


class RetrievalTrace(BaseModel):
    """Audit trace storing raw retrieval candidate outputs from each engine."""

    visual: list[Candidate] = Field(default_factory=list)
    caption: list[Candidate] = Field(default_factory=list)
    ocr: list[Candidate] = Field(default_factory=list)
    asr: list[Candidate] = Field(default_factory=list)
    object: list[Candidate] = Field(default_factory=list)

    def get_all_candidates(self) -> list[Candidate]:
        """Flatten candidates from all search engines."""
        return self.visual + self.caption + self.ocr + self.asr + self.object


class ParallelRetrievalRunner:
    """Orchestrates parallel execution of active search engines with asyncio.gather."""

    def __init__(self, engines: dict[SearchEngineType, RetrievalEngine] | None = None):
        self.engines: dict[SearchEngineType, RetrievalEngine] = engines or {
            SearchEngineType.VISUAL: VisualEngine(),
            SearchEngineType.CAPTION: CaptionEngine(),
            SearchEngineType.OCR: OCREngine(),
            SearchEngineType.ASR: ASREngine(),
            SearchEngineType.OBJECT: ObjectEngine(),
        }

    async def execute_retrieval(
        self,
        strategy: SearchStrategy,
        search_input: SearchInput,
        top_k: int = 100,
        engine_timeout: float = 5.0,
    ) -> RetrievalTrace:
        """Run all enabled engines in parallel with individual timeouts and error isolation."""
        active_tasks = []
        active_engine_types: list[SearchEngineType] = []

        for source_type, engine in self.engines.items():
            is_enabled = getattr(strategy, source_type.value, False)
            if is_enabled:
                active_engine_types.append(source_type)
                # Wrap search call in asyncio.wait_for for strict per-engine timeout
                task = asyncio.wait_for(
                    engine.search(search_input, top_k=top_k), timeout=engine_timeout
                )
                active_tasks.append(task)

        if not active_tasks:
            logger.warning("No search engines enabled in SearchStrategy!")
            return RetrievalTrace()

        logger.info(
            f"Executing parallel retrieval across {len(active_tasks)} engines: {[e.value for e in active_engine_types]}"
        )

        results = await asyncio.gather(*active_tasks, return_exceptions=True)

        trace_dict: dict[str, list[Candidate]] = {
            "visual": [],
            "caption": [],
            "ocr": [],
            "asr": [],
            "object": [],
        }

        for source_type, result in zip(active_engine_types, results):
            if isinstance(result, Exception):
                logger.error(
                    f"Engine [{source_type.value}] encountered exception during parallel gather: {result}"
                )
                trace_dict[source_type.value] = []
            elif isinstance(result, list):
                trace_dict[source_type.value] = result
            else:
                trace_dict[source_type.value] = []

        return RetrievalTrace(**trace_dict)
