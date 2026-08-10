from app.domain.candidate import Candidate
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.base import RetrievalEngine
from app.retrieval.mock.engine import MockASREngine


class ASREngine(RetrievalEngine):
    """ASR speech transcript search engine."""

    engine_type = SearchEngineType.ASR

    def __init__(self):
        self.mock_fallback = MockASREngine()

    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        return await self.mock_fallback.search(query, top_k)
