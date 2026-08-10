from app.domain.candidate import Candidate
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.base import RetrievalEngine
from app.retrieval.mock.engine import MockCaptionEngine


class CaptionEngine(RetrievalEngine):
    """Caption search engine supporting BM25 sparse + dense text retrieval."""

    engine_type = SearchEngineType.CAPTION

    def __init__(self):
        self.mock_fallback = MockCaptionEngine()

    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        # Currently defaults to mock fallback until Elasticsearch cluster is ingested
        return await self.mock_fallback.search(query, top_k)
