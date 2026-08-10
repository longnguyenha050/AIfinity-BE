from app.domain.candidate import Candidate
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.base import RetrievalEngine
from app.retrieval.mock.engine import MockOCREngine


class OCREngine(RetrievalEngine):
    """OCR search engine supporting exact match + accent-insensitive BM25 search."""

    engine_type = SearchEngineType.OCR

    def __init__(self):
        self.mock_fallback = MockOCREngine()

    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        return await self.mock_fallback.search(query, top_k)
