from abc import ABC, abstractmethod

from app.fusion.rrf import FusedCandidate
from app.reranking.schemas import RerankedCandidate


class Reranker(ABC):
    """Abstract Base Class for VLM and candidate rerankers."""

    @abstractmethod
    async def rerank(
        self, raw_query: str, candidates: list[FusedCandidate], top_k: int = 10
    ) -> list[RerankedCandidate]:
        pass
