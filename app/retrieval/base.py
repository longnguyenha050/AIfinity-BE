import time
from abc import ABC, abstractmethod

from app.core.logging import logger
from app.domain.candidate import Candidate
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput


class RetrievalEngine(ABC):
    """Abstract Base Class for all Retrieval Engines."""

    engine_type: SearchEngineType

    @abstractmethod
    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        """Internal search logic to be implemented by child engine classes."""

    async def search(self, query: SearchInput, top_k: int = 100) -> list[Candidate]:
        """Wrapper handling latency metrics, error isolation, and boundary validation."""
        start_time = time.perf_counter()
        try:
            results = await self._execute_search(query, top_k)
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            logger.info(
                f"[{self.engine_type.value}] Search executed in {latency_ms:.2f}ms. Returned {len(results)} candidates."
            )

            # Ensure rank is set correctly 1..N
            for idx, cand in enumerate(results[:top_k], start=1):
                cand.rank = idx
            return results[:top_k]

        except Exception as e:  # noqa: BLE001
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            logger.error(
                f"[{self.engine_type.value}] Search failed after {latency_ms:.2f}ms: {e}"
            )
            # Return empty list on failure so the rest of the multi-engine pipeline continues
            return []
