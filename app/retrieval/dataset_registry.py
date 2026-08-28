from __future__ import annotations

import httpx

from app.core.config import settings
from app.domain.query import Language
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.visual.qdrant_index import QdrantIndex


class DatasetRegistry:
    """Own the language-specific retrieval clients used by one application."""

    def __init__(self, http_client: httpx.AsyncClient | None = None) -> None:
        self._es = {
            language: ElasticsearchIndex(index_name=settings.es_index_for(language))
            for language in ("vi", "en")
        }
        self._qdrant = {
            language: QdrantIndex(
                collection_name=settings.qdrant_collection_for(language),
                http_client=http_client,
            )
            for language in ("vi", "en")
        }

    def get_es(self, language: Language) -> ElasticsearchIndex:
        return self._es[language]

    def get_qdrant(self, language: Language) -> QdrantIndex:
        return self._qdrant[language]

    async def close(self) -> None:
        for index in self._es.values():
            await index.close()
