from app.core.logging import logger
from app.domain.candidate import Candidate, create_candidate
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.base import RetrievalEngine
from app.retrieval.visual.encoder import RemoteSiglipEncoder, VisionTextEncoder
from app.retrieval.visual.qdrant_index import QdrantIndex


class VisualEngine(RetrievalEngine):
    engine_type = SearchEngineType.VISUAL

    def __init__(
        self,
        encoder: VisionTextEncoder | None = None,
        qdrant_index: QdrantIndex | None = None,
    ):
        self.encoder = encoder or RemoteSiglipEncoder()
        self.qdrant_index = qdrant_index or QdrantIndex()

    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        search_text = (
            query.visual_queries[0]
            if (query.visual_queries and query.visual_queries[0])
            else query.retrieval_query
        )

        if not search_text:
            logger.warning("VisualEngine search text is empty, returning no candidates")
            return []
        logger.debug("VisualEngine executing remote search")
        query_vec = await self.encoder.encode_text(search_text)
        matches = await self.qdrant_index.search(query_vec, top_k=top_k)
        if not matches:
            logger.info("VisualEngine Qdrant returned 0 matches")
            return []

        candidates: list[Candidate] = []
        for m in matches:
            cand = create_candidate(
                video_id=m["video_id"],
                frame_id=m["frame_id"],
                source=self.engine_type,
                score=m.get("score", 0.0),
                rank=m.get("rank", 1),
                keyframe_id=m.get("keyframe_id"),
                timestamp=m.get("timestamp"),
                image_path=m.get("image_path"),
                metadata=m,
            )
            candidates.append(cand)

        return candidates
