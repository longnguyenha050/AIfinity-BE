from app.domain.candidate import Candidate, create_candidate
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.base import RetrievalEngine
from app.retrieval.mock.engine import MockVisualEngine
from app.retrieval.visual.encoder import ClipEncoder, VisionTextEncoder
from app.retrieval.visual.faiss_index import FAISSIndex


class VisualEngine(RetrievalEngine):
    engine_type = SearchEngineType.VISUAL

    def __init__(
        self,
        encoder: VisionTextEncoder | None = None,
        faiss_index: FAISSIndex | None = None,
    ):
        self.encoder = encoder or ClipEncoder()
        self.faiss_index = faiss_index or FAISSIndex()
        self.mock_fallback = MockVisualEngine()
        self._index_ready = self.faiss_index.load()

    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        if not self._index_ready:
            return await self.mock_fallback.search(query, top_k)

        search_text = query.retrieval_query or (
            query.visual_queries[0] if query.visual_queries else ""
        )
        query_vec = await self.encoder.encode_text(search_text)

        matches = self.faiss_index.search(query_vec, top_k=top_k)
        if not matches:
            return await self.mock_fallback.search(query, top_k)

        candidates: list[Candidate] = []
        for m in matches:
            cand = create_candidate(
                video_id=m.get("video_id", "V000"),
                frame_id=m.get("frame_id", 0),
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
