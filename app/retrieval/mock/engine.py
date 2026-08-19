import hashlib

from app.domain.candidate import Candidate, create_candidate
from app.domain.enums import SearchEngineType
from app.domain.retrieval import SearchInput
from app.retrieval.base import RetrievalEngine


def generate_mock_candidates(
    query_str: str, source: SearchEngineType, top_k: int = 10
) -> list[Candidate]:
    """Generate deterministic mock candidates using query string hash."""
    hasher = hashlib.sha256(f"{query_str}_{source.value}".encode())
    digest = hasher.hexdigest()

    candidates: list[Candidate] = []
    num_results = min(top_k, 10)

    for i in range(num_results):
        # Derive video_id and frame_id deterministically from hash slice
        video_num = (int(digest[i * 2 : (i + 1) * 2], 16) % 20) + 1
        video_id = f"L{video_num:02d}_V{video_num:03d}"
        frame_id = ((int(digest[(i + 2) * 2 : (i + 3) * 2], 16) * 50) % 3000) + 100
        score = max(0.5, round(0.99 - (i * 0.04), 3))

        cand = create_candidate(
            video_id=video_id,
            frame_id=frame_id,
            source=source,
            score=score,
            rank=i + 1,
            timestamp=float(frame_id / 25.0),
            metadata={"mock": True, "query_hash": digest[:8]},
        )
        candidates.append(cand)

    return candidates


class MockVisualEngine(RetrievalEngine):
    engine_type = SearchEngineType.VISUAL

    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        q_text = query.retrieval_query or (
            query.visual_queries[0] if query.visual_queries else "visual_default"
        )
        return generate_mock_candidates(q_text, self.engine_type, top_k)


class MockCaptionEngine(RetrievalEngine):
    engine_type = SearchEngineType.CAPTION

    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        q_text = query.retrieval_query or "caption_default"
        return generate_mock_candidates(q_text, self.engine_type, top_k)


class MockOCREngine(RetrievalEngine):
    engine_type = SearchEngineType.OCR

    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        kw = " ".join(query.keywords) if query.keywords else query.retrieval_query
        return generate_mock_candidates(f"ocr_{kw}", self.engine_type, top_k)


class MockASREngine(RetrievalEngine):
    engine_type = SearchEngineType.ASR

    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        kw = " ".join(query.keywords) if query.keywords else query.retrieval_query
        return generate_mock_candidates(f"asr_{kw}", self.engine_type, top_k)


class MockObjectEngine(RetrievalEngine):
    engine_type = SearchEngineType.OBJECT

    async def _execute_search(self, query: SearchInput, top_k: int) -> list[Candidate]:
        kw = " ".join(query.keywords) if query.keywords else query.retrieval_query
        return generate_mock_candidates(f"object_{kw}", self.engine_type, top_k)
