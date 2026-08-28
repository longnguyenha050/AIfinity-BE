"""TRAKE-owned retrieval engines injected into the shared runner.

`VisualEngine` searches a single phrasing (`visual_queries[0]`). TRAKE
generates an English translation AND a variant per event, and one phrasing
routinely misses a scene the other catches. Rather than change the shared
engine — which KIS and QA also run — TRAKE subclasses it and fuses its own
phrasings by rank, then injects the subclass into its own runner.
"""

from __future__ import annotations

from app.core.constants import RRF_K_CONSTANT
from app.domain.candidate import Candidate
from app.domain.retrieval import SearchInput
from app.retrieval.visual.engine import VisualEngine

#: Cap on phrasings per event: each one costs an embed call plus a Qdrant
#: query, and the third variant adds little beyond the first two.
MAX_PHRASINGS = 3


class MultiQueryVisualEngine(VisualEngine):
    """Visual search over every provided phrasing, merged with RRF."""

    async def _execute_search(
        self, query: SearchInput, top_k: int
    ) -> list[Candidate]:
        phrasings: list[str] = []
        for text in query.visual_queries or []:
            normalized = text.strip()
            if normalized and normalized not in phrasings:
                phrasings.append(normalized)

        if len(phrasings) <= 1:
            return await super()._execute_search(query, top_k)

        per_phrasing: list[list[Candidate]] = []
        for text in phrasings[:MAX_PHRASINGS]:
            single = query.model_copy(update={"visual_queries": [text]})
            per_phrasing.append(await super()._execute_search(single, top_k))

        scores: dict[tuple[str, int], float] = {}
        best: dict[tuple[str, int], Candidate] = {}
        for candidates in per_phrasing:
            for rank, cand in enumerate(candidates, start=1):
                key = (cand.video_id, cand.frame_id)
                scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K_CONSTANT + rank)
                best.setdefault(key, cand)

        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        merged: list[Candidate] = []
        for rank, (key, score) in enumerate(ordered[:top_k], start=1):
            merged.append(best[key].model_copy(update={"rank": rank, "score": score}))
        return merged
