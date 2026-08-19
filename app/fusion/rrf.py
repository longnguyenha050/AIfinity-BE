from pydantic import BaseModel, Field

from app.core.constants import RRF_K_CONSTANT
from app.domain.candidate import Candidate
from app.retrieval.registry import RetrievalTrace


class FusedCandidate(BaseModel):
    """Candidate after RRF fusion with detailed source rank and score tracking."""

    candidate: Candidate
    fused_score: float
    source_ranks: dict[str, int] = Field(default_factory=dict)
    source_scores: dict[str, float] = Field(default_factory=dict)


DEFAULT_WEIGHTS: dict[str, float] = {
    "visual": 1.0,
    "caption_qwen": 1.0,
    "caption_caption": 1.0,
    "caption_scene": 1.0,
    "caption_actions": 1.0,
    "caption_relations": 1.0,
    "caption_unique_clues": 1.0,
    "caption": 1.0,  # legacy/custom CaptionEngine fallback
    "ocr": 1.0,
    "asr": 1.0,
    "object": 1.0,
}


class RRFFusion:
    """Reciprocal Rank Fusion (RRF) engine with k=60 constant."""

    def __init__(
        self,
        rrf_k: int = RRF_K_CONSTANT,
        weights: dict[str, float] | None = None,
    ):
        self.rrf_k = rrf_k
        self.weights = weights or DEFAULT_WEIGHTS

    def fuse(self, trace: RetrievalTrace, top_k: int = 50) -> list[FusedCandidate]:
        """Merge retrieval candidates from trace using weighted RRF formula."""
        # Key: (video_id, frame_id) -> dict accumulator
        fused_map: dict[tuple[str, int], dict] = {}

        source_map: dict[str, list[Candidate]] = {
            "visual": trace.visual,
            "caption_qwen": trace.caption_qwen,
            "caption_caption": trace.caption_caption,
            "caption_scene": trace.caption_scene,
            "caption_actions": trace.caption_actions,
            "caption_relations": trace.caption_relations,
            "caption_unique_clues": trace.caption_unique_clues,
            "caption": trace.caption,
            "ocr": trace.ocr,
            "asr": trace.asr,
            "object": trace.object,
        }

        for source_type, candidates in source_map.items():
            w = self.weights.get(source_type, 1.0)
            for cand in candidates:
                key = (cand.video_id, cand.frame_id)
                if key not in fused_map:
                    fused_map[key] = {
                        "primary_candidate": cand,
                        "rrf_score": 0.0,
                        "source_ranks": {},
                        "source_scores": {},
                    }

                # Formula: sum(weight / (k + rank))
                score_contrib = w / (self.rrf_k + cand.rank)
                fused_map[key]["rrf_score"] += score_contrib
                fused_map[key]["source_ranks"][source_type] = cand.rank
                fused_map[key]["source_scores"][source_type] = cand.score

        # Convert to list of FusedCandidate
        fused_list: list[FusedCandidate] = []
        for entry in fused_map.values():
            fc = FusedCandidate(
                candidate=entry["primary_candidate"],
                fused_score=round(entry["rrf_score"], 6),
                source_ranks=entry["source_ranks"],
                source_scores=entry["source_scores"],
            )
            fused_list.append(fc)

        # Stable sort by fused_score descending
        fused_list.sort(key=lambda x: x.fused_score, reverse=True)
        return fused_list[:top_k]
