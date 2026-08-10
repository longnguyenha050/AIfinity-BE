from app.domain.query import ParsedQuery
from app.fusion.rrf import FusedCandidate


def should_use_vlm(
    parsed_query: ParsedQuery,
    fused_candidates: list[FusedCandidate],
    delta_threshold: float = 0.005,
) -> bool:
    """Deterministic adaptive router deciding if VLM reranking is required."""
    # Condition 1: Explicit spatial relations or VLM rerank flag set by Query Understanding
    if parsed_query.spatial_relations or parsed_query.need_vlm_rerank:
        return True

    # Condition 2: Multiple entities or temporal relations present
    if len(parsed_query.entities) > 1 or parsed_query.temporal_relations:
        return True

    # Condition 3: Top candidate scores are very close (ambiguous ranking)
    if len(fused_candidates) >= 5:
        top1_score = fused_candidates[0].fused_score
        top5_score = fused_candidates[4].fused_score
        if (top1_score - top5_score) < delta_threshold:
            return True

    return False
