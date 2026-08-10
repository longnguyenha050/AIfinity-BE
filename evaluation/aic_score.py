from evaluation.retrieval_metrics import RetrievalMetrics


def calculate_aic_score(
    retrieved_keyframes: list[tuple[str, int]],
    gt_video: str,
    gt_start_frame: int,
    gt_end_frame: int,
) -> dict[str, float]:
    """Calculate official AIC score: mean(R@1, R@5, R@20, R@50, R@100)."""
    r1 = RetrievalMetrics.recall_at_k(
        retrieved_keyframes, gt_video, gt_start_frame, gt_end_frame, 1
    )
    r5 = RetrievalMetrics.recall_at_k(
        retrieved_keyframes, gt_video, gt_start_frame, gt_end_frame, 5
    )
    r20 = RetrievalMetrics.recall_at_k(
        retrieved_keyframes, gt_video, gt_start_frame, gt_end_frame, 20
    )
    r50 = RetrievalMetrics.recall_at_k(
        retrieved_keyframes, gt_video, gt_start_frame, gt_end_frame, 50
    )
    r100 = RetrievalMetrics.recall_at_k(
        retrieved_keyframes, gt_video, gt_start_frame, gt_end_frame, 100
    )
    mrr_val = RetrievalMetrics.mrr(
        retrieved_keyframes, gt_video, gt_start_frame, gt_end_frame
    )

    aic_score = (r1 + r5 + r20 + r50 + r100) / 5.0

    return {
        "recall@1": r1,
        "recall@5": r5,
        "recall@20": r20,
        "recall@50": r50,
        "recall@100": r100,
        "mrr": mrr_val,
        "aic_score": round(aic_score, 4),
    }
