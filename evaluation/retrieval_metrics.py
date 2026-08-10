class RetrievalMetrics:
    """Calculates Recall@K and MRR metrics for evaluation."""

    @staticmethod
    def recall_at_k(
        retrieved_keyframes: list[tuple[str, int]],
        gt_video: str,
        gt_start_frame: int,
        gt_end_frame: int,
        k: int,
    ) -> float:
        top_k = retrieved_keyframes[:k]
        for vid, fid in top_k:
            if vid == gt_video and gt_start_frame <= fid <= gt_end_frame:
                return 1.0
        return 0.0

    @staticmethod
    def mrr(
        retrieved_keyframes: list[tuple[str, int]],
        gt_video: str,
        gt_start_frame: int,
        gt_end_frame: int,
    ) -> float:
        for rank, (vid, fid) in enumerate(retrieved_keyframes, start=1):
            if vid == gt_video and gt_start_frame <= fid <= gt_end_frame:
                return 1.0 / rank
        return 0.0
