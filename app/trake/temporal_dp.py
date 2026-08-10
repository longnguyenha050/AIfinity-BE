import numpy as np
from pydantic import BaseModel

from app.fusion.rrf import FusedCandidate


class TemporalEventCandidate(BaseModel):
    event_order: int
    candidate: FusedCandidate


class DynamicProgrammingTemporalAlignment:
    """Vectorized NumPy Dynamic Programming solver for TRAKE event temporal alignment (DANTE baseline).
    Enforces frame_1 < frame_2 < ... < frame_N within the same video while minimizing temporal gap penalties.
    """

    def __init__(self, gap_penalty_weight: float = 0.0001, max_frame_gap: int = 3000):
        self.gap_penalty_weight = gap_penalty_weight
        self.max_frame_gap = max_frame_gap

    def align_events(
        self, event_candidates_per_step: list[list[FusedCandidate]]
    ) -> list[int]:
        """Align list of candidates per event step into optimal frame_ids sequence using vectorized NumPy DP."""
        if not event_candidates_per_step or any(
            len(step) == 0 for step in event_candidates_per_step
        ):
            return []

        num_events = len(event_candidates_per_step)

        # Handle single event edge case
        if num_events == 1:
            best_cand = max(event_candidates_per_step[0], key=lambda c: c.fused_score)
            return [best_cand.candidate.frame_id]

        # DP Table: dp[i][j] = (max_score, backpointer_index)
        dp: list[list[tuple[float, int]]] = []

        # Step 0 initialization
        step0_dp = [(c.fused_score, -1) for c in event_candidates_per_step[0]]
        dp.append(step0_dp)

        # Forward DP pass using NumPy vectorization
        for i in range(1, num_events):
            curr_cands = event_candidates_per_step[i]
            prev_cands = event_candidates_per_step[i - 1]

            f_curr = np.array(
                [c.candidate.frame_id for c in curr_cands], dtype=np.float32
            )
            f_prev = np.array(
                [c.candidate.frame_id for c in prev_cands], dtype=np.float32
            )
            prev_scores = np.array([entry[0] for entry in dp[i - 1]], dtype=np.float32)
            curr_scores = np.array(
                [c.fused_score for c in curr_cands], dtype=np.float32
            )

            # Compute matrix of frame gaps: shape (len(curr), len(prev))
            gaps = f_curr[:, None] - f_prev[None, :]

            # Valid transitions mask: f_prev < f_curr and gap <= max_frame_gap
            valid_mask = (gaps > 0) & (gaps <= self.max_frame_gap)

            # Score matrix: prev_scores[k] + curr_score[j] - gap_penalty * gap
            scores_matrix = (
                prev_scores[None, :]
                + curr_scores[:, None]
                - (self.gap_penalty_weight * gaps)
            )
            scores_matrix[
                ~valid_mask
            ] = -1e9  # Mask invalid transitions with very low score

            curr_step_dp: list[tuple[float, int]] = []
            for j in range(len(curr_cands)):
                best_k = int(np.argmax(scores_matrix[j]))
                best_s = float(scores_matrix[j, best_k])

                if best_s < -1e5:
                    # Fallback if no valid preceding frame exists
                    curr_step_dp.append((-1e6 + j, 0))
                else:
                    curr_step_dp.append((best_s, best_k))

            dp.append(curr_step_dp)

        # Find best candidate index at final event step
        last_step_scores = [entry[0] for entry in dp[-1]]
        best_last_idx = max(
            range(len(last_step_scores)), key=lambda idx: last_step_scores[idx]
        )

        # Backtrack optimal frame_ids sequence
        aligned_frames: list[int] = [0] * num_events
        curr_idx = best_last_idx

        for i in range(num_events - 1, -1, -1):
            cand = event_candidates_per_step[i][curr_idx]
            aligned_frames[i] = cand.candidate.frame_id
            curr_idx = dp[i][curr_idx][1]

        return aligned_frames
