"""Dynamic-programming temporal alignment over per-event candidate pools.

DP (not beam search) because the candidate space per video is small enough for
the exact optimum: O(N * M^2) with N events and M candidates per event. The
alignment maximizes per-event relevance under three temporal constraints:

1. Strict order: frame_1 < frame_2 < ... < frame_N (competition invariant).
2. Minimum gap: distinct moments of one action are >= `min_gap_frames` apart,
   so the sequence cannot collapse onto one burst of near-identical frames.
3. Soft gap decay: transitions are discounted by exp(-alpha * gap_seconds)
   so implausibly distant events are discouraged without a hard cutoff. The
   penalty is multiplicative on the incoming event's score, which keeps it on
   the same scale as the RRF scores regardless of their absolute magnitude —
   the fixed `weight * gap` term of the previous version silently dominated
   RRF scores (~0.01-0.1) on gaps beyond a few seconds.

`k_best_paths` returns up to K distinct high-scoring paths (best path plus
alternates through different final-event candidates). Under the competition's
best-in-top-k scoring, ranked alternates are free expected value.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from app.fusion.rrf import FusedCandidate

#: Default assumed frame rate when a candidate carries no pts timestamp.
DEFAULT_FPS = 25.0


class AlignedPath(BaseModel):
    frame_ids: list[int]
    score: float


def _candidate_seconds(cand: FusedCandidate) -> float | None:
    """Best-effort timestamp in seconds for gap computation."""
    ts = cand.candidate.timestamp
    if ts is not None:
        return float(ts)
    pts = cand.candidate.metadata.get("pts_time")
    if pts is not None:
        try:
            return float(pts)
        except (TypeError, ValueError):
            return None
    return None


class DynamicProgrammingTemporalAlignment:
    """Exact DP aligner producing the K best ordered event sequences."""

    def __init__(
        self,
        gap_decay_alpha: float = 0.02,
        min_gap_frames: int = 25,
        max_gap_seconds: float = 600.0,
    ):
        # exp(-0.02 * gap_s): ~0.98 at 1s, ~0.55 at 30s, ~0.30 at 60s.
        self.gap_decay_alpha = gap_decay_alpha
        self.min_gap_frames = min_gap_frames
        self.max_gap_seconds = max_gap_seconds

    def k_best_paths(
        self,
        event_pools: list[list[FusedCandidate]],
        k: int = 3,
    ) -> list[AlignedPath]:
        """Return up to `k` distinct aligned paths, best first.

        `event_pools[j]` holds event j's candidates WITH event-j-specific
        scores; pools may share frames (the DP's constraints keep the chosen
        frames ordered and separated).
        """
        if not event_pools or any(len(pool) == 0 for pool in event_pools):
            return []

        num_events = len(event_pools)

        if num_events == 1:
            ranked = sorted(
                event_pools[0], key=lambda c: c.fused_score, reverse=True
            )
            return [
                AlignedPath(
                    frame_ids=[c.candidate.frame_id], score=float(c.fused_score)
                )
                for c in ranked[:k]
            ]

        frames = [
            np.array([c.candidate.frame_id for c in pool], dtype=np.int64)
            for pool in event_pools
        ]
        scores = [
            np.array([c.fused_score for c in pool], dtype=np.float64)
            for pool in event_pools
        ]
        # Seconds per candidate; NaN when unknown (falls back to frames/fps).
        seconds = [
            np.array(
                [
                    s if (s := _candidate_seconds(c)) is not None else np.nan
                    for c in pool
                ],
                dtype=np.float64,
            )
            for pool in event_pools
        ]

        NEG = -1e12
        # dp[j][i]: best cumulative score of a valid path ending at candidate i
        # of event j. back[j][i]: argmax predecessor index in event j-1.
        dp: list[np.ndarray] = [scores[0].astype(np.float64)]
        back: list[np.ndarray] = [np.full(len(frames[0]), -1, dtype=np.int64)]

        for j in range(1, num_events):
            f_curr, f_prev = frames[j], frames[j - 1]
            gap_frames = f_curr[:, None] - f_prev[None, :]

            gap_secs = seconds[j][:, None] - seconds[j - 1][None, :]
            # Where either side lacks pts, derive seconds from the frame gap.
            gap_secs = np.where(
                np.isnan(gap_secs), gap_frames / DEFAULT_FPS, gap_secs
            )

            valid = (gap_frames >= self.min_gap_frames) & (
                gap_secs <= self.max_gap_seconds
            )
            decay = np.exp(-self.gap_decay_alpha * np.maximum(gap_secs, 0.0))
            transition = dp[j - 1][None, :] + scores[j][:, None] * decay
            transition = np.where(valid, transition, NEG)

            best_prev = np.argmax(transition, axis=1)
            best_score = transition[np.arange(len(f_curr)), best_prev]
            dp.append(best_score)
            back.append(
                np.where(best_score > NEG / 2, best_prev, -1).astype(np.int64)
            )

        def _backtrack(end_idx: int) -> list[int] | None:
            path = [0] * num_events
            idx = end_idx
            for j in range(num_events - 1, -1, -1):
                if idx < 0:
                    return None
                path[j] = int(frames[j][idx])
                idx = int(back[j][idx])
            return path

        # Best path plus alternates through distinct final-event candidates.
        order = np.argsort(dp[-1])[::-1]
        paths: list[AlignedPath] = []
        seen: set[tuple[int, ...]] = set()
        for end_idx in order:
            if dp[-1][end_idx] <= NEG / 2:
                break
            path = _backtrack(int(end_idx))
            if path is None:
                continue
            key = tuple(path)
            if key in seen:
                continue
            seen.add(key)
            paths.append(
                AlignedPath(frame_ids=path, score=float(dp[-1][end_idx]))
            )
            if len(paths) >= k:
                break
        return paths

    def align_events(
        self, event_candidates_per_step: list[list[FusedCandidate]]
    ) -> list[int]:
        """Backward-compatible single best path (empty list when infeasible)."""
        paths = self.k_best_paths(event_candidates_per_step, k=1)
        return paths[0].frame_ids if paths else []
