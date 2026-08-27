"""TRAKE module settings, read from the same `.env` as the core config.

Kept out of `app/core/config.py` on purpose: TRAKE is a self-contained
module bolted onto the shared retrieval pipeline, so its tuning knobs must
not widen the diff of a file every other feature also edits.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class TrakeSettings(BaseSettings):
    # LLM event decomposition: Vietnamese events + English visual variants.
    TRAKE_DECOMPOSE_ENABLED: bool = True
    TRAKE_DECOMPOSE_TIMEOUT_SECONDS: float = 12.0
    TRAKE_DECOMPOSE_MAX_TOKENS: int = 900
    # Per-event retrieval depth. Deeper than KIS because video-level voting
    # needs each event's list to reach the true video, not just rank-1.
    TRAKE_EVENT_TOP_K: int = 200
    TRAKE_EVENT_VISUAL_TOP_K: int = 200
    # How many candidate videos survive multi-event voting into DP alignment.
    TRAKE_MAX_VIDEOS: int = 8
    # Ranked sequence rows emitted (competition allows up to 100 per query).
    TRAKE_MAX_SEQUENCES: int = 100
    # Alternate DP paths kept per video before hedging.
    TRAKE_PATHS_PER_VIDEO: int = 3
    # Minimum separation between consecutive events, in seconds. Distinct
    # moments of one action are almost never inside the same second.
    TRAKE_MIN_GAP_SECONDS: float = 1.0
    # Whole-sequence frame offsets (hedges) appended at lower ranks. GT windows
    # are <10 frames wide, so +/- half-second shifts are cheap extra coverage.
    TRAKE_HEDGE_OFFSETS: list[int] = [-12, 12, -25, 25]
    # LLM sequence validation of top videos (annotation; reranks only on a
    # factual opening-frame anchor split).
    TRAKE_VALIDATE_ENABLED: bool = True
    TRAKE_VALIDATE_TOP_VIDEOS: int = 8
    TRAKE_VALIDATE_TIMEOUT_SECONDS: float = 15.0
    # Comparative lineup rerank: filmstrip composites of the head videos
    # judged side by side in ONE vision call (near-duplicate separation).
    TRAKE_LINEUP_ENABLED: bool = True
    TRAKE_LINEUP_TOP_VIDEOS: int = 5
    # Two-stage zoom frame refinement of the TOP video: yt-dlp fetches the
    # real frames around each event, a VLM pinpoints the exact instant.
    # Requires `node` and `ffmpeg`; disable for offline/no-network runs.
    TRAKE_REFINE_ENABLED: bool = True
    TRAKE_REFINE_TOP_VIDEOS: int = 1
    # Strip a leaked download-part letter from indexed ids ("L26e_V416" ->
    # "L26_V416"). Scoped to TRAKE so the shared candidate model is untouched.
    TRAKE_NORMALIZE_VIDEO_IDS: bool = True

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


trake_settings = TrakeSettings()
