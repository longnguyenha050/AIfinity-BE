"""Comparative lineup rerank: filmstrip composites judged side by side.

Why this exists (measured 26/8): per-video LLM validation scored candidates in
ISOLATION and confidently ranked a wrong near-duplicate 8/10 over the true
video — five battered-asparagus stills all look alike. Two changes fix the
task for the model:

1. Evidence becomes a FILMSTRIP — one composite image of evenly spaced
   keyframes per candidate — so the judge sees each video's progression, not
   three stills a noisy ranker picked.
2. Judgment becomes COMPARATIVE — all candidates in ONE call, ranked against
   each other with per-stage panel citations. Models separate near-duplicates
   far better with the contrast in front of them than with absolute scores.

The verdict only reorders the already-aligned head; every row stays in the
answer list, so a wrong verdict cannot lose a video retrieval found. Verdicts
are cached (module level) so identical re-runs stay deterministic. Panel
citations map back to real keyframes and are emitted as bonus frame rows.
"""

from __future__ import annotations

import asyncio
import base64
import io

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.logging import logger
from app.keyframes.remote_store import fetch_remote_keyframe
from app.retrieval.base import EngineTraceInfo
from app.trake import disk_cache
from app.trake.decomposer import TRAKEEvent

LINEUP_SYSTEM_PROMPT = """You judge a police-style LINEUP of candidate videos for a Vietnamese video-search query (AIC 2026 TRAKE).

You receive the ordered event list and, per candidate video, ONE composite filmstrip image: numbered panels of evenly spaced frames in temporal order.

Return TRAKELineup JSON:
- candidates: one entry PER candidate, in the order presented:
  - video_id: copied exactly.
  - stage_panels: for each event IN ORDER, the panel number that best shows that specific stage, or -1 if no panel shows it.
  - evidence: one short phrase naming the visually distinctive detail that supports or rules out this candidate (colors, ingredients, props, venue).
  - subject_observed: when a subject with required attributes is stated, describe the subject AS SEEN in this candidate's filmstrip — its actual colors/attributes, looking at the whole body AND the head/trim. Perception only; do not compare candidates here.
  - subject_match: true ONLY if subject_observed carries EVERY required attribute. A yellow lion with a RED head is NOT "a yellow, black and white lion" — one wrong or missing attribute means false.
- ranking: ALL candidate video_ids ordered best-first by how well the whole ordered sequence — with the query's exact details — appears in that video.

Rules: judge by comparing candidates AGAINST EACH OTHER; exact attributes in the query (a specific color, a wrapped ingredient, a named object) outrank generic topical similarity. A candidate missing a required attribute ranks below one that has it, even if its actions look complete."""


class LineupCandidate(BaseModel):
    video_id: str
    stage_panels: list[int] = Field(default_factory=list)
    evidence: str = ""
    # What the subject actually looks like in THIS candidate's filmstrip
    # (colors, clothing, count) — perception only, no comparison.
    subject_observed: str = ""
    # Strict: does the observed subject carry EVERY required attribute?
    subject_match: bool = True


class TRAKELineup(BaseModel):
    candidates: list[LineupCandidate] = Field(default_factory=list)
    ranking: list[str] = Field(default_factory=list)


#: Cached verdicts keyed by (model, query digest, candidate tuple) — workflow
#: objects are request-scoped and provider `seed` is not reliably honored.
_LINEUP_CACHE: dict[tuple, TRAKELineup] = {}
_LINEUP_CACHE_MAX = 200

#: Filmstrip geometry: 12 panels, 3 rows x 4 cols, 320px tiles.
_PANELS = 12
_COLS = 4
_TILE_W, _TILE_H = 320, 180
_LABEL_H = 16


async def build_filmstrip(
    qdrant_index, video_id: str
) -> tuple[bytes | None, list[tuple[int, int]]]:
    """One composite JPEG of `_PANELS` evenly spaced keyframes.

    Returns (jpeg_bytes, panel_map) where panel_map[i] = (frame_id,
    keyframe_index) for panel i+1, so a cited panel maps back to a frame.
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:  # pragma: no cover - pillow is a hard dep of lineup
        logger.warning("pillow not installed; lineup filmstrips unavailable")
        return None, []
    if qdrant_index is None:
        return None, []
    try:
        points = await qdrant_index.get_video_keyframes(video_id, limit=2000)
    except Exception as exc:  # noqa: BLE001 - advisory evidence only
        logger.warning(f"Lineup keyframe listing failed for {video_id}: {exc}")
        return None, []
    pairs = sorted(
        (int(p["frame_id"]), int(p["keyframe_index"]))
        for p in points
        if p.get("frame_id") is not None and p.get("keyframe_index") is not None
    )
    if not pairs:
        return None, []
    step = max(1, len(pairs) // _PANELS)
    chosen = pairs[::step][:_PANELS]

    async def _fetch(pair: tuple[int, int]) -> bytes | None:
        return await fetch_remote_keyframe(video_id, pair[0], pair[1])

    blobs = await asyncio.gather(*[_fetch(p) for p in chosen])

    rows = -(-len(chosen) // _COLS)
    sheet = Image.new(
        "RGB", (_COLS * _TILE_W, rows * (_TILE_H + _LABEL_H)), "black"
    )
    draw = ImageDraw.Draw(sheet)
    panel_map: list[tuple[int, int]] = []
    for i, (pair, blob) in enumerate(zip(chosen, blobs)):
        x = (i % _COLS) * _TILE_W
        y = (i // _COLS) * (_TILE_H + _LABEL_H)
        if blob:
            try:
                tile = Image.open(io.BytesIO(blob)).convert("RGB")
                tile = tile.resize((_TILE_W, _TILE_H))
                sheet.paste(tile, (x, y))
            except OSError as exc:
                # One unreadable tile stays black; the strip is still usable.
                logger.debug(f"lineup: tile {video_id}/{pair[0]} unusable: {exc}")
        draw.text(
            (x + 4, y + _TILE_H + 2),
            f"panel {i + 1} | frame {pair[0]}",
            fill="yellow",
        )
        panel_map.append(pair)
    out = io.BytesIO()
    sheet.save(out, format="JPEG", quality=82)
    return out.getvalue(), panel_map


class LineupJudge:
    """One comparative vision call over all candidates' filmstrips."""

    def __init__(self, client: AsyncOpenAI | None = None, qdrant_index=None):
        self.client = client
        self.qdrant_index = qdrant_index
        self.model = settings.AZURE_FOUNDRY_DEPLOYMENT
        self._last_trace: EngineTraceInfo | None = None
        #: video_id -> panel_map from the last judged lineup.
        self.panel_maps: dict[str, list[tuple[int, int]]] = {}

    async def judge(
        self,
        raw_query: str,
        events: list[TRAKEEvent],
        video_ids: list[str],
        subject: str = "",
    ) -> TRAKELineup | None:
        if not self.client or not self.qdrant_index or len(video_ids) < 2:
            self._last_trace = EngineTraceInfo(
                engine="trake_lineup",
                retrieval_mode="disabled",
                fallback_reason="needs LLM client, qdrant and >=2 candidates",
            )
            return None

        strips = await asyncio.gather(
            *[build_filmstrip(self.qdrant_index, vid) for vid in video_ids]
        )
        content: list[dict] = []
        lines = []
        if subject.strip():
            lines.append(
                f"Subject with REQUIRED attributes: {subject.strip()}"
            )
        lines.append("Ordered events to locate:")
        for idx, event in enumerate(events, start=1):
            lines.append(f"{idx}. {event.vi} (EN: {event.en})")
        lines.append(f"Candidates in presentation order: {', '.join(video_ids)}")
        content.append({"type": "text", "text": "\n".join(lines)})

        judged_ids: list[str] = []
        self.panel_maps = {}
        for vid, (blob, panel_map) in zip(video_ids, strips):
            if not blob:
                continue
            judged_ids.append(vid)
            self.panel_maps[vid] = panel_map
            encoded = base64.b64encode(blob).decode("utf-8")
            content.append(
                {"type": "text", "text": f"Filmstrip for candidate {vid}:"}
            )
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{encoded}",
                        "detail": "high",
                    },
                }
            )
        if len(judged_ids) < 2:
            self._last_trace = EngineTraceInfo(
                engine="trake_lineup",
                retrieval_mode="error",
                fallback_reason="fewer than 2 filmstrips could be built",
            )
            return None

        cache_key = (
            self.model,
            raw_query.strip(),
            subject.strip(),
            tuple(judged_ids),
            tuple(e.vi for e in events),
        )
        cached = _LINEUP_CACHE.get(cache_key)
        if cached is None:
            stored = disk_cache.get("lineup", cache_key)
            if stored is not None:
                cached = TRAKELineup(**stored)
                _LINEUP_CACHE[cache_key] = cached
        if cached is not None:
            self._last_trace = EngineTraceInfo(
                engine="trake_lineup",
                retrieval_mode="live",
                database="cache",
                result_count=len(cached.ranking),
                images_sent=len(judged_ids),
            )
            return cached

        request_options: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": LINEUP_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "response_format": TRAKELineup,
            "max_completion_tokens": 900,
            "timeout": 40.0,
        }
        if self.model.startswith("gpt-5"):
            request_options["reasoning_effort"] = "none"
        else:
            request_options["temperature"] = 0
        request_options["seed"] = 42

        try:
            response = await self.client.beta.chat.completions.parse(
                **request_options  # type: ignore[arg-type]
            )
            lineup = response.choices[0].message.parsed
            if not isinstance(lineup, TRAKELineup) or not lineup.ranking:
                raise ValueError("empty lineup parse")
        except Exception as exc:  # noqa: BLE001 - lineup is advisory
            logger.warning(f"TRAKE lineup judgment failed: {exc}")
            self._last_trace = EngineTraceInfo(
                engine="trake_lineup",
                retrieval_mode="error",
                fallback_reason=str(exc)[:200],
                images_sent=len(judged_ids),
            )
            return None

        # Only known candidates count; unknown ids from the model are dropped.
        lineup.ranking = [v for v in lineup.ranking if v in judged_ids]
        if len(_LINEUP_CACHE) >= _LINEUP_CACHE_MAX:
            _LINEUP_CACHE.pop(next(iter(_LINEUP_CACHE)))
        _LINEUP_CACHE[cache_key] = lineup
        disk_cache.put("lineup", cache_key, lineup.model_dump())
        self._last_trace = EngineTraceInfo(
            engine="trake_lineup",
            retrieval_mode="live",
            database=f"llm:{self.model}",
            result_count=len(lineup.ranking),
            images_sent=len(judged_ids),
            query_used=" > ".join(lineup.ranking[:5]),
        )
        logger.info(
            f"TRAKE lineup ranking: {lineup.ranking} "
            f"({[c.evidence for c in lineup.candidates][:5]})"
        )
        return lineup
