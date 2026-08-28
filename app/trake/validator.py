"""LLM validation of candidate TRAKE sequences, at the level a model can judge.

Frame-level instant discrimination ("is the foot *just now* leaving the
ground?") is beyond current models — 2026 multi-event grounding benchmarks put
the best agentic systems near 16% F1. Whether a VIDEO plausibly contains the
whole ordered sequence is a question they answer well, and under TRAKE scoring
the video is the hard gate (wrong video = 0 regardless of frames). So the
validator spends its budget re-ordering the top candidate videos, never on
adjusting frames.

Evidence per video: each event's best-aligned candidate with its indexed
caption/OCR/object text (already carried in candidate metadata from Qdrant/ES)
plus the keyframe image when the local WebP store resolves it. Failure or
timeout leaves the voting order untouched — validation may only refine, never
break, retrieval.
"""

from __future__ import annotations

import asyncio
import base64
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.logging import logger
from app.fusion.rrf import FusedCandidate
from app.keyframes.local_store import resolve_local_keyframe
from app.keyframes.remote_store import fetch_remote_keyframe
from app.qa.service import _encode_image_to_data_url
from app.retrieval.base import EngineTraceInfo
from app.trake import disk_cache
from app.trake.decomposer import TRAKEEvent
from app.trake.settings import trake_settings

VALIDATE_SYSTEM_PROMPT = """You judge whether ONE candidate video contains a described ORDERED sequence of events (AIC 2026 TRAKE).

You receive the event list and, per event, the best-matching frame's evidence: indexed caption/OCR/object text and possibly the frame image.

Return TRAKEValidation JSON:
- subject_match: true only if the evidence shows the described subject INCLUDING its distinguishing attributes (colors, clothing, count). A yellow-red lion is NOT "a yellow, black and white lion" — attribute mismatch means false. Judge only events that involve the subject.
- anchor_match: when the prompt states the video OPENS with a described shot and shows the actual opening frames, true only if those opening frames match the description. null when no opening shot is stated. anchor_match=true is strong evidence FOR this video; false is strong evidence AGAINST it (cap sequence_score at 3).
- event_present: for each event IN ORDER, true only if the evidence plausibly shows that specific moment (right action, right stage).
- sequence_score: 0-10 overall confidence that this video contains the WHOLE sequence in the stated order, performed by the described subject. If subject_match is false, score at most 2 — the right actions by the wrong subject is the wrong video.
- reason: one short sentence.

Judge only from the provided evidence. Do not reward generic topical similarity."""


class TRAKEValidation(BaseModel):
    subject_match: bool = True
    # When the query pins a shot to the video's opening, whether this video's
    # actual first frames match that description.
    anchor_match: bool | None = None
    event_present: list[bool] = Field(default_factory=list)
    sequence_score: float = 0.0
    reason: str = ""


#: Verdict cache keyed by the full validation input. MODULE level (workflow
#: objects are request-scoped): identical re-runs must not reshuffle the
#: validated head, and `seed` is not reliably honored by the provider.
_VALIDATION_CACHE: dict[tuple, TRAKEValidation] = {}
_VALIDATION_CACHE_MAX = 500


class SequenceValidator:
    """Parallel per-video sequence validation with strict failure isolation."""

    def __init__(self, client: AsyncOpenAI | None = None, qdrant_index=None):
        self.client = client
        self.qdrant_index = qdrant_index
        self.model = settings.AZURE_FOUNDRY_DEPLOYMENT
        self._last_trace: EngineTraceInfo | None = None

    async def _opening_frames(self, video_id: str) -> list[tuple[int, int]]:
        """The video's first two keyframes as (frame_id, keyframe_index)."""
        if self.qdrant_index is None:
            return []
        try:
            points = await self.qdrant_index.get_video_keyframes(
                video_id, limit=2000
            )
        except Exception as exc:  # noqa: BLE001 - advisory evidence only
            logger.debug(f"Opening-frame lookup failed for {video_id}: {exc}")
            return []
        pairs = sorted(
            (int(p["frame_id"]), int(p["keyframe_index"]))
            for p in points
            if p.get("frame_id") is not None and p.get("keyframe_index") is not None
        )
        return pairs[:2]

    async def validate_videos(
        self,
        events: list[TRAKEEvent],
        videos: list[tuple[str, list[FusedCandidate]]],
        subject: str = "",
        opening_anchor: str = "",
    ) -> dict[str, TRAKEValidation]:
        """Validate `videos` = [(video_id, one best candidate per event)]."""
        if not trake_settings.TRAKE_VALIDATE_ENABLED or not self.client or not videos:
            self._last_trace = EngineTraceInfo(
                engine="trake_validator",
                retrieval_mode="disabled",
                fallback_reason=None if videos else "no candidate videos",
            )
            return {}

        tasks = [
            asyncio.wait_for(
                self._validate_one(
                    events, video_id, event_best, subject, opening_anchor
                ),
                timeout=trake_settings.TRAKE_VALIDATE_TIMEOUT_SECONDS,
            )
            for video_id, event_best in videos
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        validations: dict[str, TRAKEValidation] = {}
        images_sent = 0
        errors: list[str] = []
        for (video_id, _), result in zip(videos, results):
            if isinstance(result, Exception):
                errors.append(f"{video_id}: {result}")
                continue
            validation, n_images = result
            validations[video_id] = validation
            images_sent += n_images

        self._last_trace = EngineTraceInfo(
            engine="trake_validator",
            retrieval_mode="live" if validations else "error",
            database=f"llm:{self.model}",
            result_count=len(validations),
            images_sent=images_sent,
            fallback_reason="; ".join(errors)[:300] if errors else None,
        )
        return validations

    async def _validate_one(
        self,
        events: list[TRAKEEvent],
        video_id: str,
        event_best: list[FusedCandidate],
        subject: str = "",
        opening_anchor: str = "",
    ) -> tuple[TRAKEValidation, int]:
        blocks: list[dict[str, Any]] = []
        lines = [f"Candidate video: {video_id}"]
        if subject.strip():
            lines.append(
                f"Subject (verify attributes exactly): {subject.strip()}"
            )
        images_sent = 0

        # "The video BEGINS with <shot>" is a checkable positional fact: show
        # the model this video's actual first frames next to the description.
        if opening_anchor.strip():
            lines.append(
                "The query states the video OPENS with this shot: "
                f"{opening_anchor.strip()}. The video's actual first frames "
                "follow — set anchor_match accordingly (a matching shot "
                "elsewhere in the video does NOT count)."
            )
            for frame_id, keyframe_index in await self._opening_frames(video_id):
                remote_bytes = await fetch_remote_keyframe(
                    video_id, frame_id, keyframe_index
                )
                if remote_bytes:
                    images_sent += 1
                    encoded = base64.b64encode(remote_bytes).decode("utf-8")
                    blocks.append(
                        {
                            "type": "text",
                            "text": f"Actual opening frame {frame_id}:",
                        }
                    )
                    blocks.append(
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/webp;base64,{encoded}",
                                "detail": "low",
                            },
                        }
                    )

        lines.append("Events in required order:")

        for idx, (event, cand) in enumerate(zip(events, event_best), start=1):
            lines.append(f"{idx}. {event.vi} (EN: {event.en})")
            meta = cand.candidate.metadata or {}
            evidence = [
                f"   evidence frame {cand.candidate.frame_id}"
                + (f" @{meta.get('pts_time')}s" if meta.get("pts_time") else "")
            ]
            if meta.get("caption"):
                evidence.append(f"   caption: {str(meta['caption'])[:400]}")
            if meta.get("ocr"):
                evidence.append(f"   ocr: {str(meta['ocr'])[:150]}")
            if meta.get("object"):
                evidence.append(f"   objects: {str(meta['object'])[:150]}")
            lines.extend(evidence)

            raw_keyframe_index = meta.get("keyframe_index")
            try:
                local_index = (
                    int(raw_keyframe_index)
                    if raw_keyframe_index is not None
                    else cand.candidate.frame_id
                )
            except (TypeError, ValueError):
                local_index = cand.candidate.frame_id
            local_file = resolve_local_keyframe(
                video_id=video_id, frame_id=local_index
            )
            data_url = _encode_image_to_data_url(local_file) if local_file else None
            if data_url is None:
                remote_bytes = await fetch_remote_keyframe(
                    video_id, cand.candidate.frame_id, meta.get("keyframe_index")
                )
                if remote_bytes:
                    encoded = base64.b64encode(remote_bytes).decode("utf-8")
                    data_url = f"data:image/webp;base64,{encoded}"
            if data_url:
                images_sent += 1
                blocks.append(
                    {"type": "text", "text": f"Frame image for event {idx}:"}
                )
                blocks.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url, "detail": "low"},
                    }
                )

        prompt_text = "\n".join(lines)
        content: Any = (
            [{"type": "text", "text": prompt_text}, *blocks] if blocks else prompt_text
        )

        request_options: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": VALIDATE_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "response_format": TRAKEValidation,
            "max_completion_tokens": 400,
            "timeout": trake_settings.TRAKE_VALIDATE_TIMEOUT_SECONDS,
        }
        if self.model.startswith("gpt-5"):
            request_options["reasoning_effort"] = "none"
        else:
            request_options["temperature"] = 0
        # Best-effort determinism: an operator re-running a query must not
        # see the validated head reshuffle between runs.
        request_options["seed"] = 42

        cache_key = (self.model, prompt_text)
        cached = _VALIDATION_CACHE.get(cache_key)
        if cached is None:
            stored = disk_cache.get("validate", cache_key)
            if stored is not None:
                cached = TRAKEValidation(**stored)
                _VALIDATION_CACHE[cache_key] = cached
        if cached is not None:
            return cached, images_sent

        response = await self.client.beta.chat.completions.parse(
            **request_options  # type: ignore[arg-type]
        )
        validation = response.choices[0].message.parsed
        if not isinstance(validation, TRAKEValidation):
            raise TypeError("empty validation parse")
        if len(_VALIDATION_CACHE) >= _VALIDATION_CACHE_MAX:
            _VALIDATION_CACHE.pop(next(iter(_VALIDATION_CACHE)))
        _VALIDATION_CACHE[cache_key] = validation
        disk_cache.put("validate", cache_key, validation.model_dump())
        logger.info(
            f"TRAKE validation {video_id}: score={validation.sequence_score:.1f} "
            f"events={validation.event_present} images={images_sent}"
        )
        return validation, images_sent
