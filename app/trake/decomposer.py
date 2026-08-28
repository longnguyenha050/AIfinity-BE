"""LLM decomposition of a TRAKE query into ordered, searchable events.

A TRAKE query describes one action as N ordered moments. Retrieval quality
depends on searching each moment *independently* (per-event evidence is what
video-level voting aggregates), and on querying the vector channels in
English — SigLIP's text tower is English-centric, so a faithful English
variant consistently out-retrieves the Vietnamese original there, while the
Elasticsearch caption fields are indexed in Vietnamese and need the original
wording. The decomposer therefore emits BOTH per event.

Fallback chain (never raises): LLM parse -> `parsed.events` from Query
Understanding -> sentence-split of the raw query -> the whole query as one
event.
"""

from __future__ import annotations

import re

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.logging import logger
from app.retrieval.base import EngineTraceInfo
from app.trake import disk_cache
from app.trake.settings import trake_settings

DECOMPOSE_SYSTEM_PROMPT = """You decompose a Vietnamese TRAKE video-search query into its ordered events.

A TRAKE query describes ONE action as a sequence of N precise moments (usually 2-6).
Return TRAKEDecomposition JSON:
- subject_vi / subject_en: the recurring subject of the sequence WITH every distinguishing attribute the query gives it (colors, clothing, count, named entity). Queries state this once in the preamble and then refer back with a short word. Empty string if no recurring subject.
- anchor_vi / anchor_en: if the preamble describes a STANDALONE distinctive shot or scene that is not itself one of the numbered events (e.g. "video begins with a close-up of X next to Y"), describe that shot completely here — it is a powerful extra retrieval probe. Empty string if the preamble only names the subject.
- anchor_at_start: true only if the query says the VIDEO BEGINS/OPENS with that shot ("bắt đầu bằng", "mở đầu"), false for a shot at an unspecified position.
- events: one entry per moment, in the query's temporal order. EVERY event text must be SELF-CONTAINED search text:
  - If the event involves the recurring subject, restate the subject WITH its distinguishing attributes inside the event text ("the white lion with a red nose completes its spin on the poles"), because the event will be searched alone.
  - If the event involves a DIFFERENT actor (another animal, an object, a referee), name THAT actor and do NOT inject the main subject into it ("two golden dragons spinning" stays about the dragons).
  - vi: Vietnamese; en: faithful literal English of what is VISIBLE at that instant; en_variant: one alternative English phrasing, same meaning.
- action_en: one short English phrase naming the overall action.

Rules: never merge or reorder moments; never invent moments; keep numbers/colors/named entities exact.

Example query: "Đoạn video bắt đầu bằng ảnh cận đầu một con lân trắng, mũi đỏ, bên cạnh lá cờ trắng viền đỏ. E1: hai con rồng vàng xoay vòng. E2: lân hoàn tất cú xoay người trên trụ."
-> subject_vi: "con lân trắng, mũi đỏ", subject_en: "a white lion dance costume with a red nose",
   anchor_vi: "ảnh cận đầu con lân trắng mũi đỏ bên cạnh lá cờ trắng viền đỏ", anchor_en: "close-up of a white lion dance head with a red nose next to a white flag with a red border",
   events[0] = {vi: "hai con rồng vàng xoay vòng", en: "two golden dragons spinning around", ...}   <- dragons, no lion injected
   events[1] = {vi: "con lân trắng mũi đỏ hoàn tất cú xoay người trên các thanh trụ", en: "the white lion with a red nose completes its body spin on top of the poles", ...}"""


class TRAKEEvent(BaseModel):
    vi: str
    en: str
    en_variant: str = ""


class TRAKEDecomposition(BaseModel):
    events: list[TRAKEEvent] = Field(default_factory=list)
    action_en: str = ""
    # The recurring subject with its distinguishing attributes ("con lân màu
    # vàng đen trắng"). With an LLM decomposition the subject is already
    # restated inside the events that involve it; the service-side prefix is
    # applied only on the offline fallback path (see `source`).
    subject_vi: str = ""
    subject_en: str = ""
    # A standalone distinctive shot from the preamble ("video begins with a
    # close-up of ..."), used as an extra voting probe, never DP-aligned.
    anchor_vi: str = ""
    anchor_en: str = ""
    # True when the query pins the anchor to the video's OPENING — then the
    # validator inspects each candidate's actual first frames against it.
    anchor_at_start: bool = False
    # 'llm' -> event texts are self-contained; 'fallback' -> raw split texts
    # that still need the heuristic subject prefix.
    source: str = "fallback"


_ORDERED_SPLIT_REGEX = re.compile(
    r"(?:\(\d+\)|\b\d+[.)]\s|;|\.\s+(?=[A-ZĐА-Я])|\bsau đó\b|\btiếp theo\b|\bcuối cùng\b|\brồi\b)",
    re.IGNORECASE,
)


def extract_subject_heuristic(query: str) -> str:
    """Offline fallback: the colon preamble is the subject description."""
    match = re.match(r"^([^:]{0,80}):", query.strip())
    return match.group(1).strip() if match else ""


def split_events_heuristic(query: str) -> list[str]:
    """Offline fallback: split on enumeration markers and temporal connectives."""
    # "Video quay cảnh X: (1) ..." — the short colon prefix is scene context,
    # not an event of the sequence.
    body = re.sub(r"^[^:]{0,60}:\s*", "", query.strip())
    parts = [p.strip(" ,.;:-–") for p in _ORDERED_SPLIT_REGEX.split(body)]
    parts = [p for p in parts if len(p) >= 8]
    return parts if len(parts) >= 2 else [query.strip()]


#: Same query text -> same decomposition for the process lifetime. MODULE
#: level because workflow objects are request-scoped: LLM phrasing drift
#: between runs shifts retrieval enough to flip near-tied videos, and the
#: provider does not reliably honor `seed`. Bounded FIFO.
_DECOMPOSE_CACHE: dict[str, TRAKEDecomposition] = {}
_DECOMPOSE_CACHE_MAX = 100


class TRAKEDecomposer:
    """One structured LLM call producing all N events with English variants."""

    def __init__(self, client: AsyncOpenAI | None = None):
        self.client = client
        self.model = settings.AZURE_FOUNDRY_DEPLOYMENT
        self._last_trace: EngineTraceInfo | None = None
        self._cache = _DECOMPOSE_CACHE

    async def decompose(
        self, raw_query: str, parsed_events: list[str] | None = None
    ) -> TRAKEDecomposition:
        cache_key = raw_query.strip()
        cached = self._cache.get(cache_key)
        if cached is None:
            stored = disk_cache.get("decompose", (self.model, cache_key))
            if stored is not None:
                cached = TRAKEDecomposition(**stored)
                self._cache[cache_key] = cached
        if cached is not None:
            self._last_trace = EngineTraceInfo(
                engine="trake_decomposer",
                retrieval_mode="live",
                database="cache",
                query_used=raw_query,
                result_count=len(cached.events),
            )
            return cached
        if trake_settings.TRAKE_DECOMPOSE_ENABLED and self.client:
            try:
                request_options: dict[str, object] = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": DECOMPOSE_SYSTEM_PROMPT},
                        {"role": "user", "content": f"Query: {raw_query}"},
                    ],
                    "response_format": TRAKEDecomposition,
                    "max_completion_tokens": trake_settings.TRAKE_DECOMPOSE_MAX_TOKENS,
                    "timeout": trake_settings.TRAKE_DECOMPOSE_TIMEOUT_SECONDS,
                }
                if self.model.startswith("gpt-5"):
                    # GPT-5 reasoning deployments on Azure reject temperature.
                    request_options["reasoning_effort"] = "none"
                else:
                    request_options["temperature"] = 0
                # Best-effort determinism across processes.
                request_options["seed"] = 42
                response = await self.client.beta.chat.completions.parse(
                    **request_options  # type: ignore[arg-type]
                )
                decomposition = response.choices[0].message.parsed
                if (
                    isinstance(decomposition, TRAKEDecomposition)
                    and decomposition.events
                ):
                    decomposition.source = "llm"
                    if len(self._cache) >= _DECOMPOSE_CACHE_MAX:
                        self._cache.pop(next(iter(self._cache)))
                    self._cache[cache_key] = decomposition
                    disk_cache.put(
                        "decompose",
                        (self.model, cache_key),
                        decomposition.model_dump(),
                    )
                    self._last_trace = EngineTraceInfo(
                        engine="trake_decomposer",
                        retrieval_mode="live",
                        database=f"llm:{self.model}",
                        query_used=raw_query,
                        result_count=len(decomposition.events),
                    )
                    return decomposition
                raise ValueError("LLM returned an empty decomposition")
            except Exception as exc:  # noqa: BLE001 - fallback boundary
                logger.warning(f"TRAKE decomposition LLM failed: {exc}")
                self._last_trace = EngineTraceInfo(
                    engine="trake_decomposer",
                    retrieval_mode="fallback",
                    fallback_reason=str(exc),
                    query_used=raw_query,
                )
        else:
            self._last_trace = EngineTraceInfo(
                engine="trake_decomposer",
                retrieval_mode="disabled" if not self.client else "fallback",
                fallback_reason="decomposition disabled or LLM unconfigured",
                query_used=raw_query,
            )

        # Offline fallbacks: Query Understanding events, then heuristic split.
        texts = [e.strip() for e in (parsed_events or []) if e.strip()]
        if not texts:
            texts = split_events_heuristic(raw_query)
        subject = extract_subject_heuristic(raw_query)
        decomposition = TRAKEDecomposition(
            events=[TRAKEEvent(vi=t, en=t) for t in texts],
            subject_vi=subject,
            subject_en=subject,
        )
        self._last_trace.result_count = len(decomposition.events)
        return decomposition
