"""TRAKE v2 solver: per-event retrieval -> video voting -> DP -> ranked rows.

Design, in scoring order (competition rules drive every stage):

1. The video is a hard gate (wrong video = 0), so the strongest signal we
   have — N independent event descriptions — is spent there first. Each event
   is retrieved SEPARATELY (English variant to the SigLIP vector channel,
   original Vietnamese to the ES text channels), and videos are ranked by
   multi-event voting: how many distinct events retrieved this video, then by
   summed per-event RRF evidence. A video matching four different moment
   descriptions is rarely a coincidence; single-query retrieval cannot see
   that distinction.

2. Frames come second. Exact DP alignment (not beam search — the per-video
   candidate space makes the optimum affordable) picks one frame per event
   under order + minimum-gap constraints, using genuinely event-specific
   scores. K-best alternates are kept.

3. Rows are cheap, so all of them are used. Ground-truth event windows are
   <10 frames wide while indexed keyframes sit seconds apart, so any single
   frame guess mostly misses. The service emits up to `TRAKE_MAX_SEQUENCES`
   ranked rows — primaries of each candidate video first (diversity beats
   redundancy under best-in-top-k max scoring), then DP alternates, then
   whole-sequence frame-offset hedges around the strongest paths.

An optional LLM validation pass re-orders the few top videos using per-event
caption/OCR evidence (and keyframe images where the local store has them);
it never touches frames and can only refine the voting order.
"""

from __future__ import annotations

import asyncio
from itertools import pairwise

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from app.core.logging import logger
from app.domain.query import ParsedQuery, SearchStrategy
from app.domain.result import TRAKEResult, TRAKESequence
from app.domain.retrieval import SearchInput
from app.fusion.rrf import FusedCandidate, RRFFusion
from app.retrieval.base import EngineTraceInfo
from app.retrieval.registry import ParallelRetrievalRunner, RetrievalTrace
from app.trake.decomposer import TRAKEDecomposer, TRAKEEvent
from app.trake.lineup import LineupJudge
from app.trake.refine import FrameRefiner
from app.trake.settings import trake_settings
from app.trake.temporal_dp import (
    DEFAULT_FPS,
    AlignedPath,
    DynamicProgrammingTemporalAlignment,
)
from app.trake.validator import SequenceValidator, TRAKEValidation
from app.trake.video_ids import normalize_trace


class VideoVote(BaseModel):
    """Multi-event evidence for one candidate video."""

    video_id: str
    coverage: int
    vote_score: float
    # Per event: candidates of this video with event-specific fused scores.
    event_pools: list[list[FusedCandidate]] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}


def _with_subject(subject: str, text: str) -> str:
    """Prefix the recurring subject unless the event already restates it."""
    subject = subject.strip()
    if not subject:
        return text
    overlap = sum(1 for w in subject.lower().split() if w in text.lower())
    if overlap >= max(2, len(subject.split()) - 1):
        return text
    return f"{subject}, {text}"


def _event_search_input(
    event: TRAKEEvent, subject_vi: str = "", subject_en: str = ""
) -> SearchInput:
    """Per-event input: English to vector channels, Vietnamese to ES text.

    The subject (with its distinguishing attributes — colors, clothing,
    counts) rides along on every event: events say just "the lion", and
    without "yellow, black and white" in the search text every lion-dance
    video is an equally good match.
    """
    en = _with_subject(subject_en, event.en.strip() or event.vi.strip())
    vi = _with_subject(subject_vi, event.vi.strip() or event.en.strip())
    variant = event.en_variant.strip()
    visual_queries = [en] + ([_with_subject(subject_en, variant)] if variant else [])
    return SearchInput(
        retrieval_query=vi,
        query_mode="understood",
        visual_queries=visual_queries,
        # Qwen caption vectors are multilingual: Vietnamese matches directly.
        semantic_queries=[vi],
        keywords=[vi],
        caption_caption_queries=[vi],
        caption_actions=[event.vi.strip() or vi],
        caption_relations=[vi],
        ocr_queries=[],
        object_queries=[],
        asr_keywords=[],
    )


class TRAKEService:
    """Multi-event TRAKE solver over the shared retrieval infrastructure."""

    def __init__(
        self,
        runner: ParallelRetrievalRunner | None = None,
        openai_client: AsyncOpenAI | None = None,
        qdrant_index=None,
    ):
        self.runner = runner or ParallelRetrievalRunner()
        self.fusion = RRFFusion()
        self.decomposer = TRAKEDecomposer(client=openai_client)
        self.validator = SequenceValidator(
            client=openai_client, qdrant_index=qdrant_index
        )
        self.lineup_judge = LineupJudge(
            client=openai_client, qdrant_index=qdrant_index
        )
        self.refiner = FrameRefiner(client=openai_client)
        min_gap_frames = max(1, int(trake_settings.TRAKE_MIN_GAP_SECONDS * DEFAULT_FPS))
        self.dp_aligner = DynamicProgrammingTemporalAlignment(
            min_gap_frames=min_gap_frames
        )
        self.last_trace: RetrievalTrace | None = None

    async def solve(
        self,
        parsed: ParsedQuery,
        event_top_k: int | None = None,
    ) -> TRAKEResult:
        top_k = event_top_k or trake_settings.TRAKE_EVENT_TOP_K
        merged_trace = RetrievalTrace()
        self.last_trace = merged_trace

        # ---- Stage 1: event decomposition -------------------------------
        decomposition = await self.decomposer.decompose(
            parsed.raw_query, parsed_events=parsed.events
        )
        events = decomposition.events
        if self.decomposer._last_trace:
            merged_trace.engine_traces.append(self.decomposer._last_trace)
        logger.info(
            f"TRAKE decomposed into {len(events)} events: "
            f"{[e.vi[:40] for e in events]}"
        )

        # ---- Stage 2: per-event parallel retrieval -----------------------
        strategy = SearchStrategy(
            visual=True, caption=True, ocr=False, asr=False, object=False
        )
        # Bounded concurrency: N events x several engines is a burst that can
        # overwhelm the small self-hosted Qdrant/ES boxes into timeouts.
        gate = asyncio.Semaphore(2)
        # An LLM decomposition already restates the subject inside exactly the
        # events that involve it; blanket-prefixing there would corrupt events
        # about OTHER actors ("two golden dragons" must not become "white
        # lion, two golden dragons"). The prefix is fallback-only.
        subject_vi = decomposition.subject_vi if decomposition.source != "llm" else ""
        subject_en = decomposition.subject_en if decomposition.source != "llm" else ""

        visual_top_k = max(top_k, trake_settings.TRAKE_EVENT_VISUAL_TOP_K)

        async def _bounded_retrieval(event: TRAKEEvent):
            async with gate:
                return await self.runner.execute_retrieval(
                    strategy,
                    _event_search_input(event, subject_vi, subject_en),
                    top_k=top_k,
                    engine_top_ks={"visual": visual_top_k},
                )

        # The anchor (a distinctive opening shot from the preamble) votes for
        # videos but is never one of the N aligned events.
        anchor_event = (
            TRAKEEvent(
                vi=decomposition.anchor_vi or decomposition.anchor_en,
                en=decomposition.anchor_en or decomposition.anchor_vi,
            )
            if (decomposition.anchor_vi or decomposition.anchor_en)
            else None
        )

        retrieval_jobs = [_bounded_retrieval(event) for event in events]
        if anchor_event is not None:
            retrieval_jobs.append(_bounded_retrieval(anchor_event))
        event_traces = await asyncio.gather(*retrieval_jobs, return_exceptions=True)
        anchor_trace = event_traces.pop() if anchor_event is not None else None

        event_pools: list[list[FusedCandidate]] = []
        for j, trace in enumerate(event_traces):
            if isinstance(trace, Exception):
                logger.error(f"TRAKE event {j + 1} retrieval failed: {trace}")
                merged_trace.engine_traces.append(
                    EngineTraceInfo(
                        engine=f"trake_event_{j + 1}",
                        retrieval_mode="error",
                        fallback_reason=str(trace),
                        query_used=events[j].vi,
                    )
                )
                event_pools.append([])
                continue
            for engine_trace in trace.engine_traces:
                engine_trace.engine = f"{engine_trace.engine}#e{j + 1}"
                merged_trace.engine_traces.append(engine_trace)
            if trake_settings.TRAKE_NORMALIZE_VIDEO_IDS:
                trace = normalize_trace(trace)
            event_pools.append(self.fusion.fuse(trace, top_k=visual_top_k))

        if not any(event_pools):
            return TRAKEResult(
                video_id="UNKNOWN",
                frame_ids=[],
                events=[e.vi for e in events],
            )

        # ---- Stage 3: multi-event video voting ---------------------------
        anchor_pool: list[FusedCandidate] = []
        if anchor_trace is not None and not isinstance(anchor_trace, Exception):
            for engine_trace in anchor_trace.engine_traces:
                engine_trace.engine = f"{engine_trace.engine}#anchor"
                merged_trace.engine_traces.append(engine_trace)
            # The anchor describes a SHOT ("close-up of a white lion head next
            # to a flag") — a purely visual probe. Its BM25 caption matches
            # are topical noise that hands generic videos free coverage, so
            # only candidates with visual evidence may vote.
            if trake_settings.TRAKE_NORMALIZE_VIDEO_IDS:
                anchor_trace = normalize_trace(anchor_trace)
            anchor_pool = [
                cand
                for cand in self.fusion.fuse(anchor_trace, top_k=top_k)
                if "visual" in cand.source_ranks
            ]
        votes = self._vote_videos(event_pools, anchor_pool=anchor_pool)
        merged_trace.engine_traces.append(
            EngineTraceInfo(
                engine="trake_video_vote",
                retrieval_mode="live",
                result_count=len(votes),
                query_used=(
                    f"top: {[(v.video_id, v.coverage) for v in votes[:3]]}"
                ),
            )
        )

        # ---- Stage 4: per-video DP alignment -----------------------------
        aligned: list[tuple[VideoVote, list[AlignedPath]]] = []
        for vote in votes:
            pools = self._fill_missing_pools(vote)
            paths = self.dp_aligner.k_best_paths(
                pools, k=trake_settings.TRAKE_PATHS_PER_VIDEO
            )
            if not paths:
                fallback = self._fallback_sequence(vote, len(events))
                paths = [fallback] if fallback else []
            aligned.append((vote, paths))
        aligned = [entry for entry in aligned if entry[1]]
        if not aligned:
            return TRAKEResult(
                video_id="UNKNOWN",
                frame_ids=[],
                events=[e.vi for e in events],
            )

        # ---- Stage 5: LLM sequence validation of the top videos ----------
        validations = await self.validator.validate_videos(
            events,
            [
                (vote.video_id, self._event_best(vote, paths[0]))
                for vote, paths in aligned[: trake_settings.TRAKE_VALIDATE_TOP_VIDEOS]
            ],
            subject=(
                f"{decomposition.subject_vi} / {decomposition.subject_en}".strip(
                    " /"
                )
                if (decomposition.subject_vi or decomposition.subject_en)
                else ""
            ),
            opening_anchor=(
                (decomposition.anchor_en or decomposition.anchor_vi)
                if decomposition.anchor_at_start
                else ""
            ),
        )
        if self.validator._last_trace:
            merged_trace.engine_traces.append(self.validator._last_trace)
        if validations:
            anchors = [v.anchor_match for v in validations.values()]
            # Measured 26/8 (deterministic runs): the validator confidently
            # scored a wrong near-duplicate 8/10 and the true video 2/10 —
            # similarity-based sequence scores CANNOT separate same-topic
            # videos and must never rerank. The one factual check it makes is
            # the opening-frame anchor; rerank only when that splits.
            discriminative = any(a is True for a in anchors) and any(
                a is False for a in anchors
            )
            if discriminative:
                def _validated_score(
                    entry: tuple[VideoVote, list[AlignedPath]]
                ) -> tuple[float, float]:
                    validation = validations.get(entry[0].video_id)
                    if validation is None:
                        return (-1.0, -1.0)
                    anchor = (
                        0.0
                        if validation.anchor_match is None
                        else (1.0 if validation.anchor_match else -1.0)
                    )
                    return (anchor, validation.sequence_score)

                head = aligned[: trake_settings.TRAKE_VALIDATE_TOP_VIDEOS]
                tail = aligned[trake_settings.TRAKE_VALIDATE_TOP_VIDEOS :]
                head.sort(key=_validated_score, reverse=True)
                aligned = head + tail

        # ---- Stage 5b: comparative lineup rerank of the head -------------
        lineup_rows: dict[str, list[int]] = {}
        if trake_settings.TRAKE_LINEUP_ENABLED and len(aligned) >= 2:
            head_ids = [
                vote.video_id
                for vote, _ in aligned[: trake_settings.TRAKE_LINEUP_TOP_VIDEOS]
            ]
            lineup = await self.lineup_judge.judge(
                parsed.raw_query,
                events,
                head_ids,
                subject=(
                    f"{decomposition.subject_vi} / {decomposition.subject_en}".strip(
                        " /"
                    )
                    if (decomposition.subject_vi or decomposition.subject_en)
                    else ""
                ),
            )
            if self.lineup_judge._last_trace:
                merged_trace.engine_traces.append(self.lineup_judge._last_trace)
            if lineup and lineup.ranking:
                # The judge may only break NEAR-TIES. A clear retrieval winner
                # (vote score well ahead) stays on top — measured 26/8: letting
                # the lineup override confident retrieval demoted a video that
                # was correct down to frame level.
                head = aligned[: trake_settings.TRAKE_LINEUP_TOP_VIDEOS]
                tail = aligned[trake_settings.TRAKE_LINEUP_TOP_VIDEOS :]
                leader = head[0][0].vote_score or 1e-9
                tied = [
                    entry
                    for entry in head
                    if entry[0].vote_score >= 0.85 * leader
                ]
                rest = [entry for entry in head if entry not in tied]
                if len(tied) >= 2:
                    # Order the near-tie group by EVIDENCED STAGES: how many
                    # of the query's events the judge could point to a
                    # concrete panel for. Grounded citations beat both the
                    # comparative ranking and the subject_match boolean —
                    # measured on frozen verdicts 28/8: stage counts pick the
                    # ground truth on both test queries while ranking and
                    # subject_match each picked wrong videos (trim colors at
                    # tile resolution are misread in BOTH directions).
                    order = {vid: i for i, vid in enumerate(lineup.ranking)}
                    info = {c.video_id: c for c in lineup.candidates}

                    def _stages(vid: str) -> int:
                        cand = info.get(vid)
                        if cand is None:
                            return 0
                        return sum(1 for p in cand.stage_panels if p >= 1)

                    tied.sort(
                        key=lambda entry: (
                            -_stages(entry[0].video_id),
                            order.get(entry[0].video_id, len(order)),
                        )
                    )
                    aligned = tied + rest + tail
                # Panel citations map to real keyframes: emit them as bonus
                # frame hypotheses for their video (monotonic ones only).
                for cand in lineup.candidates:
                    panel_map = self.lineup_judge.panel_maps.get(cand.video_id)
                    if not panel_map or len(cand.stage_panels) != len(events):
                        continue
                    frames = [
                        panel_map[p - 1][0]
                        for p in cand.stage_panels
                        if 1 <= p <= len(panel_map)
                    ]
                    if len(frames) == len(events) and all(
                        b > a for a, b in pairwise(frames)
                    ):
                        lineup_rows[cand.video_id] = frames

        # ---- Stage 5c: exact-frame refinement of the top video -----------
        refine_rows: dict[str, list[int]] = {}
        if trake_settings.TRAKE_REFINE_ENABLED and aligned:
            for vote, paths in aligned[: trake_settings.TRAKE_REFINE_TOP_VIDEOS]:
                watch_url = None
                coarse_pts: list[float] = []
                for j, frame in enumerate(paths[0].frame_ids):
                    pts = frame / 25.0
                    pool = vote.event_pools[j] if j < len(vote.event_pools) else []
                    for cand in pool:
                        meta = cand.candidate.metadata or {}
                        watch_url = watch_url or meta.get("watch_url")
                        if cand.candidate.frame_id == frame:
                            raw_pts = meta.get("pts_time") or cand.candidate.timestamp
                            if raw_pts is not None:
                                pts = float(raw_pts)
                            break
                    coarse_pts.append(pts)
                refined = await self.refiner.refine_video(
                    vote.video_id, watch_url, events, coarse_pts
                )
                if self.refiner._last_trace:
                    merged_trace.engine_traces.append(self.refiner._last_trace)
                if any(r is not None for r in refined):
                    frames = [
                        r.frame_id if r is not None else paths[0].frame_ids[j]
                        for j, r in enumerate(refined)
                    ]
                    if all(b > a for a, b in pairwise(frames)):
                        refine_rows[vote.video_id] = frames

        # ---- Stage 6: ranked row generation ------------------------------
        sequences = self._build_sequences(
            aligned, validations, lineup_rows, refine_rows
        )
        top = sequences[0]
        return TRAKEResult(
            video_id=top.video_id,
            frame_ids=top.frame_ids,
            events=[e.vi for e in events],
            sequences=sequences,
        )

    # ------------------------------------------------------------------
    def _vote_videos(
        self,
        event_pools: list[list[FusedCandidate]],
        anchor_pool: list[FusedCandidate] | None = None,
    ) -> list[VideoVote]:
        """Rank videos by (#events retrieving them, summed best RRF scores).

        The anchor pool (opening-shot probe) contributes coverage and score
        like an extra event, but its candidates never enter `event_pools`, so
        DP alignment stays over the real N events only.
        """
        num_events = len(event_pools)
        stats: dict[str, VideoVote] = {}

        def _vote_for(vid: str) -> VideoVote:
            vote = stats.get(vid)
            if vote is None:
                vote = VideoVote(
                    video_id=vid,
                    coverage=0,
                    vote_score=0.0,
                    event_pools=[[] for _ in range(num_events)],
                )
                stats[vid] = vote
            return vote

        for j, pool in enumerate(event_pools):
            for cand in pool:
                vote = _vote_for(cand.candidate.video_id)
                if not vote.event_pools[j]:
                    vote.coverage += 1
                    # Best per-event score counts toward the vote; deeper
                    # duplicates of the same event add nothing.
                    vote.vote_score += cand.fused_score
                vote.event_pools[j].append(cand)

        anchor_seen: set[str] = set()
        for cand in anchor_pool or []:
            vid = cand.candidate.video_id
            vote = _vote_for(vid)
            if vid not in anchor_seen:
                anchor_seen.add(vid)
                vote.coverage += 1
                vote.vote_score += cand.fused_score

        votes = sorted(
            stats.values(),
            key=lambda v: (v.coverage, v.vote_score),
            reverse=True,
        )
        # A video found ONLY by the anchor has no event pools to align; it
        # cannot produce a row and would waste a video slot.
        votes = [v for v in votes if any(v.event_pools)]
        return votes[: trake_settings.TRAKE_MAX_VIDEOS]

    @staticmethod
    def _fill_missing_pools(vote: VideoVote) -> list[list[FusedCandidate]]:
        """Give events with no in-video hit the video's other frames, faintly.

        The DP needs a non-empty pool per event. Borrowed frames carry a
        near-zero score so they satisfy ordering without distorting the path.
        """
        all_frames: dict[int, FusedCandidate] = {}
        for pool in vote.event_pools:
            for cand in pool:
                all_frames.setdefault(cand.candidate.frame_id, cand)
        borrowed = [
            FusedCandidate(
                candidate=cand.candidate,
                fused_score=1e-6,
                source_ranks=cand.source_ranks,
                source_scores=cand.source_scores,
            )
            for cand in all_frames.values()
        ]
        return [pool if pool else borrowed for pool in vote.event_pools]

    @staticmethod
    def _fallback_sequence(vote: VideoVote, num_events: int) -> AlignedPath | None:
        """Monotone sequence when DP is infeasible (too few distinct frames).

        Submitted frame ids are raw video frame indices, not keyframe
        ordinals, so extrapolating past the last known keyframe is legal and
        far better than dropping a well-voted video entirely.
        """
        frames = sorted(
            {
                cand.candidate.frame_id
                for pool in vote.event_pools
                for cand in pool
            }
        )
        if not frames:
            return None
        step = max(25, (frames[-1] - frames[0]) // max(1, num_events - 1) or 25)
        sequence: list[int] = []
        for idx in range(num_events):
            candidate_frame = frames[idx] if idx < len(frames) else 0
            floor = sequence[-1] + step if sequence else frames[0]
            sequence.append(max(candidate_frame, floor))
        return AlignedPath(frame_ids=sequence, score=0.0)

    @staticmethod
    def _event_best(
        vote: VideoVote, primary: AlignedPath
    ) -> list[FusedCandidate]:
        """Per event: the candidate the DP chose (falling back to pool best).

        Measured 26/8: exhibiting the visual channel's top frame instead made
        the validator promote same-dish near-duplicates over the true video —
        the DP-chosen frame stays the exhibit.
        """
        best: list[FusedCandidate] = []
        for j, pool in enumerate(vote.event_pools):
            chosen = None
            if pool and j < len(primary.frame_ids):
                target = primary.frame_ids[j]
                chosen = next(
                    (c for c in pool if c.candidate.frame_id == target), None
                )
            if chosen is None and pool:
                chosen = max(pool, key=lambda c: c.fused_score)
            if chosen is None:
                for other in vote.event_pools:
                    if other:
                        chosen = other[0]
                        break
            best.append(chosen)
        return [c for c in best if c is not None]

    def _build_sequences(
        self,
        aligned: list[tuple[VideoVote, list[AlignedPath]]],
        validations: dict[str, TRAKEValidation],
        lineup_rows: dict[str, list[int]] | None = None,
        refine_rows: dict[str, list[int]] | None = None,
    ) -> list[TRAKESequence]:
        """Diversity-first ranked rows: primaries, then alternates, then hedges."""
        max_rows = trake_settings.TRAKE_MAX_SEQUENCES
        rows: list[TRAKESequence] = []
        seen: set[tuple[str, tuple[int, ...]]] = set()

        def _push(
            video_id: str,
            frame_ids: list[int],
            score: float,
            source: str,
            coverage: int,
        ) -> None:
            if len(rows) >= max_rows or not frame_ids:
                return
            if any(b <= a for a, b in pairwise(frame_ids)):
                return
            key = (video_id, tuple(frame_ids))
            if key in seen:
                return
            seen.add(key)
            validation = validations.get(video_id)
            rows.append(
                TRAKESequence(
                    video_id=video_id,
                    frame_ids=frame_ids,
                    score=score,
                    source=source,
                    event_coverage=coverage,
                    validation_score=(
                        validation.sequence_score if validation else None
                    ),
                )
            )

        # Round 1: every video's primary path, in final video order. A
        # VLM-refined exact-frame row OUTRANKS the DP row for its video (it
        # was pinpointed on real frames); tight hedges blanket the <10-frame
        # ground-truth window; lineup-cited frames ride behind.
        for vote, paths in aligned:
            refined = (refine_rows or {}).get(vote.video_id)
            if refined:
                _push(vote.video_id, refined, paths[0].score, "refine", vote.coverage)
            _push(
                vote.video_id,
                paths[0].frame_ids,
                paths[0].score,
                "dp" if paths[0].score > 0 else "vote",
                vote.coverage,
            )
            if refined:
                for delta in (-2, 2, -5, 5):
                    shifted = [f + delta for f in refined]
                    if shifted[0] >= 0:
                        _push(
                            vote.video_id, shifted, paths[0].score,
                            "refine", vote.coverage,
                        )
            cited = (lineup_rows or {}).get(vote.video_id)
            if cited:
                _push(vote.video_id, cited, paths[0].score, "lineup", vote.coverage)
        # Round 2: alternate DP paths.
        for vote, paths in aligned:
            for path in paths[1:]:
                _push(
                    vote.video_id, path.frame_ids, path.score, "dp_alt", vote.coverage
                )
        # Round 3: whole-sequence offset hedges, strongest videos first.
        for offset in trake_settings.TRAKE_HEDGE_OFFSETS:
            for vote, paths in aligned:
                for path in paths:
                    shifted = [f + offset for f in path.frame_ids]
                    if shifted[0] < 0:
                        continue
                    _push(
                        vote.video_id, shifted, path.score, "hedge", vote.coverage
                    )
                    if len(rows) >= max_rows:
                        return rows
        return rows

    # Backward-compatible entry point used by the previous workflow contract.
    async def solve_trake(
        self, parsed_query: ParsedQuery, event_candidates: list[FusedCandidate]
    ) -> TRAKEResult:
        del event_candidates  # v2 performs its own per-event retrieval
        return await self.solve(parsed_query)
