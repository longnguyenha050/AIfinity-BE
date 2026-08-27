"""Unit tests for the TRAKE v2 pipeline (decompose -> vote -> DP -> rows)."""

from __future__ import annotations

from itertools import pairwise

import pytest

from app.domain.candidate import create_candidate
from app.domain.enums import SearchEngineType, TaskType
from app.domain.query import ParsedQuery
from app.fusion.rrf import FusedCandidate
from app.retrieval.registry import RetrievalTrace
from app.trake.decomposer import TRAKEDecomposer, TRAKEEvent, split_events_heuristic
from app.trake.service import TRAKEService, _event_search_input
from app.trake.settings import trake_settings
from app.trake.temporal_dp import DynamicProgrammingTemporalAlignment


def _fused(video_id: str, frame_id: int, score: float, ts: float | None = None):
    cand = create_candidate(
        video_id=video_id,
        frame_id=frame_id,
        source=SearchEngineType.VISUAL,
        score=score,
        rank=1,
        timestamp=ts if ts is not None else frame_id / 25.0,
    )
    return FusedCandidate(candidate=cand, fused_score=score)


# ---------------------------------------------------------------- decomposer
def test_heuristic_split_numbered_and_connectives():
    query = (
        "Video nhảy cao: (1) vận động viên chạy đà, sau đó giậm nhảy chân trái, "
        "tiếp theo người vượt qua xà ngang, cuối cùng rơi xuống đệm an toàn."
    )
    parts = split_events_heuristic(query)
    assert len(parts) == 4
    assert "chạy đà" in parts[0]
    assert "đệm" in parts[-1]


def test_heuristic_split_single_sentence_falls_back_to_whole_query():
    parts = split_events_heuristic("một người đàn ông đạp xe trên phố")
    assert parts == ["một người đàn ông đạp xe trên phố"]


@pytest.mark.asyncio
async def test_decomposer_prefers_parsed_events_without_llm():
    decomposer = TRAKEDecomposer(client=None)
    result = await decomposer.decompose(
        "raw query", parsed_events=["chạy đà", "giậm nhảy", "qua xà"]
    )
    assert [e.vi for e in result.events] == ["chạy đà", "giậm nhảy", "qua xà"]
    assert decomposer._last_trace is not None
    assert decomposer._last_trace.result_count == 3


# ------------------------------------------------------------------------ DP
def test_dp_enforces_order_and_min_gap():
    aligner = DynamicProgrammingTemporalAlignment(min_gap_frames=25)
    pools = [
        [_fused("V1", 100, 0.9), _fused("V1", 500, 0.2)],
        # 110 violates the 25-frame minimum gap after 100; DP must take 500
        # for event 2 (or 100 -> 500), never 100 -> 110.
        [_fused("V1", 110, 0.9), _fused("V1", 500, 0.5)],
        [_fused("V1", 900, 0.5)],
    ]
    paths = aligner.k_best_paths(pools, k=1)
    assert paths, "a valid ordered path exists"
    frames = paths[0].frame_ids
    assert frames == sorted(frames)
    assert all(b - a >= 25 for a, b in pairwise(frames))


def test_dp_uses_event_specific_scores():
    aligner = DynamicProgrammingTemporalAlignment(min_gap_frames=25)
    # Both frames exist in both pools, but each event strongly prefers a
    # different frame; the DP must follow the per-event scores.
    pools = [
        [_fused("V1", 100, 0.9), _fused("V1", 400, 0.1)],
        [_fused("V1", 100, 0.1), _fused("V1", 400, 0.9)],
    ]
    paths = aligner.k_best_paths(pools, k=1)
    assert paths[0].frame_ids == [100, 400]


def test_dp_k_best_paths_are_distinct_and_sorted():
    aligner = DynamicProgrammingTemporalAlignment(min_gap_frames=25)
    pools = [
        [_fused("V1", 100, 0.9), _fused("V1", 130, 0.8)],
        [_fused("V1", 400, 0.9), _fused("V1", 500, 0.8), _fused("V1", 600, 0.7)],
    ]
    paths = aligner.k_best_paths(pools, k=3)
    assert len(paths) == 3
    keys = {tuple(p.frame_ids) for p in paths}
    assert len(keys) == 3
    assert paths[0].score >= paths[1].score >= paths[2].score


def test_dp_infeasible_returns_empty():
    aligner = DynamicProgrammingTemporalAlignment(min_gap_frames=25)
    pools = [[_fused("V1", 100, 0.9)], [_fused("V1", 100, 0.9)]]
    assert aligner.k_best_paths(pools, k=2) == []


def test_dp_gap_decay_prefers_temporally_coherent_sequences():
    aligner = DynamicProgrammingTemporalAlignment(
        gap_decay_alpha=0.02, min_gap_frames=25
    )
    # Equal scores: the near successor (4s away) must beat one 8 minutes away.
    pools = [
        [_fused("V1", 1000, 0.5)],
        [_fused("V1", 1100, 0.5), _fused("V1", 13000, 0.5)],
    ]
    paths = aligner.k_best_paths(pools, k=1)
    assert paths[0].frame_ids == [1000, 1100]


# ------------------------------------------------------------ service pieces
def test_event_search_input_routes_languages():
    event = TRAKEEvent(
        vi="người chạy đà", en="an athlete runs up", en_variant="a runner sprints"
    )
    search_input = _event_search_input(event)
    # English to the SigLIP vector channel, Vietnamese to ES text channels.
    assert search_input.visual_queries == ["an athlete runs up", "a runner sprints"]
    assert search_input.caption_caption_queries == ["người chạy đà"]
    assert search_input.semantic_queries == ["người chạy đà"]


def test_vote_videos_coverage_dominates_score():
    service = TRAKEService(runner=_StubRunner({}), openai_client=None)
    pools = [
        # V_FULL appears for both events with modest scores; V_LOUD only for
        # event 1 with a huge score. Coverage must win.
        [_fused("V_FULL", 100, 0.3), _fused("V_LOUD", 900, 5.0)],
        [_fused("V_FULL", 400, 0.3)],
    ]
    votes = service._vote_videos(pools)
    assert votes[0].video_id == "V_FULL"
    assert votes[0].coverage == 2


class _StubRunner:
    """Returns a canned RetrievalTrace per visual query text."""

    def __init__(self, traces_by_query: dict[str, RetrievalTrace]):
        self.traces_by_query = traces_by_query
        self.calls: list[str] = []

    async def execute_retrieval(self, strategy, search_input, top_k=100, **kwargs):
        query = search_input.visual_queries[0]
        self.calls.append(query)
        return self.traces_by_query.get(query, RetrievalTrace())


def _trace(candidates):
    from app.retrieval.base import EngineTraceInfo

    ranked = []
    for rank, cand in enumerate(candidates, start=1):
        cand = cand.model_copy(update={"rank": rank})
        ranked.append(cand)
    return RetrievalTrace(
        visual=ranked,
        engine_traces=[
            EngineTraceInfo(
                engine="visual", retrieval_mode="live", result_count=len(ranked)
            )
        ],
    )


@pytest.mark.asyncio
async def test_service_end_to_end_votes_aligns_and_hedges():
    ev1, ev2, ev3 = "chạy đà", "giậm nhảy", "qua xà"
    right = "L10_V010"
    decoy = "L99_V099"

    def cand(video_id, frame_id, score):
        return create_candidate(
            video_id=video_id,
            frame_id=frame_id,
            source=SearchEngineType.VISUAL,
            score=score,
            rank=1,
            timestamp=frame_id / 25.0,
        )

    traces = {
        # The decoy wins event 1 outright but never appears again; the right
        # video appears for all three events.
        ev1: _trace([cand(decoy, 5000, 0.99), cand(right, 100, 0.8)]),
        ev2: _trace([cand(right, 400, 0.9), cand(decoy, 5100, 0.1)]),
        ev3: _trace([cand(right, 900, 0.9)]),
    }
    runner = _StubRunner(traces)
    service = TRAKEService(runner=runner, openai_client=None)

    parsed = ParsedQuery(
        raw_query="nhảy cao",
        retrieval_query="nhảy cao",
        task_type=TaskType.TRAKE,
        events=[ev1, ev2, ev3],
    )
    result = await service.solve(parsed)

    # One retrieval per event.
    assert runner.calls == [ev1, ev2, ev3]
    # Multi-event coverage beats the single-event decoy.
    assert result.video_id == right
    assert result.frame_ids == [100, 400, 900]
    assert result.events == [ev1, ev2, ev3]

    # Ranked rows: monotone, deduplicated, decoy present lower down.
    assert result.sequences[0].video_id == right
    assert result.sequences[0].source == "dp"
    all_keys = [(s.video_id, tuple(s.frame_ids)) for s in result.sequences]
    assert len(all_keys) == len(set(all_keys))
    for seq in result.sequences:
        assert all(b > a for a, b in pairwise(seq.frame_ids))
    assert any(s.video_id == decoy for s in result.sequences)
    assert any(s.source == "hedge" for s in result.sequences)
    assert len(result.sequences) <= trake_settings.TRAKE_MAX_SEQUENCES

    # Traces: decomposer + per-event engines + vote marker present.
    trace = service.last_trace
    engines = [t.engine for t in trace.engine_traces]
    assert "trake_decomposer" in engines
    assert "trake_video_vote" in engines
    assert any(e.endswith("#e1") for e in engines)


@pytest.mark.asyncio
async def test_service_returns_unknown_when_all_events_fail():
    runner = _StubRunner({})
    service = TRAKEService(runner=runner, openai_client=None)
    parsed = ParsedQuery(
        raw_query="q",
        retrieval_query="q",
        task_type=TaskType.TRAKE,
        events=["a b c d e f", "g h i j k l"],
    )
    result = await service.solve(parsed)
    assert result.video_id == "UNKNOWN"
    assert result.sequences == []


# ------------------------------------------------- video id normalization
def test_video_id_part_suffix_is_normalized():
    from app.trake.video_ids import normalize_video_id

    assert normalize_video_id("L26e_V416") == "L26_V416"
    assert normalize_video_id("L26a_V001") == "L26_V001"
    # Clean ids and non-matching strings pass through untouched.
    assert normalize_video_id("L26_V416") == "L26_V416"
    assert normalize_video_id("L21_V010") == "L21_V010"

    # The shared Candidate model is deliberately untouched: normalization is
    # a TRAKE-pool step so KIS/QA behaviour is unchanged.
    from app.trake.video_ids import normalize_pool

    cand = create_candidate(
        video_id="L26e_V416",
        frame_id=100,
        source=SearchEngineType.OCR,
        score=1.0,
        rank=1,
    )
    assert cand.video_id == "L26e_V416"
    pool = normalize_pool([FusedCandidate(candidate=cand, fused_score=1.0)])
    assert pool[0].candidate.video_id == "L26_V416"


# --------------------------------------------------- subject carry-through
def test_subject_prefixed_onto_event_queries():
    event = TRAKEEvent(vi="lân quay vòng trên cột", en="the lion spins on a pole")
    search_input = _event_search_input(
        event,
        subject_vi="con lân màu vàng đen trắng",
        subject_en="a yellow, black and white lion",
    )
    assert "vàng đen trắng" in search_input.retrieval_query
    assert "yellow, black and white" in search_input.visual_queries[0]
    assert "vàng đen trắng" in search_input.caption_caption_queries[0]


def test_subject_not_duplicated_when_event_restates_it():
    event = TRAKEEvent(
        vi="con lân màu vàng đen trắng nhảy lên cột",
        en="the yellow, black and white lion jumps onto the pole",
    )
    search_input = _event_search_input(
        event,
        subject_vi="con lân màu vàng đen trắng",
        subject_en="a yellow, black and white lion",
    )
    assert search_input.retrieval_query.count("vàng đen trắng") == 1


def test_heuristic_subject_extraction():
    from app.trake.decomposer import extract_subject_heuristic

    q = "Đoạn video múa lân một con lân màu vàng đen trắng: E1 lân nhảy lên."
    assert "vàng đen trắng" in extract_subject_heuristic(q)
    assert extract_subject_heuristic("không có tiền tố nào ở đây") == ""


# ------------------------------------------------------- anchor + llm scoping
@pytest.mark.asyncio
async def test_llm_decomposition_skips_prefix_and_probes_anchor():
    from app.trake.decomposer import TRAKEDecomposition

    runner = _StubRunner({})
    service = TRAKEService(runner=runner, openai_client=None)

    async def fake_decompose(raw_query, parsed_events=None):
        return TRAKEDecomposition(
            events=[
                TRAKEEvent(vi="hai con rồng vàng xoay vòng",
                           en="two golden dragons spinning"),
                TRAKEEvent(vi="con lân trắng mũi đỏ xoay người trên trụ",
                           en="the white lion with a red nose spins on the poles"),
            ],
            subject_vi="con lân trắng, mũi đỏ",
            subject_en="a white lion with a red nose",
            anchor_vi="ảnh cận đầu con lân trắng bên lá cờ",
            anchor_en="close-up of a white lion head next to a flag",
            source="llm",
        )

    service.decomposer.decompose = fake_decompose
    parsed = ParsedQuery(raw_query="q", retrieval_query="q", task_type=TaskType.TRAKE)
    await service.solve(parsed)

    # Dragon event searched WITHOUT the lion injected; anchor probed as extra.
    assert runner.calls[0] == "two golden dragons spinning"
    assert "lion" not in runner.calls[0]
    assert runner.calls[-1] == "close-up of a white lion head next to a flag"
    assert len(runner.calls) == 3  # 2 events + 1 anchor


def test_anchor_pool_votes_but_never_aligns():
    service = TRAKEService(runner=_StubRunner({}), openai_client=None)
    event_pools = [
        [_fused("V_A", 100, 0.3), _fused("V_B", 900, 0.3)],
        [_fused("V_A", 400, 0.3), _fused("V_B", 1200, 0.3)],
    ]
    anchor = [_fused("V_B", 50, 0.5), _fused("V_ONLY_ANCHOR", 10, 0.9)]
    votes = service._vote_videos(event_pools, anchor_pool=anchor)
    # Anchor breaks the tie in favor of V_B...
    assert votes[0].video_id == "V_B"
    assert votes[0].coverage == 3
    # ...its pools stay the two real events...
    assert len(votes[0].event_pools) == 2
    # ...and an anchor-only video cannot occupy a slot.
    assert all(v.video_id != "V_ONLY_ANCHOR" for v in votes)


# --------------------------------------------------- module isolation guards
def test_shared_candidate_model_is_not_modified_by_trake():
    """KIS/QA must be unaffected: the shared model keeps ids verbatim."""
    import inspect

    from app.domain import candidate as shared_candidate

    source = inspect.getsource(shared_candidate)
    assert "normalize_video_id" not in source, (
        "video-id normalization must live in app/trake/, not in the shared "
        "candidate model — it changes KIS/QA results too"
    )


def test_shared_visual_engine_is_not_modified_by_trake():
    """Multi-phrasing search is a TRAKE subclass, not a shared-engine edit."""
    import inspect

    from app.retrieval.visual import engine as shared_engine
    from app.trake.engines import MultiQueryVisualEngine

    assert "RRF_K_CONSTANT" not in inspect.getsource(shared_engine)
    assert issubclass(MultiQueryVisualEngine, shared_engine.VisualEngine)


def test_trake_settings_are_not_in_core_config():
    """TRAKE knobs live in app/trake/settings.py to keep core config clean."""
    from app.core.config import settings

    assert not [f for f in type(settings).model_fields if f.startswith("TRAKE_")]
    assert trake_settings.TRAKE_MAX_SEQUENCES == 100
