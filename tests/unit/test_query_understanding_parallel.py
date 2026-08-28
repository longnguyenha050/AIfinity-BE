import asyncio
import time
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.core.config import settings
from app.domain.enums import TaskType
from app.query_understanding_parallel.merger import (
    ParallelQueryMerger,
    build_event_query,
)
from app.query_understanding_parallel.prompts import (
    SIGLIP_PROMPT,
    get_es_plan_prompt,
    get_qwen_prompt,
)
from app.query_understanding_parallel.schemas import (
    BranchMetric,
    BranchResult,
    EmbeddingRewrite,
    ESFieldQuery,
    ESQueryPlan,
    EventDecomposition,
    EventESPlan,
    EventQueryPlan,
    EventSegment,
)
from app.query_understanding_parallel.service import (
    ParallelQueryUnderstandingService,
)


def _branch(value=None, status="success", error=None):
    return BranchResult(
        value=value,
        metric=BranchMetric(status=status, attempts=1, error=error),
    )


def test_es_query_plan_rejects_empty_and_unknown_fields():
    with pytest.raises(ValidationError):
        ESFieldQuery(field="caption.actions", values=[])
    with pytest.raises(ValidationError):
        ESFieldQuery(field="caption.unknown", values=["value"])


def test_embedding_prompt_language_contracts():
    assert "input may be Vietnamese or English" in SIGLIP_PROMPT
    assert "must always be English" in SIGLIP_PROMPT
    assert "Never copy exact OCR/on-screen text" in SIGLIP_PROMPT

    qwen_vi = get_qwen_prompt("vi")
    qwen_en = get_qwen_prompt("en")
    assert "mô tả tìm kiếm tiếng Việt" in qwen_vi
    assert "tuyệt đối không chép nội dung chữ" in qwen_vi
    assert "natural English search description" in qwen_en
    assert "never copy exact text" in qwen_en
    for prompt in (qwen_vi, qwen_en):
        assert "15-35" in prompt
        assert "EmbeddingRewrite JSON" in prompt


def test_es_prompts_match_extract_language_and_unique_clue_rules():
    vi_prompt = get_es_plan_prompt("vi")
    en_prompt = get_es_plan_prompt("en")

    assert "caption.unique_clues: tiếng Việt" in vi_prompt
    assert "object.objects_list: danh từ chung tiếng Anh" in vi_prompt
    assert "Tránh chữ trên màn hình, logo, timestamp" in vi_prompt
    assert 'dùng "umbrella", "car"' in vi_prompt
    assert "All caption fields and object labels must be in English" in en_prompt
    assert "Avoid on-screen text, logos, timestamps" in en_prompt
    assert 'use "umbrella" and "car"' in en_prompt
    for prompt in (vi_prompt, en_prompt):
        assert "fields`" in prompt
        assert "Omit any field" in prompt or "phải bỏ qua" in prompt


def test_merger_only_populates_emitted_es_fields():
    plan = ESQueryPlan(
        task_type=TaskType.KIS,
        fields=[
            ESFieldQuery(field="ocr.ocr_concat", values=["Vinamilk"]),
            ESFieldQuery(field="object.objects_list", values=["sign"]),
        ],
    )
    parsed = ParallelQueryMerger.merge(
        raw_query="Tìm biển ghi chữ Vinamilk",
        language="vi",
        task_type_override=None,
        siglip=_branch(EmbeddingRewrite(query="a sign")),
        qwen=_branch(EmbeddingRewrite(query="một tấm biển có chữ")),
        es=_branch(plan),
        provider_model="test:model",
    )

    assert parsed.ocr_queries == ["Vinamilk"]
    assert parsed.object_queries == ["sign"]
    assert parsed.caption_caption_queries == []
    assert parsed.caption_scene_queries == []
    assert parsed.caption_actions == []
    assert parsed.search_strategy.ocr is True
    assert parsed.search_strategy.object is True


def test_merger_keeps_successful_branches_when_es_fails():
    parsed = ParallelQueryMerger.merge(
        raw_query="người đi xe đạp",
        language="vi",
        task_type_override=TaskType.KIS,
        siglip=_branch(EmbeddingRewrite(query="a person riding a bicycle")),
        qwen=_branch(EmbeddingRewrite(query="một người đang đi xe đạp")),
        es=_branch(status="error", error="timeout"),
        provider_model="test:model",
    )

    assert parsed.understanding_source == "llm"
    assert parsed.siglip_embedding_query == "a person riding a bicycle"
    assert parsed.qwen_embedding_query == "một người đang đi xe đạp"
    assert parsed.search_strategy.visual is True
    assert parsed.search_strategy.caption is True
    assert parsed.search_strategy.ocr is False
    assert "es: timeout" in (parsed.understanding_fallback_reason or "")


def test_event_merger_keeps_fields_returned_inside_event_queries():
    segment = EventSegment(
        event_id="event_1",
        order=0,
        raw_event="A person opens a window",
        is_anchor=True,
    )
    es_plan = ESQueryPlan(
        task_type=TaskType.KIS,
        event_queries=[
            EventQueryPlan(
                event_id="event_1",
                order=0,
                raw_event=segment.raw_event,
                siglip_query="person opening a window",
                qwen_query="a person opens a window",
                fields=[
                    ESFieldQuery(
                        field="caption.actions",
                        values=["opens a window"],
                    ),
                    ESFieldQuery(
                        field="object.objects_list",
                        values=["window"],
                    ),
                ],
                is_anchor=True,
            )
        ],
    )

    event = build_event_query(
        segment,
        _branch(EmbeddingRewrite(query="person opening a window")),
        _branch(EmbeddingRewrite(query="a person opens a window")),
        _branch(es_plan),
    )

    assert event.caption_actions == ["opens a window"]
    assert event.object_queries == ["window"]


class ConcurrentFakeClient:
    def __init__(self, delay: float = 0.05, events: list[str] | None = None):
        self.delay = delay
        self.events = events or ["Người đang đi xe đạp"]
        self.started = 0
        self.max_in_flight = 0
        self.in_flight = 0
        self.beta = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(parse=self.parse))
        )

    async def parse(self, **kwargs):
        self.started += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(self.delay)
        schema = kwargs["response_format"]
        if schema is EmbeddingRewrite:
            system = kwargs["messages"][0]["content"]
            user = kwargs["messages"][1]["content"]
            event_text = next((event for event in self.events if event in user), self.events[0])
            value = EmbeddingRewrite(
                query=f"visual {event_text}" if "SigLIP" in system else f"semantic {event_text}"
            )
        elif schema in (ESQueryPlan, EventESPlan):
            fields = [
                ESFieldQuery(
                    field="caption.actions", values=["người đang đi xe đạp"]
                )
            ]
            value = (
                ESQueryPlan(task_type=TaskType.KIS, fields=fields)
                if schema is ESQueryPlan
                else EventESPlan(fields=fields)
            )
        else:
            value = EventDecomposition(
                events=[
                    EventSegment(
                        event_id=f"event_{index + 1}",
                        order=index,
                        raw_event=event,
                        is_anchor=index == len(self.events) - 1,
                    )
                    for index, event in enumerate(self.events)
                ]
            )
        self.in_flight -= 1
        usage = SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=value))],
            usage=usage,
        )


@pytest.mark.asyncio
async def test_parallel_service_overlaps_initial_requests(monkeypatch):
    monkeypatch.setattr(settings, "QUERY_UNDERSTANDING_ENABLED", True)
    monkeypatch.setattr(settings, "QUERY_UNDERSTANDING_MAX_RETRIES", 0)
    client = ConcurrentFakeClient()
    service = ParallelQueryUnderstandingService(client=client)

    started = time.perf_counter()
    parsed = await service.parse_query(
        "Người đang đi xe đạp", task_type_override=TaskType.KIS
    )
    elapsed = time.perf_counter() - started

    assert client.started == 4
    assert client.max_in_flight == 4
    assert elapsed < 0.12
    assert parsed.caption_actions == ["người đang đi xe đạp"]
    assert parsed.event_queries[0].siglip_query == "visual Người đang đi xe đạp"
    assert parsed.event_queries[0].caption_actions == ["người đang đi xe đạp"]
    assert parsed.understanding_branch_metrics["siglip"]["status"] == "success"
    assert parsed.understanding_branch_metrics["total"]["latency_ms"] > 0


@pytest.mark.asyncio
async def test_multi_event_runs_old_qe_for_every_event_in_parallel(monkeypatch):
    monkeypatch.setattr(settings, "QUERY_UNDERSTANDING_ENABLED", True)
    monkeypatch.setattr(settings, "QUERY_UNDERSTANDING_MAX_RETRIES", 0)
    client = ConcurrentFakeClient(
        delay=0.02,
        events=["Người bước vào phòng", "Người mở cửa sổ"],
    )
    service = ParallelQueryUnderstandingService(client=client)

    parsed = await service.parse_query(
        "Người bước vào phòng, sau đó mở cửa sổ",
        task_type_override=TaskType.KIS,
    )

    assert client.started == 10  # 4 initial branches + 2 events x 3 old QE branches
    assert client.max_in_flight == 6
    assert [event.siglip_query for event in parsed.event_queries] == [
        "visual Người bước vào phòng",
        "visual Người mở cửa sổ",
    ]
    assert [event.qwen_query for event in parsed.event_queries] == [
        "semantic Người bước vào phòng",
        "semantic Người mở cửa sổ",
    ]
    assert parsed.understanding_branch_metrics["events"]["event_1"]["es"]["status"] == "success"


@pytest.mark.asyncio
async def test_multi_event_recomputes_strategy_from_enriched_event_fields(monkeypatch):
    monkeypatch.setattr(settings, "QUERY_UNDERSTANDING_ENABLED", True)
    service = ParallelQueryUnderstandingService(client=object())

    segments = EventDecomposition(
        events=[
            EventSegment(
                event_id="event_1",
                order=0,
                raw_event="A person enters a room",
            ),
            EventSegment(
                event_id="event_2",
                order=1,
                raw_event="The person opens a window",
                is_anchor=True,
            ),
        ]
    )

    async def fake_run_branch(*, branch, **_kwargs):
        if branch == "event_split":
            return _branch(segments)
        if branch == "es":
            return _branch(status="error", error="length limit")
        if branch.endswith(".es"):
            return _branch(
                ESQueryPlan(
                    task_type=TaskType.KIS,
                    fields=[
                        ESFieldQuery(
                            field="object.objects_list",
                            values=["window"],
                        )
                    ],
                )
            )
        if branch.endswith("siglip") or branch == "siglip":
            return _branch(EmbeddingRewrite(query="visual event"))
        if branch.endswith("qwen") or branch == "qwen":
            return _branch(EmbeddingRewrite(query="semantic event"))
        raise AssertionError(f"Unexpected branch: {branch}")

    monkeypatch.setattr(service, "_run_branch", fake_run_branch)

    parsed = await service.parse_query(
        "A person enters a room, then opens a window",
        task_type_override=TaskType.KIS,
        language="en",
    )

    assert [event.object_queries for event in parsed.event_queries] == [
        ["window"],
        ["window"],
    ]
    assert parsed.search_strategy.object is True
