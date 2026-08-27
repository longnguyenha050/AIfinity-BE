import pytest

from app.domain.query import ParsedQuery
from app.retrieval.base import EngineTraceInfo
from app.telemetry.token_usage import (
    TokenUsageSummary,
    compute_token_usage_summary,
    estimate_cost,
)


def test_estimate_cost_pricing_models():
    # gpt-5.6-luna (input $0.00025, output $0.0010 per 1k)
    cost_luna = estimate_cost("azure_foundry:gpt-5.6-luna", 1000, 1000)
    assert cost_luna == pytest.approx(0.00125, abs=1e-6)

    # gpt-5.4-mini (input $0.00015, output $0.0006 per 1k)
    cost_mini = estimate_cost("gpt-5.4-mini", 2000, 1000)
    assert cost_mini == pytest.approx(0.0009, abs=1e-6)

    # gpt-4o-mini
    cost_4o_mini = estimate_cost("gpt-4o-mini", 1000, 1000)
    assert cost_4o_mini == pytest.approx(0.00075, abs=1e-6)

    # Unknown model (default: input $0.00020, output $0.0008 per 1k)
    cost_default = estimate_cost("custom-model", 1000, 1000)
    assert cost_default == pytest.approx(0.0010, abs=1e-6)

    # Zero or None inputs
    assert estimate_cost(None, 0, 0) == 0.0
    assert estimate_cost("gpt-5.6-luna", -10, -5) == 0.0


def test_compute_token_usage_summary_empty():
    summary = compute_token_usage_summary(None, None)
    assert isinstance(summary, TokenUsageSummary)
    assert summary.total_tokens == 0
    assert summary.input_tokens == 0
    assert summary.output_tokens == 0
    assert summary.estimated_cost_usd == 0.0
    assert summary.query_understanding is None
    assert summary.reranker is None
    assert summary.qa is None
    assert summary.breakdown_by_branch == {}


def test_compute_token_usage_single_qu():
    parsed = ParsedQuery(
        raw_query="Tìm xe ô tô",
        task_type="KIS",
        retrieval_query="Tìm xe ô tô",
        understanding_model="azure_foundry:gpt-5.6-luna",
        understanding_branch_metrics={
            "single": {
                "input_tokens": 1500,
                "output_tokens": 200,
                "reasoning_tokens": 50,
                "model": "gpt-5.6-luna",
            }
        },
    )
    summary = compute_token_usage_summary(parsed, [])
    # output_tokens (200) already includes reasoning (50); total is NOT 1500+200+50.
    assert summary.total_tokens == 1700
    assert summary.input_tokens == 1500
    assert summary.output_tokens == 200
    assert summary.reasoning_tokens == 50
    assert summary.query_understanding is not None
    assert summary.query_understanding.total_tokens == 1700
    assert "qu.single" in summary.breakdown_by_branch
    assert summary.breakdown_by_branch["qu.single"].input_tokens == 1500


def test_compute_token_usage_parallel_multi_event():
    parsed = ParsedQuery(
        raw_query="Người nấu ăn",
        task_type="KIS",
        retrieval_query="Người nấu ăn",
        understanding_model="azure_foundry:gpt-5.6-luna",
        understanding_branch_metrics={
            "siglip": {"input_tokens": 300, "output_tokens": 20, "model": "gpt-5.6-luna"},
            "qwen": {"input_tokens": 350, "output_tokens": 30, "model": "gpt-5.6-luna"},
            "es": {"input_tokens": 1000, "output_tokens": 200, "model": "gpt-5.6-luna"},
            "event_split": {"input_tokens": 400, "output_tokens": 50, "model": "gpt-5.6-luna"},
            "events": {
                "event_1": {
                    "siglip": {"input_tokens": 200, "output_tokens": 15, "model": "gpt-5.6-luna"},
                    "qwen": {"input_tokens": 250, "output_tokens": 20, "model": "gpt-5.6-luna"},
                    "es": {"input_tokens": 800, "output_tokens": 150, "model": "gpt-5.6-luna"},
                },
                "event_2": {
                    "siglip": {"input_tokens": 200, "output_tokens": 15, "model": "gpt-5.6-luna"},
                    "qwen": {"input_tokens": 250, "output_tokens": 20, "model": "gpt-5.6-luna"},
                    "es": {"input_tokens": 800, "output_tokens": 150, "model": "gpt-5.6-luna"},
                },
            },
        },
    )

    summary = compute_token_usage_summary(parsed, [])
    # 300+350+1000+400 + (200+250+800)*2 = 2050 + 2500 = 4550 input tokens
    # 20+30+200+50 + (15+20+150)*2 = 300 + 370 = 670 output tokens
    assert summary.input_tokens == 4550
    assert summary.output_tokens == 670
    assert summary.total_tokens == 4550 + 670
    assert "event_1.siglip" in summary.breakdown_by_branch
    assert "event_2.es" in summary.breakdown_by_branch
    assert "qu.event_split" in summary.breakdown_by_branch


def test_compute_token_usage_combined_with_reranker_and_qa():
    parsed = ParsedQuery(
        raw_query="Người trong xe",
        task_type="QA",
        retrieval_query="Người trong xe",
        understanding_model="azure_foundry:gpt-5.6-luna",
        understanding_branch_metrics={
            "single": {"input_tokens": 1000, "output_tokens": 100, "model": "gpt-5.6-luna"}
        },
    )
    traces = [
        EngineTraceInfo(
            engine="text_llm_reranker",
            retrieval_mode="live",
            input_tokens=2000,
            output_tokens=300,
            reasoning_tokens=50,
            model="azure_foundry:gpt-5.6-luna",
        ),
        EngineTraceInfo(
            engine="qa_solver",
            retrieval_mode="live",
            input_tokens=1200,
            output_tokens=50,
            model="azure_foundry:gpt-5.6-luna",
        ),
    ]

    summary = compute_token_usage_summary(parsed, traces)
    assert summary.query_understanding is not None
    assert summary.query_understanding.total_tokens == 1100
    # output_tokens (300) already includes reasoning (50); total is NOT 2000+300+50.
    assert summary.reranker.total_tokens == 2300
    assert summary.qa is not None
    assert summary.qa.total_tokens == 1250
    assert summary.total_tokens == 1100 + 2300 + 1250
    assert summary.estimated_cost_usd > 0
