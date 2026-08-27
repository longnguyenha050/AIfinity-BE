from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

# Pricing per 1K tokens (USD)
MODEL_PRICING: dict[str, dict[str, float]] = {
    "gpt-5.6-luna": {"input_per_1k": 0.00025, "output_per_1k": 0.0010},
    "gpt-5.4-mini": {"input_per_1k": 0.00015, "output_per_1k": 0.0006},
    "gpt-5-nano": {"input_per_1k": 0.00010, "output_per_1k": 0.0004},
    "gpt-4o-mini": {"input_per_1k": 0.00015, "output_per_1k": 0.0006},
    "gpt-4o": {"input_per_1k": 0.00250, "output_per_1k": 0.0100},
    "default": {"input_per_1k": 0.00020, "output_per_1k": 0.0008},
}


def estimate_cost(model_name: str | None, input_tokens: int, output_tokens: int) -> float:
    """Estimate cost in USD based on model name and input/output token counts."""
    clean_name = (model_name or "").lower()
    pricing = MODEL_PRICING["default"]
    for key, p in MODEL_PRICING.items():
        if key != "default" and key in clean_name:
            pricing = p
            break
    input_cost = (max(0, input_tokens) / 1000.0) * pricing["input_per_1k"]
    output_cost = (max(0, output_tokens) / 1000.0) * pricing["output_per_1k"]
    return round(input_cost + output_cost, 6)


def _billed_total(input_tokens: int, output_tokens: int) -> int:
    """Billed token total for a stage.

    ``output_tokens`` is ``usage.completion_tokens``, which already
    includes reasoning tokens.  ``reasoning_tokens`` is a breakdown field
    only and must NEVER be added on top of output_tokens.
    """
    return max(0, input_tokens) + max(0, output_tokens)


class StageTokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    model: str | None = None
    estimated_cost_usd: float = 0.0


class TokenUsageSummary(BaseModel):
    total_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_cost_usd: float = 0.0
    query_understanding: StageTokenUsage | None = None
    reranker: StageTokenUsage | None = None
    qa: StageTokenUsage | None = None
    breakdown_by_branch: dict[str, StageTokenUsage] = Field(default_factory=dict)


# Backward-compatibility alias
class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


def compute_token_usage_summary(
    parsed_query: Any = None,
    engine_traces: list[dict[str, Any] | Any] | None = None,
) -> TokenUsageSummary:
    """Aggregate token consumption and estimated cost across Query Understanding, Reranker, and QA.

    Convention: ``output_tokens`` is ``usage.completion_tokens`` (already
    includes reasoning tokens).  ``reasoning_tokens`` is kept as a breakdown
    field only and is never added again to totals or cost.
    """
    summary = TokenUsageSummary()

    # 1. Aggregate Query Understanding tokens
    qu_in = 0
    qu_out = 0
    qu_reas = 0
    qu_model = None

    if parsed_query is not None:
        metrics = getattr(parsed_query, "understanding_branch_metrics", None)
        if isinstance(metrics, dict):
            for branch_name, branch_data in metrics.items():
                if branch_name == "events" and isinstance(branch_data, dict):
                    # Multi-event nested branches
                    for event_id, event_branches in branch_data.items():
                        if isinstance(event_branches, dict):
                            for sub_name, sub_data in event_branches.items():
                                if isinstance(sub_data, dict):
                                    in_tok = int(sub_data.get("input_tokens") or 0)
                                    out_tok = int(sub_data.get("output_tokens") or 0)
                                    reas_tok = int(sub_data.get("reasoning_tokens") or 0)
                                    model = sub_data.get("model") or getattr(
                                        parsed_query, "understanding_model", None
                                    )
                                    if in_tok or out_tok or reas_tok:
                                        qu_in += in_tok
                                        qu_out += out_tok
                                        qu_reas += reas_tok
                                        if not qu_model and model:
                                            qu_model = str(model)
                                        branch_key = f"{event_id}.{sub_name}"
                                        summary.breakdown_by_branch[branch_key] = StageTokenUsage(
                                            input_tokens=in_tok,
                                            output_tokens=out_tok,
                                            reasoning_tokens=reas_tok,
                                            total_tokens=_billed_total(in_tok, out_tok),
                                            model=str(model) if model else None,
                                            estimated_cost_usd=estimate_cost(
                                                str(model) if model else None,
                                                in_tok,
                                                out_tok,
                                            ),
                                        )
                elif isinstance(branch_data, dict) and branch_name != "total":
                    in_tok = int(branch_data.get("input_tokens") or 0)
                    out_tok = int(branch_data.get("output_tokens") or 0)
                    reas_tok = int(branch_data.get("reasoning_tokens") or 0)
                    model = branch_data.get("model") or getattr(
                        parsed_query, "understanding_model", None
                    )
                    if in_tok or out_tok or reas_tok:
                        qu_in += in_tok
                        qu_out += out_tok
                        qu_reas += reas_tok
                        if not qu_model and model:
                            qu_model = str(model)
                        summary.breakdown_by_branch[f"qu.{branch_name}"] = StageTokenUsage(
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                            reasoning_tokens=reas_tok,
                            total_tokens=_billed_total(in_tok, out_tok),
                            model=str(model) if model else None,
                            estimated_cost_usd=estimate_cost(
                                str(model) if model else None,
                                in_tok,
                                out_tok,
                            ),
                        )

        if not qu_model:
            qu_model = getattr(parsed_query, "understanding_model", None)

    if qu_in > 0 or qu_out > 0 or qu_reas > 0:
        qu_total = _billed_total(qu_in, qu_out)
        qu_cost = estimate_cost(qu_model, qu_in, qu_out)
        summary.query_understanding = StageTokenUsage(
            input_tokens=qu_in,
            output_tokens=qu_out,
            reasoning_tokens=qu_reas,
            total_tokens=qu_total,
            model=str(qu_model) if qu_model else None,
            estimated_cost_usd=qu_cost,
        )
        summary.input_tokens += qu_in
        summary.output_tokens += qu_out
        summary.reasoning_tokens += qu_reas
        summary.total_tokens += qu_total
        summary.estimated_cost_usd = round(summary.estimated_cost_usd + qu_cost, 6)

    # 2. Aggregate Reranker & QA tokens from engine_traces
    if engine_traces:
        rerank_in = 0
        rerank_out = 0
        rerank_reas = 0
        rerank_model = None

        qa_in = 0
        qa_out = 0
        qa_reas = 0
        qa_model = None

        for trace in engine_traces:
            trace_dict = (
                trace.model_dump()
                if hasattr(trace, "model_dump")
                else (trace if isinstance(trace, dict) else {})
            )
            engine_name = trace_dict.get("engine", "")
            in_tok = int(trace_dict.get("input_tokens") or 0)
            out_tok = int(trace_dict.get("output_tokens") or 0)
            reas_tok = int(trace_dict.get("reasoning_tokens") or 0)
            model = trace_dict.get("model")

            if "rerank" in engine_name and (in_tok or out_tok or reas_tok):
                rerank_in += in_tok
                rerank_out += out_tok
                rerank_reas += reas_tok
                if not rerank_model and model:
                    rerank_model = str(model)
                summary.breakdown_by_branch[engine_name] = StageTokenUsage(
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    reasoning_tokens=reas_tok,
                    total_tokens=_billed_total(in_tok, out_tok),
                    model=str(model) if model else None,
                    estimated_cost_usd=estimate_cost(
                        str(model) if model else None, in_tok, out_tok
                    ),
                )

            elif "qa" in engine_name and (in_tok or out_tok or reas_tok):
                qa_in += in_tok
                qa_out += out_tok
                qa_reas += reas_tok
                if not qa_model and model:
                    qa_model = str(model)
                summary.breakdown_by_branch[engine_name] = StageTokenUsage(
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    reasoning_tokens=reas_tok,
                    total_tokens=_billed_total(in_tok, out_tok),
                    model=str(model) if model else None,
                    estimated_cost_usd=estimate_cost(
                        str(model) if model else None, in_tok, out_tok
                    ),
                )

        if rerank_in > 0 or rerank_out > 0 or rerank_reas > 0:
            rerank_total = _billed_total(rerank_in, rerank_out)
            rerank_cost = estimate_cost(rerank_model, rerank_in, rerank_out)
            summary.reranker = StageTokenUsage(
                input_tokens=rerank_in,
                output_tokens=rerank_out,
                reasoning_tokens=rerank_reas,
                total_tokens=rerank_total,
                model=str(rerank_model) if rerank_model else None,
                estimated_cost_usd=rerank_cost,
            )
            summary.input_tokens += rerank_in
            summary.output_tokens += rerank_out
            summary.reasoning_tokens += rerank_reas
            summary.total_tokens += rerank_total
            summary.estimated_cost_usd = round(summary.estimated_cost_usd + rerank_cost, 6)

        if qa_in > 0 or qa_out > 0 or qa_reas > 0:
            qa_total = _billed_total(qa_in, qa_out)
            qa_cost = estimate_cost(qa_model, qa_in, qa_out)
            summary.qa = StageTokenUsage(
                input_tokens=qa_in,
                output_tokens=qa_out,
                reasoning_tokens=qa_reas,
                total_tokens=qa_total,
                model=str(qa_model) if qa_model else None,
                estimated_cost_usd=qa_cost,
            )
            summary.input_tokens += qa_in
            summary.output_tokens += qa_out
            summary.reasoning_tokens += qa_reas
            summary.total_tokens += qa_total
            summary.estimated_cost_usd = round(summary.estimated_cost_usd + qa_cost, 6)

    return summary
