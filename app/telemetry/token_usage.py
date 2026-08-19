from pydantic import BaseModel

MODEL_PRICING = {
    "gpt-5.4-mini": {"input_per_1k": 0.00015, "output_per_1k": 0.0006},
    "gpt-4o-mini": {"input_per_1k": 0.00015, "output_per_1k": 0.0006},
    "default": {"input_per_1k": 0.00020, "output_per_1k": 0.0008},
}


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


def estimate_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate cost in USD based on input and output token counts."""
    pricing = MODEL_PRICING.get(model_name, MODEL_PRICING["default"])
    input_cost = (input_tokens / 1000.0) * pricing["input_per_1k"]
    output_cost = (output_tokens / 1000.0) * pricing["output_per_1k"]
    return round(input_cost + output_cost, 6)
