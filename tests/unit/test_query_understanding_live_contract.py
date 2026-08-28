from types import SimpleNamespace

import pytest

from app.core.config import settings
from app.domain.enums import TaskType
from app.domain.query import ParsedQuery
from app.query_understanding.service import QueryUnderstandingService


class FakeParseClient:
    def __init__(
        self, parsed: ParsedQuery | None = None, error: Exception | None = None
    ):
        self.parsed = parsed
        self.error = error
        self.calls: list[dict] = []
        self.beta = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(parse=self.parse))
        )

    async def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=self.parsed))]
        )


@pytest.mark.asyncio
async def test_live_qu_uses_structured_output_and_marks_llm(monkeypatch):
    monkeypatch.setattr(settings, "QUERY_UNDERSTANDING_ENABLED", True)
    monkeypatch.setattr(
        settings, "AZURE_FOUNDRY_ENDPOINT", "https://foundry.example/openai/v1"
    )
    monkeypatch.setattr(settings, "AZURE_FOUNDRY_API_KEY", "test-key")
    monkeypatch.setattr(settings, "QUERY_UNDERSTANDING_MAX_RETRIES", 0)
    parsed_response = ParsedQuery(
        raw_query="ignored",
        retrieval_query="man rides bicycle",
        siglip_embedding_query="a man riding a bicycle",
        qwen_embedding_query="người đàn ông đang đạp xe",
        task_type=TaskType.KIS,
        caption_caption_queries=["nguoi dan ong", "dap xe"],
        caption_actions=["dap xe"],
    )
    client = FakeParseClient(parsed_response)

    result = await QueryUnderstandingService(client=client).parse_query(
        "nguoi dan ong dap xe"
    )

    assert result.understanding_source == "llm"
    assert result.raw_query == "nguoi dan ong dap xe"
    assert result.caption_caption_queries == ["nguoi dan ong dap xe"]
    assert result.siglip_embedding_query == "a man riding a bicycle"
    assert result.qwen_embedding_query == "người đàn ông đang đạp xe"
    assert client.calls[0]["response_format"] is ParsedQuery
    assert client.calls[0]["model"] == settings.AZURE_FOUNDRY_DEPLOYMENT
    assert client.calls[0]["timeout"] == settings.QUERY_UNDERSTANDING_TIMEOUT_SECONDS
    assert "temperature" not in client.calls[0]
    assert (
        client.calls[0]["reasoning_effort"]
        == settings.QUERY_UNDERSTANDING_REASONING_EFFORT
    )
    assert (
        client.calls[0]["max_completion_tokens"]
        == settings.QUERY_UNDERSTANDING_MAX_COMPLETION_TOKENS
    )
    assert client.calls[0]["verbosity"] == "low"
    assert "object.objects_list" in client.calls[0]["messages"][0]["content"]
    assert "siglip_embedding_query" in client.calls[0]["messages"][0]["content"]


@pytest.mark.asyncio
async def test_production_policy_uses_raw_fallback_not_mock(monkeypatch):
    monkeypatch.setattr(settings, "QUERY_UNDERSTANDING_ENABLED", True)
    monkeypatch.setattr(
        settings, "AZURE_FOUNDRY_ENDPOINT", "https://foundry.example/openai/v1"
    )
    monkeypatch.setattr(settings, "AZURE_FOUNDRY_API_KEY", "test-key")
    monkeypatch.setattr(settings, "QUERY_UNDERSTANDING_MAX_RETRIES", 0)
    monkeypatch.setattr(settings, "QUERY_UNDERSTANDING_ALLOW_MOCK_FALLBACK", False)

    result = await QueryUnderstandingService(
        client=FakeParseClient(error=TimeoutError("timed out"))
    ).parse_query("tim xe buyt")

    assert result.understanding_source == "raw_fallback"
    assert result.retrieval_query == "tim xe buyt"
    assert result.understanding_fallback_reason
