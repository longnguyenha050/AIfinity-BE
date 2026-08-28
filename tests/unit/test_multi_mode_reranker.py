from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.config import Settings, settings
from app.domain.candidate import create_candidate
from app.domain.enums import SearchEngineType, TaskType
from app.domain.query import ParsedQuery, QueryRequest
from app.fusion.rrf import FusedCandidate
from app.keyframes.image_resolver import encode_image_to_data_url
from app.reranking.hybrid import HybridReranker
from app.reranking.orchestrator import RerankOrchestrator
from app.reranking.vlm import VLMReranker
from app.reranking.vlm_prompts import build_vlm_content_blocks


def _make_fused_candidates(count: int = 10) -> list[FusedCandidate]:
    candidates = []
    for i in range(count):
        cand = create_candidate(
            video_id=f"L01_V00{i + 1}",
            frame_id=(i + 1) * 100,
            source=SearchEngineType.VISUAL,
            score=1.0 / (i + 1),
            rank=i + 1,
            metadata={
                "caption": {
                    "caption": f"Sample caption {i}",
                    "actions": [f"action {i}"],
                },
                "keyframe_index": i + 1,
                "point_id": f"uuid-{i}",
            },
        )
        candidates.append(FusedCandidate(candidate=cand, fused_score=1.0 / (i + 1)))
    return candidates


@pytest.mark.asyncio
async def test_orchestrator_off_mode():
    orchestrator = RerankOrchestrator(mode="off")
    assert not orchestrator.requires_es_enrichment
    assert orchestrator.active_mode == "off"

    candidates = _make_fused_candidates(5)
    results = await orchestrator.rerank("test query", candidates, top_k=5)

    assert len(results) == 5
    assert results[0].rerank_mode == "off"
    assert results[0].final_score == pytest.approx(1.0)  # max RRF normalized
    assert len(orchestrator.last_traces) == 1
    assert orchestrator.last_traces[0].retrieval_mode == "disabled"


@pytest.mark.asyncio
async def test_orchestrator_text_mode():
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps({"e": [{"i": 0, "s": 1.0}, {"i": 1, "s": 0.5}]})
            )
        )
    ]
    mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

    orchestrator = RerankOrchestrator(client=mock_client, mode="text")
    assert orchestrator.requires_es_enrichment
    assert orchestrator.active_mode == "text"

    candidates = _make_fused_candidates(2)
    results = await orchestrator.rerank("test query", candidates, top_k=2)

    assert len(results) == 2
    assert results[0].rerank_mode == "text"
    assert results[0].text_llm_score == 1.0
    # Expected: (1 - 0.6) * 1.0 + 0.6 * 1.0 = 1.0
    assert results[0].final_score == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_vlm_reranker_scoring_and_fallback(monkeypatch):
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(message=MagicMock(content=json.dumps({"e": [{"i": 0, "s": 0.90}]})))
    ]
    mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

    vlm = VLMReranker(client=mock_client, top_k=5)
    assert not vlm.requires_es_enrichment

    candidates = _make_fused_candidates(3)

    async def mock_batch(cands):
        return {c.candidate_id: "data:image/webp;base64,sample" for c in cands}

    monkeypatch.setattr("app.reranking.vlm.resolve_candidate_images_batch", mock_batch)

    results = await vlm.rerank("test visual query", candidates, top_k=3)
    assert len(results) == 3
    assert results[0].rerank_mode == "vlm"
    assert results[0].vlm_score == pytest.approx(0.90)
    # Expected final score = 0.4 * 1.0 + 0.6 * 0.90 = 0.94
    assert results[0].final_score == pytest.approx(0.94)


@pytest.mark.asyncio
async def test_vlm_pool_larger_than_top_k_preserves_remaining_pool(monkeypatch):
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(message=MagicMock(content=json.dumps({"e": [{"i": 0, "s": 0.95}]})))
    ]
    mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

    vlm = VLMReranker(client=mock_client, top_k=5)
    candidates = _make_fused_candidates(10)

    async def mock_batch(cands):
        return {c.candidate_id: "data:image/webp;base64,sample" for c in cands}

    monkeypatch.setattr("app.reranking.vlm.resolve_candidate_images_batch", mock_batch)

    results = await vlm.rerank("test visual query", candidates, top_k=10)
    # All 10 candidates must be returned
    assert len(results) == 10
    # Top candidate was evaluated by VLM
    assert results[0].vlm_score == pytest.approx(0.95)
    # Candidates outside Top-VLM pool (ranks 6..10) preserve RRF score with evidence
    outside_cands = [
        r for r in results if r.evidence == ["Outside Top-VLM evaluation pool"]
    ]
    assert len(outside_cands) == 5


@pytest.mark.asyncio
async def test_vlm_batches_candidates_with_bounded_concurrency(monkeypatch):
    monkeypatch.setattr(settings, "VLM_RERANK_BATCH_SIZE", 2)
    monkeypatch.setattr(settings, "VLM_RERANK_CONCURRENCY", 2)
    monkeypatch.setattr(settings, "VLM_RERANK_MAX_RETRIES", 0)
    active = 0
    max_active = 0

    async def create(**kwargs):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.01)
        content = kwargs["messages"][1]["content"]
        image_count = sum(block["type"] == "image_url" for block in content)
        active -= 1
        return MagicMock(
            choices=[
                MagicMock(
                    message=MagicMock(
                        content=json.dumps(
                            {"e": [{"i": index, "s": 0.8} for index in range(image_count)]}
                        )
                    )
                )
            ]
        )

    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=create)

    async def mock_batch(cands):
        return {c.candidate_id: "data:image/webp;base64,sample" for c in cands}

    monkeypatch.setattr("app.reranking.vlm.resolve_candidate_images_batch", mock_batch)
    results = await VLMReranker(client=mock_client, top_k=5).rerank(
        "query", _make_fused_candidates(5), top_k=5
    )

    assert mock_client.chat.completions.create.await_count == 3
    assert max_active == 2
    assert sum(result.vlm_score is not None for result in results) == 5


@pytest.mark.asyncio
async def test_vlm_batch_failure_isolated_to_failed_candidates(monkeypatch):
    monkeypatch.setattr(settings, "VLM_RERANK_BATCH_SIZE", 2)
    monkeypatch.setattr(settings, "VLM_RERANK_CONCURRENCY", 2)
    monkeypatch.setattr(settings, "VLM_RERANK_MAX_RETRIES", 0)
    call_number = 0

    async def create(**kwargs):
        nonlocal call_number
        call_number += 1
        if call_number == 2:
            raise TimeoutError("batch timeout")
        content = kwargs["messages"][1]["content"]
        image_count = sum(block["type"] == "image_url" for block in content)
        return MagicMock(
            choices=[
                MagicMock(
                    message=MagicMock(
                        content=json.dumps(
                            {"e": [{"i": index, "s": 0.9} for index in range(image_count)]}
                        )
                    )
                )
            ]
        )

    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=create)

    async def mock_batch(cands):
        return {c.candidate_id: "data:image/webp;base64,sample" for c in cands}

    monkeypatch.setattr("app.reranking.vlm.resolve_candidate_images_batch", mock_batch)
    vlm = VLMReranker(client=mock_client, top_k=5)
    results = await vlm.rerank("query", _make_fused_candidates(5), top_k=5)

    assert len(results) == 5
    assert sum(result.vlm_score is not None for result in results) == 3
    assert vlm.last_traces[0].retrieval_mode == "error"
    assert "1/3 VLM batches failed" in (vlm.last_traces[0].fallback_reason or "")


@pytest.mark.asyncio
async def test_vlm_partial_missing_images(monkeypatch):
    mock_client = MagicMock()
    # Model only receives index 0 and 1 because candidate #1 had no image
    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps({"e": [{"i": 0, "s": 1.0}, {"i": 1, "s": 0.8}]})
            )
        )
    ]
    mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

    vlm = VLMReranker(client=mock_client)
    candidates = _make_fused_candidates(3)

    # Candidate 0 and 2 have images, Candidate 1 has None
    async def mock_batch(cands):
        return {
            cands[0].candidate_id: "data:image/webp;base64,img0",
            cands[1].candidate_id: None,
            cands[2].candidate_id: "data:image/webp;base64,img2",
        }

    monkeypatch.setattr("app.reranking.vlm.resolve_candidate_images_batch", mock_batch)

    results = await vlm.rerank("test visual query", candidates, top_k=3)
    assert len(results) == 3

    # Candidate 1 must be marked missing image and keep RRF score
    cand1_res = next(
        r
        for r in results
        if r.fused_candidate.candidate.candidate_id
        == candidates[1].candidate.candidate_id
    )
    assert cand1_res.vlm_score is None
    assert "image missing" in cand1_res.evidence[0]


@pytest.mark.asyncio
async def test_vlm_empty_and_out_of_range_and_duplicate_json(monkeypatch):
    mock_client = MagicMock()
    # Model returns empty json list on first call, out of range on second, duplicates on third
    resp1 = MagicMock(
        choices=[MagicMock(message=MagicMock(content=json.dumps({"e": []})))]
    )
    resp2 = MagicMock(
        choices=[
            MagicMock(
                message=MagicMock(
                    content=json.dumps({"e": [{"i": 99, "s": 1.0}, {"i": 0, "s": 0.5}]})
                )
            )
        ]
    )
    resp3 = MagicMock(
        choices=[
            MagicMock(
                message=MagicMock(
                    content=json.dumps({"e": [{"i": 0, "s": 0.8}, {"i": 0, "s": 0.9}]})
                )
            )
        ]
    )
    mock_client.chat.completions.create = AsyncMock(side_effect=[resp1, resp2, resp3])

    async def mock_batch(cands):
        return {c.candidate_id: "data:image/webp;base64,sample" for c in cands}

    monkeypatch.setattr("app.reranking.vlm.resolve_candidate_images_batch", mock_batch)

    vlm = VLMReranker(client=mock_client)
    candidates = _make_fused_candidates(2)

    # 1. Empty response
    res1 = await vlm.rerank("q", candidates, top_k=2)
    assert len(res1) == 2
    assert vlm.last_traces[0].retrieval_mode == "fallback"
    assert "No valid VLM candidate scores" in vlm.last_traces[0].fallback_reason

    # 2. Out of range response (index 99 ignored, index 0 applied)
    res2 = await vlm.rerank("q", candidates, top_k=2)
    assert len(res2) == 2
    assert res2[0].vlm_score == pytest.approx(0.5)

    # 3. Duplicate indices (last one overwrites or earlier parsed)
    res3 = await vlm.rerank("q", candidates, top_k=2)
    assert len(res3) == 2
    assert res3[0].vlm_score in (0.8, 0.9)


@pytest.mark.asyncio
async def test_vlm_client_unavailable_with_images_present(monkeypatch):
    vlm = VLMReranker(client=None)
    candidates = _make_fused_candidates(2)

    async def mock_batch(cands):
        return {c.candidate_id: "data:image/webp;base64,sample" for c in cands}

    monkeypatch.setattr("app.reranking.vlm.resolve_candidate_images_batch", mock_batch)

    results = await vlm.rerank("query", candidates, top_k=2)
    assert len(results) == 2
    assert vlm.last_traces[0].retrieval_mode == "disabled"
    assert "Azure AI Foundry client unavailable" in vlm.last_traces[0].fallback_reason


@pytest.mark.asyncio
async def test_hybrid_reranker_cascading(monkeypatch):
    mock_client = MagicMock()

    # Stage 1 (Text LLM) response
    text_resp = MagicMock()
    text_resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "e": [
                            {"i": 0, "s": 0.8},
                            {"i": 1, "s": 0.9},
                            {"i": 2, "s": 0.3},
                        ]
                    }
                )
            )
        )
    ]

    # Stage 2 (VLM) response
    vlm_resp = MagicMock()
    vlm_resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps({"e": [{"i": 0, "s": 1.0}, {"i": 1, "s": 0.5}]})
            )
        )
    ]

    mock_client.chat.completions.create = AsyncMock(side_effect=[text_resp, vlm_resp])

    async def mock_batch(cands):
        return {c.candidate_id: "data:image/webp;base64,sample" for c in cands}

    monkeypatch.setattr("app.reranking.vlm.resolve_candidate_images_batch", mock_batch)

    hybrid = HybridReranker(client=mock_client)
    assert hybrid.requires_es_enrichment

    candidates = _make_fused_candidates(3)
    results = await hybrid.rerank("hybrid query", candidates, top_k=3)

    assert len(results) == 3
    assert results[0].rerank_mode == "hybrid"
    assert len(hybrid.last_traces) == 2  # Text + VLM traces
    assert hybrid.last_traces[0].engine == "text_llm_reranker"
    assert hybrid.last_traces[1].engine == "vlm_reranker"
    assert hybrid.last_traces[0].database == f"azure_foundry:{settings.AZURE_FOUNDRY_DEPLOYMENT}"
    assert hybrid.last_traces[1].database == f"azure_foundry:{settings.VLM_RERANK_DEPLOYMENT or settings.AZURE_FOUNDRY_DEPLOYMENT}"


@pytest.mark.asyncio
async def test_hybrid_require_text_success_flag(monkeypatch):
    mock_client = MagicMock()
    # Text stage raises exception
    mock_client.chat.completions.create = AsyncMock(
        side_effect=RuntimeError("API error")
    )

    monkeypatch.setattr(settings, "HYBRID_REQUIRE_TEXT_SUCCESS", True)

    hybrid = HybridReranker(client=mock_client)
    candidates = _make_fused_candidates(3)

    results = await hybrid.rerank("hybrid query", candidates, top_k=3)
    assert len(results) == 3
    assert results[0].rerank_mode == "hybrid"
    assert results[0].vlm_score is None  # VLM stage was skipped because text failed


@pytest.mark.asyncio
async def test_hybrid_text_failure_without_require_success_runs_vlm(monkeypatch):
    mock_client = MagicMock()
    # Text stage fails, VLM stage succeeds
    text_error = RuntimeError("Text API failure")
    vlm_resp = MagicMock(
        choices=[
            MagicMock(
                message=MagicMock(content=json.dumps({"e": [{"i": 0, "s": 0.95}]}))
            )
        ]
    )
    mock_client.chat.completions.create = AsyncMock(side_effect=[text_error, vlm_resp])

    async def mock_batch(cands):
        return {c.candidate_id: "data:image/webp;base64,sample" for c in cands}

    monkeypatch.setattr("app.reranking.vlm.resolve_candidate_images_batch", mock_batch)
    monkeypatch.setattr(settings, "HYBRID_REQUIRE_TEXT_SUCCESS", False)

    hybrid = HybridReranker(client=mock_client)
    candidates = _make_fused_candidates(2)

    results = await hybrid.rerank("hybrid query", candidates, top_k=2)
    assert len(results) == 2
    # VLM still executed on Top-5 RRF pool
    assert results[0].vlm_score == pytest.approx(0.95)


def test_legacy_config_precedence():
    # 1. When LLM_RERANK_ENABLED=False is passed and RERANK_MODE is default "text"
    cfg = Settings(
        RERANK_MODE="text", LLM_RERANK_ENABLED=False, _env_file=None
    )
    assert cfg.RERANK_MODE == "off"

    # 2. When explicit RERANK_MODE is passed, it takes precedence
    cfg2 = Settings(
        RERANK_MODE="vlm", LLM_RERANK_ENABLED=False, _env_file=None
    )
    assert cfg2.RERANK_MODE == "vlm"

    # 3. Legacy hyperparameters fallback when new ones are default
    cfg3 = Settings(
        _env_file=None,
        LLM_RERANK_TOP_K=15,
        LLM_RERANK_WEIGHT=0.85,
        LLM_RERANK_TIMEOUT_SECONDS=10.0,
        LLM_RERANK_MAX_COMPLETION_TOKENS=1024,
        LLM_RERANK_MAX_CANDIDATE_CHARS=3000,
        LLM_RERANK_REASONING_EFFORT="low",
    )
    assert cfg3.TEXT_RERANK_TOP_K == 15
    assert cfg3.TEXT_RERANK_WEIGHT == 0.85
    assert cfg3.TEXT_RERANK_TIMEOUT_SECONDS == 10.0
    assert cfg3.TEXT_RERANK_MAX_COMPLETION_TOKENS == 1024
    assert cfg3.TEXT_RERANK_MAX_CANDIDATE_CHARS == 3000
    assert cfg3.TEXT_RERANK_REASONING_EFFORT == "low"


def test_query_request_allows_top_100_vlm_candidates():
    request = QueryRequest(query="test", vlm_rerank_top_k=100)
    assert request.vlm_rerank_top_k == 100
    with pytest.raises(ValueError):
        QueryRequest(query="test", vlm_rerank_top_k=101)


def test_build_vlm_content_blocks():
    candidates = _make_fused_candidates(2)
    parsed = ParsedQuery(
        raw_query="Người đàn ông đạp xe",
        task_type=TaskType.KIS,
        retrieval_query="người đàn ông đạp xe",
        caption_actions=["người đạp xe"],
        object_queries=["bicycle"],
    )
    image_candidates = [
        (0, candidates[0], "data:image/webp;base64,img0"),
        (1, candidates[1], "data:image/webp;base64,img1"),
    ]
    blocks = build_vlm_content_blocks("Người đàn ông đạp xe", parsed, image_candidates)

    assert len(blocks) == 5  # 1 header + 2 text descriptions + 2 image_urls
    assert blocks[0]["type"] == "text"
    assert "Người đàn ông đạp xe" in blocks[0]["text"]
    assert blocks[2]["type"] == "image_url"
    assert blocks[2]["image_url"]["url"] == "data:image/webp;base64,img0"


def test_image_data_url_encoding():
    # Pass through data URLs
    data_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    assert encode_image_to_data_url(data_url) == data_url

    # Non-existent file returns None
    assert encode_image_to_data_url("non_existent_file_xyz.webp") is None
