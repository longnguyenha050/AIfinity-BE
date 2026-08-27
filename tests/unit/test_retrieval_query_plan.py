from app.core.config import settings
from app.domain.enums import TaskType
from app.domain.query import ParsedQuery
from app.retrieval.query_plan import build_search_input


def _parsed(**updates) -> ParsedQuery:
    data = {
        "raw_query": "người đàn ông áo đỏ đạp xe cạnh xe buýt",
        "retrieval_query": "người đàn ông áo đỏ đạp xe cạnh xe buýt",
        "task_type": TaskType.KIS,
        "understanding_source": "llm",
    }
    data.update(updates)
    return ParsedQuery(**data)


def test_query_plan_uses_raw_query_for_all_text_pools_when_qu_disabled(monkeypatch):
    monkeypatch.setattr(settings, "QUERY_UNDERSTANDING_ENABLED", False)
    plan = build_search_input(_parsed())

    assert plan.query_mode == "raw"
    assert plan.visual_queries == [plan.retrieval_query]
    assert plan.semantic_queries == [plan.retrieval_query]
    assert plan.caption_caption_queries == [plan.retrieval_query]
    assert plan.caption_scene_queries == [plan.retrieval_query]
    assert plan.caption_actions == [plan.retrieval_query]
    assert plan.caption_relations == [plan.retrieval_query]
    assert plan.caption_unique_clues == [plan.retrieval_query]
    assert plan.ocr_queries == [plan.retrieval_query]
    assert plan.object_queries == []


def test_query_plan_preserves_each_schema_specific_qu_field(monkeypatch):
    monkeypatch.setattr(settings, "QUERY_UNDERSTANDING_ENABLED", True)
    parsed = _parsed(
        siglip_embedding_query="a man in a red shirt riding a bicycle beside a bus",
        qwen_embedding_query="người đàn ông áo đỏ đang đạp xe bên cạnh xe buýt",
        caption_caption_queries=["người đàn ông đạp xe"],
        caption_scene_queries=["trên đường phố"],
        caption_actions=["người đàn ông đang đạp xe"],
        caption_relations=["người đàn ông đạp xe cạnh xe buýt"],
        caption_unique_clues=["áo đỏ"],
        ocr_queries=["Vinamilk"],
        object_queries=["person", "bicycle", "bus"],
    )
    plan = build_search_input(parsed)

    assert plan.query_mode == "understood"
    assert plan.visual_queries == [parsed.siglip_embedding_query]
    assert plan.semantic_queries == [parsed.qwen_embedding_query]
    assert plan.caption_caption_queries == parsed.caption_caption_queries
    assert plan.caption_scene_queries == parsed.caption_scene_queries
    assert plan.caption_actions == parsed.caption_actions
    assert plan.caption_relations == parsed.caption_relations
    assert plan.caption_unique_clues == parsed.caption_unique_clues
    assert plan.ocr_queries == parsed.ocr_queries
    assert plan.object_queries == parsed.object_queries


def test_understood_query_plan_does_not_restore_removed_qwen_or_caption_fields(
    monkeypatch,
):
    monkeypatch.setattr(settings, "QUERY_UNDERSTANDING_ENABLED", True)
    plan = build_search_input(
        _parsed(qwen_embedding_query="", caption_caption_queries=[])
    )

    assert plan.query_mode == "understood"
    assert plan.semantic_queries == []
    assert plan.caption_caption_queries == []


def test_query_plan_switches_to_raw_after_qu_mock_fallback(monkeypatch):
    monkeypatch.setattr(settings, "QUERY_UNDERSTANDING_ENABLED", True)
    plan = build_search_input(_parsed(understanding_source="mock"))

    assert plan.query_mode == "raw"
    assert plan.query_understanding_fallback is True
    assert plan.caption_actions == [plan.retrieval_query]
