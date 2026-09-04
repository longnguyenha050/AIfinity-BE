from app.core.config import settings
from app.domain.enums import TaskType
from app.domain.query import EventQuery, ParsedQuery, SearchStrategy
from app.retrieval.plan_descriptor import build_retrieval_plan_descriptor


def test_descriptor_contains_only_actual_fields_and_backend_engine_metadata(monkeypatch):
    monkeypatch.setattr(settings, "QDRANT_URL", "https://qdrant.example")
    monkeypatch.setattr(settings, "EMBED_BASE_URL", "http://embed.example")
    monkeypatch.setattr(settings, "ELASTICSEARCH_URL", "https://es.example")
    monkeypatch.setattr(settings, "ES_RETRIEVAL_ENABLED", True)
    parsed = ParsedQuery(
        raw_query="nguoi dap xe",
        task_type=TaskType.KIS,
        retrieval_query="nguoi dap xe",
        siglip_embedding_query="person riding bicycle",
        qwen_embedding_query="nguoi dang dap xe",
        caption_caption_queries=["nguoi dang dap xe"],
        caption_actions=[],
        search_strategy=SearchStrategy(
            visual=True, caption=True, ocr=False, asr=False, object=False
        ),
    )

    descriptor = build_retrieval_plan_descriptor(parsed)

    assert [engine.id for engine in descriptor.engines] == [
        "visual",
        "caption",
        "ocr",
        "asr",
        "object",
    ]
    assert {field.key for field in descriptor.fields} == {
        "siglip_embedding_query",
        "qwen_embedding_query",
        "caption_caption_queries",
    }
    assert "retrieval_query" not in {field.key for field in descriptor.fields}
    assert "caption_actions" in {
        field.key for field in descriptor.available_fields
    }


def test_descriptor_retains_requested_unavailable_asr(monkeypatch):
    monkeypatch.setattr(settings, "ENGINE_FALLBACK_TO_MOCK", False)
    # Keep this test independent from live retrieval credentials in a local
    # .env. Only the explicitly requested, unavailable ASR engine is relevant.
    monkeypatch.setattr(settings, "QDRANT_URL", None)
    monkeypatch.setattr(settings, "EMBED_BASE_URL", None)
    monkeypatch.setattr(settings, "SIGLIP_FAKE_ENABLED", False)
    monkeypatch.setattr(settings, "CAPTION_VECTOR_RETRIEVAL_ENABLED", False)
    monkeypatch.setattr(settings, "CAPTION_FAKE_ENABLED", False)
    monkeypatch.setattr(settings, "ES_RETRIEVAL_ENABLED", False)
    parsed = ParsedQuery(
        raw_query="nguoi dang noi",
        task_type=TaskType.KIS,
        retrieval_query="nguoi dang noi",
        caption_caption_queries=[],
        search_strategy=SearchStrategy(
            visual=False, caption=False, ocr=False, asr=True, object=False
        ),
    )

    descriptor = build_retrieval_plan_descriptor(parsed)

    assert len(descriptor.engines) == 1
    assert descriptor.engines[0].id == "asr"
    assert descriptor.engines[0].enabled is True
    assert descriptor.engines[0].available is False


def test_descriptor_channels_include_sparse_event_fields(monkeypatch):
    monkeypatch.setattr(settings, "QDRANT_URL", "https://qdrant.example")
    monkeypatch.setattr(settings, "EMBED_BASE_URL", "http://embed.example")
    monkeypatch.setattr(settings, "ELASTICSEARCH_URL", "https://es.example")
    monkeypatch.setattr(settings, "ES_RETRIEVAL_ENABLED", True)
    parsed = ParsedQuery(
        raw_query="a person opens a window",
        language="en",
        task_type=TaskType.KIS,
        retrieval_query="a person opens a window",
        siglip_embedding_query="person opening a window",
        qwen_embedding_query="a person opens a window",
        event_queries=[
            EventQuery(
                event_id="event_1",
                order=0,
                raw_event="a person opens a window",
                siglip_query="person opening a window",
                qwen_query="a person opens a window",
                caption_actions=["opens a window"],
                caption_unique_clues=["open window beside person"],
                is_anchor=True,
            )
        ],
        search_strategy=SearchStrategy(caption=True),
    )

    descriptor = build_retrieval_plan_descriptor(parsed)
    caption = next(engine for engine in descriptor.engines if engine.id == "caption")

    assert "caption_actions" in caption.channels
    assert "caption_unique_clues" in caption.channels
