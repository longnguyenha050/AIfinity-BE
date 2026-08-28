from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.domain.enums import TaskType
from app.domain.query import ParsedQuery, QueryRequest
from app.query_understanding.service import QueryUnderstandingService
from app.workflow.router import WorkflowRouter


def test_english_dataset_defaults_use_deployed_hyphenated_names():
    assert Settings.model_fields["ELASTICSEARCH_INDEX_EN"].default == "extracts-en"
    assert Settings.model_fields["QDRANT_COLLECTION_EN"].default == "embeddings-en"


class FakeParseClient:
    def __init__(self, parsed: ParsedQuery):
        self.parsed = parsed
        self.calls: list[dict] = []
        self.beta = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(parse=self.parse))
        )

    async def parse(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=self.parsed))]
        )


class FakeDatasetRegistry:
    def __init__(self):
        self.es = {"vi": object(), "en": object()}
        self.qdrant = {"vi": object(), "en": object()}

    def get_es(self, language):
        return self.es[language]

    def get_qdrant(self, language):
        return self.qdrant[language]


def test_language_contract_defaults_to_vi_and_rejects_unknown_values():
    assert QueryRequest(query="test", task_type=TaskType.KIS).language == "vi"
    with pytest.raises(ValidationError):
        QueryRequest(query="test", language="fr", task_type=TaskType.KIS)


def test_dataset_setting_profiles_keep_legacy_vi_aliases():
    config = Settings(
        _env_file=None,
        ELASTICSEARCH_INDEX="legacy_extracts",
        ELASTICSEARCH_INDEX_VI=None,
        ELASTICSEARCH_INDEX_EN="extracts-en",
        QDRANT_COLLECTION="legacy_embeddings",
        QDRANT_COLLECTION_VI=None,
        QDRANT_COLLECTION_EN="embeddings-en",
    )
    assert config.es_index_for("vi") == "legacy_extracts"
    assert config.es_index_for("en") == "extracts-en"
    assert config.qdrant_collection_for("vi") == "legacy_embeddings"
    assert config.qdrant_collection_for("en") == "embeddings-en"


@pytest.mark.asyncio
async def test_english_query_understanding_uses_english_prompt(monkeypatch):
    parsed = ParsedQuery(
        raw_query="ignored",
        task_type=TaskType.KIS,
        retrieval_query="man riding a bicycle",
        qwen_embedding_query="a man riding a bicycle beside a bus",
    )
    client = FakeParseClient(parsed)
    service = QueryUnderstandingService(client=client)

    result = await service.parse_query("A man riding a bicycle", language="en")

    assert result.language == "en"
    assert result.raw_query == "A man riding a bicycle"
    system_prompt = client.calls[0]["messages"][0]["content"]
    assert "English Elasticsearch schema" in system_prompt
    assert "natural English visual description" in system_prompt


def test_workflow_router_wires_each_language_to_its_dataset():
    registry = FakeDatasetRegistry()
    router = WorkflowRouter(dataset_registry=registry)

    assert router._kis_workflows["vi"].runner._es_index is registry.es["vi"]
    assert router._kis_workflows["en"].runner._es_index is registry.es["en"]
    assert router._kis_workflows["vi"].runner._qdrant_index is registry.qdrant["vi"]
    assert router._kis_workflows["en"].runner._qdrant_index is registry.qdrant["en"]
