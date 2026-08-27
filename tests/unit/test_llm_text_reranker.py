from app.domain.candidate import create_candidate
from app.domain.enums import SearchEngineType, TaskType
from app.domain.query import ParsedQuery
from app.fusion.rrf import FusedCandidate
from app.reranking.llm_text import LLMTextReranker


def _fused(metadata: dict) -> FusedCandidate:
    return FusedCandidate(
        candidate=create_candidate(
            video_id="L01_V001",
            frame_id=1,
            source=SearchEngineType.CAPTION,
            score=0.9,
            rank=1,
            metadata=metadata,
        ),
        fused_score=0.1,
    )


def test_payload_preserves_all_relevant_extract_fields():
    payload = LLMTextReranker._payload(
        [
            _fused(
                {
                    "caption": {
                        "caption": "nguoi dap xe",
                        "scene": ["cong vien"],
                        "actions": ["dap xe"],
                        "relations": ["gan xe buyt"],
                        "unique_clues": ["ao do"],
                    },
                    "ocr": {
                        "ocr_concat": "BIEN SO 12345",
                        "ocr": [{"text": "ignored geometry"}],
                    },
                    "object": {
                        "objects_list": [
                            "person",
                            "bicycle",
                            "bus",
                            "red shirt",
                            "helmet",
                        ]
                    },
                }
            )
        ]
    )

    candidate = payload[0]
    assert candidate["c"]["unique_clues"] == ["ao do"]
    assert candidate["o"]["ocr_concat"] == "BIEN SO 12345"
    assert candidate["b"]["objects_list"][-1] == "helmet"


def test_requirements_pass_query_decomposition_to_reranker():
    parsed = ParsedQuery(
        raw_query="Nguoi ao do dap xe gan xe buyt co chu 12345",
        task_type=TaskType.KIS,
        retrieval_query="nguoi ao do dap xe",
        caption_actions=["nguoi dap xe"],
        caption_relations=["nguoi gan xe buyt"],
        ocr_queries=["12345"],
        object_queries=["bicycle", "bus"],
    )

    assert LLMTextReranker._requirements(parsed) == {
        "a": ["nguoi dap xe", "nguoi gan xe buyt"],
        "o": ["12345"],
        "b": ["bicycle", "bus"],
    }
