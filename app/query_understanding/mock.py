from app.domain.enums import TaskType
from app.domain.query import ParsedQuery, SearchStrategy

# Predefined fixtures for 20+ benchmark queries
BENCHMARK_FIXTURES: dict[str, ParsedQuery] = {
    "simple_kis_1": ParsedQuery(
        raw_query="Người đàn ông mặc áo đỏ đang đạp xe.",
        task_type=TaskType.KIS,
        retrieval_query="man in red shirt riding bicycle",
        sub_queries=["man in red shirt", "riding bicycle"],
        entities=["man", "bicycle"],
        attributes=["red shirt"],
        actions=["riding"],
        search_strategy=SearchStrategy(
            visual=True, caption=True, ocr=False, asr=False, object=True
        ),
        need_vlm_rerank=False,
        need_external_image=False,
        confidence=0.95,
    ),
    "spatial_1": ParsedQuery(
        raw_query="Người phụ nữ đứng phía sau xe bus.",
        task_type=TaskType.KIS,
        retrieval_query="woman standing behind bus",
        sub_queries=["woman", "standing behind bus"],
        entities=["woman", "bus"],
        spatial_relations=["behind"],
        actions=["standing"],
        search_strategy=SearchStrategy(
            visual=True, caption=True, ocr=False, asr=False, object=True
        ),
        need_vlm_rerank=True,
        need_external_image=False,
        confidence=0.92,
    ),
    "ocr_1": ParsedQuery(
        raw_query="Tìm cảnh có biển ghi chữ Vinamilk.",
        task_type=TaskType.KIS,
        retrieval_query="signboard with text Vinamilk",
        sub_queries=["signboard", "text Vinamilk"],
        entities=["signboard", "Vinamilk"],
        attributes=["text Vinamilk"],
        search_strategy=SearchStrategy(
            visual=True, caption=True, ocr=True, asr=False, object=False
        ),
        need_vlm_rerank=False,
        need_external_image=True,
        confidence=0.98,
    ),
    "asr_1": ParsedQuery(
        raw_query="Cảnh người nói về biến đổi khí hậu trong bản tin.",
        task_type=TaskType.KIS,
        retrieval_query="person talking about climate change in news",
        sub_queries=["person talking", "climate change news"],
        entities=["person", "news"],
        actions=["talking"],
        search_strategy=SearchStrategy(
            visual=True, caption=True, ocr=False, asr=True, object=False
        ),
        need_vlm_rerank=False,
        need_external_image=False,
        confidence=0.90,
    ),
    "qa_1": ParsedQuery(
        raw_query="Trong cảnh người phụ nữ cầm ô đỏ, cô ấy đang đứng cạnh phương tiện gì?",
        task_type=TaskType.QA,
        retrieval_query="woman holding red umbrella standing next to vehicle",
        question="Cô ấy đang đứng cạnh phương tiện gì?",
        sub_queries=["woman holding red umbrella", "standing next to vehicle"],
        entities=["woman", "umbrella", "vehicle"],
        attributes=["red umbrella"],
        spatial_relations=["next to"],
        actions=["holding", "standing"],
        search_strategy=SearchStrategy(
            visual=True, caption=True, ocr=False, asr=False, object=True
        ),
        need_vlm_rerank=True,
        need_external_image=False,
        confidence=0.94,
    ),
    "trake_1": ParsedQuery(
        raw_query="Vận động viên chạy đà, giậm nhảy, bay qua xà rồi tiếp đất.",
        task_type=TaskType.TRAKE,
        retrieval_query="athlete running start jump over bar landing",
        events=["chạy đà", "giậm nhảy", "bay qua xà", "tiếp đất"],
        entities=["athlete", "bar"],
        actions=["running", "jumping", "flying", "landing"],
        temporal_relations=["then", "after"],
        search_strategy=SearchStrategy(
            visual=True, caption=True, ocr=False, asr=False, object=False
        ),
        need_vlm_rerank=True,
        need_external_image=False,
        confidence=0.91,
    ),
}


class MockQueryUnderstandingService:
    """Mock query parser service using rules & regex for reliable offline testing."""

    async def parse_query(self, query_str: str) -> ParsedQuery:
        query_clean = query_str.strip().lower()

        # Check exact fixture match
        for fixture in BENCHMARK_FIXTURES.values():
            if fixture.raw_query.lower() == query_clean:
                return fixture

        # Rule-based regex parser fallback
        is_qa = any(
            w in query_clean
            for w in [
                "gì",
                "bao nhiêu",
                "ai",
                "đâu",
                "nào",
                "màu gì",
                "what",
                "how many",
                "who",
                "where",
            ]
        )
        has_trake = any(
            w in query_clean
            for w in [
                "rồi",
                "sau đó",
                "tiếp theo",
                "sau khi",
                "then",
                "after",
                "sequence",
            ]
        )
        has_ocr = any(
            w in query_clean
            for w in ["chữ", "biển", "bảng", "logo", "ghi", "text", "sign", "word"]
        )
        has_asr = any(
            w in query_clean
            for w in ["nói", "phát biểu", "lời", "giọng", "speech", "speaking", "talk"]
        )
        has_spatial = any(
            w in query_clean
            for w in [
                "bên trái",
                "bên phải",
                "phía sau",
                "phía trước",
                "cạnh",
                "dưới",
                "trên",
                "behind",
                "next to",
                "above",
                "left of",
                "right of",
            ]
        )

        task_type = (
            TaskType.QA if is_qa else (TaskType.TRAKE if has_trake else TaskType.KIS)
        )

        strategy = SearchStrategy(
            visual=True,
            caption=True,
            ocr=has_ocr,
            asr=has_asr,
            object=has_spatial or is_qa,
        )

        return ParsedQuery(
            raw_query=query_str,
            task_type=task_type,
            retrieval_query=query_str,
            question=query_str if is_qa else None,
            sub_queries=[query_str],
            entities=[],
            spatial_relations=["spatial"] if has_spatial else [],
            search_strategy=strategy,
            need_vlm_rerank=has_spatial or is_qa,
            need_external_image=has_ocr,
            confidence=0.85,
        )
