from app.domain.enums import TaskType
from app.domain.query import ParsedQuery, SearchStrategy

# Predefined fixtures for 20+ benchmark queries
BENCHMARK_FIXTURES: dict[str, ParsedQuery] = {
    "simple_kis_1": ParsedQuery(
        raw_query="Người đàn ông mặc áo đỏ đang đạp xe.",
        task_type=TaskType.KIS,
        retrieval_query="man in red shirt riding bicycle",
        caption_caption_queries=["người đàn ông áo đỏ đang đạp xe"],
        caption_actions=["người đàn ông đang đạp xe"],
        object_queries=["person", "bicycle"],
        search_strategy=SearchStrategy(
            visual=True, caption=True, ocr=False, asr=False, object=True
        ),
        need_external_image=False,
        confidence=0.95,
    ),
    "spatial_1": ParsedQuery(
        raw_query="Người phụ nữ đứng phía sau xe bus.",
        task_type=TaskType.KIS,
        retrieval_query="woman standing behind bus",
        caption_caption_queries=["người phụ nữ đứng phía sau xe buýt"],
        caption_actions=["người phụ nữ đang đứng"],
        caption_relations=["người phụ nữ đứng phía sau xe buýt"],
        object_queries=["woman", "bus"],
        search_strategy=SearchStrategy(
            visual=True, caption=True, ocr=False, asr=False, object=True
        ),
        need_external_image=False,
        confidence=0.92,
    ),
    "ocr_1": ParsedQuery(
        raw_query="Tìm cảnh có biển ghi chữ Vinamilk.",
        task_type=TaskType.KIS,
        retrieval_query="signboard with text Vinamilk",
        caption_caption_queries=["biển có chữ Vinamilk"],
        ocr_queries=["Vinamilk"],
        object_queries=["sign"],
        search_strategy=SearchStrategy(
            visual=True, caption=True, ocr=True, asr=False, object=False
        ),
        need_external_image=True,
        confidence=0.98,
    ),
    "asr_1": ParsedQuery(
        raw_query="Cảnh người nói về biến đổi khí hậu trong bản tin.",
        task_type=TaskType.KIS,
        retrieval_query="person talking about climate change in news",
        caption_caption_queries=["người nói về biến đổi khí hậu trong bản tin"],
        caption_actions=["người đang nói"],
        search_strategy=SearchStrategy(
            visual=True, caption=True, ocr=False, asr=True, object=False
        ),
        need_external_image=False,
        confidence=0.90,
    ),
    "qa_1": ParsedQuery(
        raw_query="Trong cảnh người phụ nữ cầm ô đỏ, cô ấy đang đứng cạnh phương tiện gì?",
        task_type=TaskType.QA,
        retrieval_query="woman holding red umbrella standing next to vehicle",
        question="Cô ấy đang đứng cạnh phương tiện gì?",
        caption_caption_queries=["người phụ nữ cầm ô đỏ đứng cạnh phương tiện"],
        caption_actions=["người phụ nữ cầm ô đỏ", "người phụ nữ đang đứng"],
        caption_relations=["người phụ nữ đứng cạnh phương tiện"],
        object_queries=["woman", "umbrella", "vehicle"],
        search_strategy=SearchStrategy(
            visual=True, caption=True, ocr=False, asr=False, object=True
        ),
        need_external_image=False,
        confidence=0.94,
    ),
    "trake_1": ParsedQuery(
        raw_query="Vận động viên chạy đà, giậm nhảy, bay qua xà rồi tiếp đất.",
        task_type=TaskType.TRAKE,
        retrieval_query="athlete running start jump over bar landing",
        events=["chạy đà", "giậm nhảy", "bay qua xà", "tiếp đất"],
        caption_actions=[
            "vận động viên chạy đà",
            "vận động viên giậm nhảy",
            "vận động viên tiếp đất",
        ],
        caption_relations=["vận động viên bay qua xà rồi tiếp đất"],
        object_queries=["athlete", "bar"],
        search_strategy=SearchStrategy(
            visual=True, caption=True, ocr=False, asr=False, object=False
        ),
        need_external_image=False,
        confidence=0.91,
    ),
}


class MockQueryUnderstandingService:
    """Mock query parser service using rules & regex for reliable offline testing."""

    async def parse_query(
        self, query_str: str, task_type_override: TaskType | None = None
    ) -> ParsedQuery:
        query_clean = query_str.strip().lower()

        # Check exact fixture match
        for fixture in BENCHMARK_FIXTURES.values():
            if fixture.raw_query.lower() == query_clean:
                if task_type_override is not None:
                    return fixture.model_copy(update={"task_type": task_type_override})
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
            task_type_override
            if task_type_override is not None
            else (
                TaskType.QA
                if is_qa
                else (TaskType.TRAKE if has_trake else TaskType.KIS)
            )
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
            caption_caption_queries=[query_str],
            caption_relations=[query_str] if has_spatial else [],
            search_strategy=strategy,
            need_external_image=has_ocr,
            confidence=0.85,
        )
