import pytest

from app.domain.enums import TaskType
from app.query_understanding.mock import (
    MockQueryUnderstandingService,
)
from app.query_understanding.service import QueryUnderstandingService


@pytest.mark.asyncio
async def test_mock_query_understanding_fixtures():
    service = MockQueryUnderstandingService()

    # Test simple KIS
    kis_res = await service.parse_query("Người đàn ông mặc áo đỏ đang đạp xe.")
    assert kis_res.task_type == TaskType.KIS
    assert kis_res.search_strategy.visual is True
    assert kis_res.search_strategy.ocr is False

    # Test spatial
    spatial_res = await service.parse_query("Người phụ nữ đứng phía sau xe bus.")
    assert spatial_res.need_vlm_rerank is True
    assert "behind" in spatial_res.spatial_relations

    # Test OCR
    ocr_res = await service.parse_query("Tìm cảnh có biển ghi chữ Vinamilk.")
    assert ocr_res.search_strategy.ocr is True
    assert ocr_res.need_external_image is True

    # Test ASR
    asr_res = await service.parse_query(
        "Cảnh người nói về biến đổi khí hậu trong bản tin."
    )
    assert asr_res.search_strategy.asr is True

    # Test QA
    qa_res = await service.parse_query(
        "Trong cảnh người phụ nữ cầm ô đỏ, cô ấy đang đứng cạnh phương tiện gì?"
    )
    assert qa_res.task_type == TaskType.QA
    assert qa_res.question is not None

    # Test TRAKE
    trake_res = await service.parse_query(
        "Vận động viên chạy đà, giậm nhảy, bay qua xà rồi tiếp đất."
    )
    assert trake_res.task_type == TaskType.TRAKE
    assert len(trake_res.events) == 4


@pytest.mark.asyncio
async def test_20_benchmark_queries():
    service = MockQueryUnderstandingService()

    queries = [
        "Người đàn ông đi bộ trong công viên",
        "Cảnh ô tô chạy trên đường cao tốc buổi đêm",
        "Em bé đang chơi đùa với con chó trên thảm cỏ",
        "Người phụ nữ mặc váy vàng đứng bên trái cái cây",
        "Mèo nằm phía trên chiếc ghế sofa màu xanh",
        "Có bao nhiêu người đang ngồi trong khán phòng?",
        "Người đàn ông đang cầm sản phẩm màu đỏ gì?",
        "Chiếc xe hơi dừng lại ở vị trí nào trong bãi xe?",
        "Tìm video có biển báo dừng lại ghi STOP",
        "Cảnh có cửa hàng ghi chữ Highlands Coffee",
        "Video hiển thị dòng chữ Chúc Mừng Năm Mới",
        "Biển quảng cáo có hình logo Samsung",
        "Đoạn hội thoại người dẫn chương trình nói về thời tiết",
        "Cảnh phát biểu của thủ tướng về giáo dục",
        "Người phỏng vấn hỏi về bí quyết thành công",
        "Ca sĩ hát bài hát tiếng Anh trên sân khấu",
        "Người đàn ông mở cửa, bước vào nhà, rồi ngồi xuống ghế",
        "Máy bay cất cánh, bay lên trời, rồi hạ cánh xuống đường duyệt",
        "Đầu bếp thái rau, cho vào chảo, đảo đều rồi múc ra đĩa",
        "Vận động viên bơi lội nhảy xuống bể, bơi 50m rồi chạm vạch đích",
    ]

    for q in queries:
        parsed = await service.parse_query(q)
        assert parsed.raw_query == q
        assert parsed.retrieval_query != ""
        assert parsed.search_strategy is not None


@pytest.mark.asyncio
async def test_service_fallback_without_api_key():
    service = QueryUnderstandingService(client=None)
    parsed = await service.parse_query("Người đàn ông đạp xe")
    assert parsed.task_type == TaskType.KIS
