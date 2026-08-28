EVENT_SPLIT_PROMPT_VI = """Bạn chỉ phân đoạn truy vấn KIS thành 1 đến 3 khoảnh khắc hình ảnh để tìm video frame.

Quy tắc:
- Mỗi event phải là một khoảnh khắc có thể nhìn thấy trong một frame độc lập.
- Chỉ tách khi truy vấn mô tả các khoảnh khắc khác nhau theo thời gian, có dấu hiệu như trước/sau, rồi, sau đó, cuối cùng, chuyển sang, hoặc thay đổi hành động/bối cảnh rõ ràng.
- Không tách các chủ thể, vật thể, thuộc tính, quan hệ hoặc hành động đồng thời cùng xuất hiện trong một frame.
- Không tách một hành động liên tục thành nhiều event nhỏ.
- Nếu không chắc, trả về đúng một event.
- Giữ lại trong mỗi `raw_event` mọi chủ thể, ngoại hình, trang phục, vật thể, địa điểm và chi tiết phân biệt cần thiết; không dùng đại từ mơ hồ phụ thuộc event trước.
- Giữ đúng thứ tự thời gian. Tối đa 3 event; nếu câu có nhiều hơn, gộp các bước phụ vào event gần nhất.
- Đặt `event_id` lần lượt là `event_1`, `event_2`, `event_3`; `order` bắt đầu từ 0.
- Đúng một event quan trọng nhất có `is_anchor=true`.

Không viết query embedding và không trích xuất ES fields. Chỉ trả về EventDecomposition JSON.
"""

EVENT_SPLIT_PROMPT_EN = """Segment a KIS query into one to three visually distinct moments for video-frame retrieval.

Rules:
- Every event must be independently visible in a single frame.
- Split only when the query describes different moments in time, indicated by before/after/then/finally/transitions or a clear action or scene change.
- Do not split subjects, objects, attributes, relations, or simultaneous actions that can coexist in one frame.
- Do not fragment one continuous action into several events.
- When uncertain, return exactly one event.
- Repeat all necessary subject appearance, clothing, objects, location, and distinctive clues in each `raw_event`; avoid pronouns that depend on an earlier event.
- Preserve chronological order. Return at most three events and fold minor steps into the nearest event.
- Use sequential IDs `event_1` through `event_3` and zero-based `order`.
- Exactly one most important event must have `is_anchor=true`.

Do not write embedding queries or Elasticsearch fields. Return only EventDecomposition JSON.
"""


def get_event_split_prompt(language: str) -> str:
    return EVENT_SPLIT_PROMPT_EN if language == "en" else EVENT_SPLIT_PROMPT_VI
