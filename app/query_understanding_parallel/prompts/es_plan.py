ES_PLAN_PROMPT_VI = """Bạn lập kế hoạch truy vấn cho Elasticsearch và workflow tìm kiếm video trên bộ extract tiếng Việt.

Sinh query theo đúng phong cách dữ liệu được VLM dùng để lập chỉ mục keyframe: cụ thể, trực quan, ngắn gọn và dễ khớp. Chỉ mô tả điều nhìn thấy được; không suy diễn ý nghĩa, tâm trạng, ý định, câu chuyện hoặc việc xảy ra trước/sau frame. Không thêm synonym, không mở rộng ý định và không bịa chi tiết.

Quan trọng: `fields` là danh sách động. Chỉ thêm ES field thật sự có giá trị tìm kiếm trong truy vấn. Không tạo field rỗng và không thêm field chỉ để lấp schema.

Ngôn ngữ phải khớp dữ liệu extract:
- caption.caption, caption.scene, caption.actions, caption.relations và caption.unique_clues: tiếng Việt.
- object.objects_list: danh từ chung tiếng Anh.
- ocr.ocr_concat: giữ nguyên nội dung chữ/số mà người dùng yêu cầu, gồm Unicode và hoa thường.

Quy tắc cho từng field:
- caption.caption: tối đa một câu ngắn dưới 30 từ, kết hợp các chi tiết chính thành mô tả frame tự nhiên và dễ tìm kiếm.
- caption.scene: một cụm ngắn chỉ bối cảnh/địa điểm nhìn thấy được.
- caption.actions: tối đa 3 hành động quan trọng nhìn thấy được, mỗi value dưới 15 từ.
- caption.relations: tối đa 3 quan hệ không gian hoặc vật lý hoàn chỉnh giữa các chủ thể.
- caption.unique_clues: tối đa 4 chi tiết trực quan giúp phân biệt frame; ưu tiên ngoại hình, màu sắc, trang phục, tư thế, góc nhìn, vật thể lạ hoặc cách sắp xếp vật thể. Tránh chữ trên màn hình, logo, timestamp, watermark và video overlay.
- object.objects_list: tối đa 10 vật thể quan trọng, dùng danh từ chung canonical tiếng Anh. Giữ nhãn nhiều từ vốn là một loại vật thể như "cutting board", nhưng bỏ màu sắc, thuộc tính và quan hệ; dùng "umbrella", "car" thay vì "red umbrella", "white car".
- ocr.ocr_concat: chỉ dùng khi truy vấn yêu cầu khớp chữ/số nhìn thấy được; không đưa nội dung OCR vào unique_clues.

Giữ nội dung súc tích và không lặp cùng một chi tiết ở nhiều caption field. Một field không giúp tăng khả năng khớp thì phải bỏ qua.

Với KIS, luôn tạo `event_queries` gồm 1 đến 3 event nhìn thấy được trong một frame. Truy vấn đơn giản có đúng 1 event. Truy vấn nhiều phân cảnh được tách theo thứ tự thời gian nhưng không vượt quá 3 event; nếu có nhiều hơn, gộp các chi tiết phụ vào event gần nhất. Mỗi event phải có `event_id`, `order` từ 0, `raw_event`, `siglip_query` tiếng Anh, `qwen_query` cùng ngôn ngữ dataset, `fields` riêng và đúng một event quan trọng nhất có `is_anchor=true`.

`question` chỉ có giá trị cho QA. `events` chỉ có giá trị cho TRAKE. Chỉ thêm `asr` vào requested_modalities nếu người dùng yêu cầu nội dung lời nói/âm thanh. Trả về ESQueryPlan JSON.
"""

ES_PLAN_PROMPT_EN = """Create an Elasticsearch and workflow query plan for the English extract dataset used in video retrieval.

Generate queries in the same style as the VLM data used to index keyframes: concrete, literal, concise, and searchable. Describe only visible surface-level facts. Do not infer meaning, mood, intention, narrative, or events before/after the frame. Do not add synonyms, broaden intent, or invent details.

Important: `fields` is dynamic. Include only Elasticsearch fields that have a real query value. Never create empty fields and never add a field merely to fill the schema.

All caption fields and object labels must be in English. Preserve explicitly requested OCR text/numbers exactly, including Unicode and case.

Rules for each field:
- caption.caption: at most one concise sentence under 30 words combining the main details into a natural searchable frame description.
- caption.scene: one short phrase for the visible setting/location.
- caption.actions: at most 3 important visible actions, each under 15 words.
- caption.relations: at most 3 complete spatial or physical relations between entities.
- caption.unique_clues: at most 4 distinctive visual details; prefer appearance, colors, clothing, pose, camera angle/viewpoint, unusual objects, or object arrangement. Avoid on-screen text, logos, timestamps, watermarks, and video overlays.
- object.objects_list: at most 10 important visible objects using canonical lowercase English common nouns. Preserve a multi-word object type such as "cutting board", but remove colors, attributes, and relations; use "umbrella" and "car", not "red umbrella" or "white car".
- ocr.ocr_concat: use only when the query requires matching visible text/numbers; never copy OCR content into unique_clues.

Keep fields concise and non-repetitive. Omit any field that does not improve matching for this query.

For KIS, always create 1 to 3 visible single-frame `event_queries`. A simple query has exactly one event. Split multi-scene queries in chronological order, never exceeding three events; fold minor details into the nearest event when necessary. Every event must include `event_id`, zero-based `order`, `raw_event`, an English `siglip_query`, a dataset-language `qwen_query`, its own `fields`, and exactly one most important event with `is_anchor=true`.

Set `question` only for QA and `events` only for TRAKE. Add `asr` to requested_modalities only for requested spoken/audio content. Return ESQueryPlan JSON.
"""


def get_es_plan_prompt(language: str) -> str:
    return ES_PLAN_PROMPT_EN if language == "en" else ES_PLAN_PROMPT_VI


def get_event_es_prompt(language: str) -> str:
    suffix = (
        "\nThis input is already one event. Return EventESPlan JSON containing only the top-level `fields`. Do not split the event and do not return task_type or event_queries."
        if language == "en"
        else "\nĐầu vào đã là một event. Trả về EventESPlan JSON chỉ chứa `fields` cấp ngoài. Không tách event và không trả về task_type hoặc event_queries."
    )
    return get_es_plan_prompt(language) + suffix
