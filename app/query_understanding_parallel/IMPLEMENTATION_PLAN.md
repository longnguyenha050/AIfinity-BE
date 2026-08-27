# Query Understanding Parallel — Implementation Plan

## 1. Mục tiêu

Tách Query Understanding hiện tại thành các nhánh chuyên biệt để giảm độ phức tạp của từng prompt, cải thiện chất lượng rewrite và cho phép chạy song song:

1. SigLIP rewrite.
2. Qwen rewrite.
3. Elasticsearch query planning.

API bên ngoài và `ParsedQuery` hiện tại vẫn được giữ nguyên. Kết quả của ba nhánh được merge về `ParsedQuery` trước khi đi vào retrieval.

Yêu cầu quan trọng của nhánh Elasticsearch: model chỉ được trả về những ES field thực sự cần truy vấn. Không tạo thuộc tính rỗng cho mọi field và không tự bật engine chỉ để lấp schema.

## 2. Kiến trúc mục tiêu

### KIS và QA

```text
                         ┌─ SigLIP rewriter ───────────┐
raw query + language ────┼─ Qwen rewriter ─────────────┼─ merger ─→ ParsedQuery
                         └─ ES/control planner ─────────┘
```

Ba request khởi chạy cùng lúc bằng `asyncio.gather(..., return_exceptions=True)`. Mỗi nhánh có timeout, retry, schema và fallback độc lập.

### TRAKE

TRAKE cần biết danh sách event trước khi rewrite từng event, do đó sử dụng fan-out hai giai đoạn:

```text
raw query ─→ ES/control planner ─→ events[]
                                  ├─ event 1: SigLIP + Qwen
                                  ├─ event 2: SigLIP + Qwen
                                  └─ event N: SigLIP + Qwen
```

Có thể chạy SigLIP/Qwen cho toàn bộ raw query song song với ES planner để có fallback, nhưng kết quả retrieval chính của TRAKE phải dùng rewrite theo từng event.

## 3. Schema đầu ra

### 3.1 Embedding rewrite

Cả SigLIP và Qwen dùng schema nhỏ thay vì plain text để validation ổn định:

```python
class EmbeddingRewrite(BaseModel):
    query: str = Field(min_length=1)
```

Quy tắc ngôn ngữ:

- SigLIP luôn trả tiếng Anh.
- Qwen trả tiếng Việt cho dataset `vi` và tiếng Anh cho dataset `en`.

### 3.2 Elasticsearch plan động

Không dùng một model có `caption_scene_queries=[]`, `ocr_queries=[]`, v.v. Thay bằng danh sách clause chỉ chứa field hiện diện:

```python
ESFieldName = Literal[
    "caption.caption",
    "caption.scene",
    "caption.actions",
    "caption.relations",
    "caption.unique_clues",
    "ocr.ocr_concat",
    "object.objects_list",
]


class ESFieldQuery(BaseModel):
    field: ESFieldName
    values: list[str] = Field(min_length=1)


class ESQueryPlan(BaseModel):
    task_type: TaskType
    fields: list[ESFieldQuery] = Field(default_factory=list)
    question: str | None = None
    events: list[str] = Field(default_factory=list)
    requested_modalities: list[Literal["asr"]] = Field(default_factory=list)
    need_external_image: bool = False
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
```

Ví dụ truy vấn chỉ yêu cầu OCR:

```json
{
  "task_type": "KIS",
  "fields": [
    {"field": "ocr.ocr_concat", "values": ["Vinamilk"]},
    {"field": "object.objects_list", "values": ["sign"]}
  ],
  "question": null,
  "events": [],
  "requested_modalities": [],
  "need_external_image": false,
  "confidence": 0.98
}
```

Các ES field không liên quan hoàn toàn không xuất hiện trong `fields`.

## 4. Quy tắc ES planner

- Chỉ emit field nếu truy vấn có yêu cầu cụ thể phù hợp với field đó.
- Không emit clause có `values=[]`, chuỗi rỗng hoặc chỉ chứa từ điều khiển như “tìm”, “find”, “có”.
- `caption.caption` có tối đa một mô tả hoàn chỉnh.
- `caption.scene` chỉ chứa bối cảnh hoặc địa điểm nhìn thấy được.
- `caption.actions` chỉ chứa hành động quan sát được.
- `caption.relations` phải là cụm chủ thể + quan hệ hoàn chỉnh.
- `caption.unique_clues` chỉ dùng cho chi tiết thật sự phân biệt, không chứa vật thể thông thường.
- `ocr.ocr_concat` giữ nguyên Unicode, hoa/thường và chữ số được yêu cầu.
- `object.objects_list` dùng nhãn canonical tiếng Anh và mỗi value là một object phrase hoàn chỉnh.
- Không tạo synonym, không mở rộng ý định và không lặp cùng một yêu cầu qua nhiều field nếu field khác không bổ sung giá trị retrieval.
- `task_type_override` từ API luôn thắng task type do model dự đoán.

## 5. Derive SearchStrategy trong code

Không yêu cầu model tự điền toàn bộ `SearchStrategy`. Strategy được derive quyết định bằng code:

```python
caption_fields = {
    "caption.caption",
    "caption.scene",
    "caption.actions",
    "caption.relations",
    "caption.unique_clues",
}

strategy = SearchStrategy(
    visual=bool(siglip_query),
    caption=bool(qwen_query) or any(f.field in caption_fields for f in es.fields),
    ocr=any(f.field == "ocr.ocr_concat" for f in es.fields),
    object=any(f.field == "object.objects_list" for f in es.fields),
    asr="asr" in es.requested_modalities,
)
```

Cách này loại bỏ tình trạng model bật engine nhưng không cung cấp query tương ứng.

## 6. Merge về ParsedQuery

Tạo `ParallelQueryMerger` làm boundary duy nhất chuyển ba output sang contract cũ:

```text
EmbeddingRewrite(SigLIP) ─┐
EmbeddingRewrite(Qwen) ────┼─→ ParallelQueryMerger → ParsedQuery
ESQueryPlan ────────────────┘
```

Mapping ES clause:

| `ESFieldQuery.field` | `ParsedQuery` |
|---|---|
| `caption.caption` | `caption_caption_queries` |
| `caption.scene` | `caption_scene_queries` |
| `caption.actions` | `caption_actions` |
| `caption.relations` | `caption_relations` |
| `caption.unique_clues` | `caption_unique_clues` |
| `ocr.ocr_concat` | `ocr_queries` |
| `object.objects_list` | `object_queries` |

Quy tắc merge:

- Trim, loại chuỗi rỗng và deduplicate nhưng giữ thứ tự.
- Gộp duplicate clause cùng field.
- `retrieval_query = qwen.query`, sau đó fallback sang SigLIP query, rồi raw query.
- `question` chỉ giữ cho QA.
- `events` chỉ giữ cho TRAKE.
- `language` và `raw_query` luôn lấy từ request, không tin output model.
- `understanding_source="llm"` nếu ES planner hoặc ít nhất một embedding branch thành công.
- Ghi rõ branch lỗi trong telemetry thay vì làm mất các branch thành công.

## 7. Fallback từng nhánh

| Lỗi | Hành vi |
|---|---|
| SigLIP lỗi | Dùng Qwen query nếu phù hợp, nếu không dùng raw query cho visual |
| Qwen lỗi | Dùng `retrieval_query` từ ES plan hoặc raw query |
| ES planner lỗi | Vẫn chạy visual/caption vector; không chạy sparse ES field search chưa được trích xuất |
| SigLIP + Qwen lỗi | ES sparse retrieval vẫn chạy nếu có clauses |
| Cả ba lỗi | Dùng `_raw_fallback` hiện tại |

Không dùng mock decomposition để thay thế một branch live bị lỗi trong production.

## 8. Cấu trúc module

```text
backend/app/query_understanding_parallel/
  __init__.py
  service.py
  schemas.py
  merger.py
  prompts/
    __init__.py
    siglip.py
    qwen.py
    es_plan.py
  IMPLEMENTATION_PLAN.md
```

Prompt tạo caption cho indexing hiện nằm lẫn trong `prompt_embedding.txt` phải chuyển sang namespace indexing riêng; không import chúng vào Query Understanding runtime:

```text
backend/app/indexing/prompts/
  caption_vi.py
  caption_en.py
```

Sau khi migration hoàn tất, `prompt_embedding.txt` chỉ còn vai trò tài liệu tạm và được loại bỏ khi không còn consumer.

## 9. Service orchestration

Tạo `ParallelQueryUnderstandingService` với cùng public method như service hiện tại:

```python
async def parse_query(
    query_str: str,
    task_type_override: TaskType | None = None,
    language: Language = "vi",
) -> ParsedQuery:
    ...
```

Yêu cầu runtime:

- Ba task bắt đầu trong cùng event-loop tick.
- `return_exceptions=True` để hỗ trợ partial result.
- Timeout riêng: SigLIP 5 giây, Qwen 5 giây, ES planner 8 giây.
- Retry tối đa một lần cho timeout/429/5xx; không retry lỗi schema cố định.
- Giới hạn output: SigLIP 64 tokens, Qwen 96 tokens, ES planner 384 tokens.
- Dùng cùng Azure client nhưng không dùng mutable response state dùng chung giữa các request.
- Tổng thời gian được giới hạn bằng deadline Query Understanding hiện tại.

## 10. Cấu hình rollout

Thêm cấu hình:

```env
QUERY_UNDERSTANDING_MODE=single
QUERY_UNDERSTANDING_PARALLEL_SHADOW=false
QUERY_UNDERSTANDING_SIGLIP_TIMEOUT_SECONDS=5
QUERY_UNDERSTANDING_QWEN_TIMEOUT_SECONDS=5
QUERY_UNDERSTANDING_ES_TIMEOUT_SECONDS=8
QUERY_UNDERSTANDING_SIGLIP_MAX_TOKENS=64
QUERY_UNDERSTANDING_QWEN_MAX_TOKENS=96
QUERY_UNDERSTANDING_ES_MAX_TOKENS=384
```

Giá trị mode:

- `single`: service hiện tại.
- `parallel`: service mới.

Shadow mode chạy parallel service để đo nhưng vẫn dùng kết quả single service. Không ghi đè query state bằng shadow result.

## 11. Telemetry

Mỗi query ghi:

- `query_understanding_siglip_latency_ms`
- `query_understanding_qwen_latency_ms`
- `query_understanding_es_latency_ms`
- `query_understanding_total_latency_ms`
- success/fallback/error cho từng branch
- model/deployment của từng branch
- input, output và reasoning token usage theo branch
- số ES clauses được emit
- danh sách engine được derive

Không ghi API key hoặc credential vào trace.

## 12. Kiểm thử

### Unit

- ES planner chỉ emit field liên quan.
- Không chấp nhận field ngoài allowlist.
- Không chấp nhận clause có `values=[]`.
- Duplicate clause được merge đúng.
- `caption.caption` được chuẩn hóa thành một query hoàn chỉnh.
- Strategy được derive từ output thực tế, không từ phỏng đoán model.
- Mỗi branch fallback độc lập.
- Language VI/EN được áp dụng đúng cho Qwen và ES; SigLIP luôn là tiếng Anh.
- Task override thắng model output.

### Concurrency

- Chứng minh ba call đã overlap bằng barrier/fake async client.
- Tổng latency gần branch chậm nhất, không phải tổng ba branch.
- Một branch timeout không cancel hai branch còn lại.
- Retry một branch không gọi lại các branch đã thành công.

### Contract

- Output cuối vẫn validate bằng `ParsedQuery` hiện tại.
- `build_search_input()` không cần biết service single hay parallel.
- Review UI vẫn sửa và approve plan như trước.
- Trace/history/rerun giữ nguyên contract.

### Integration

- KIS VI và EN.
- QA có OCR và QA không có OCR.
- TRAKE với 2–4 events.
- Query chỉ visual, chỉ object, chỉ OCR và query kết hợp.
- Public ES/Qdrant unavailable từng phần vẫn trả partial retrieval plan hợp lệ.

## 13. Benchmark và tiêu chí nghiệm thu

So sánh single và parallel trên cùng tập query:

- P50/P95 Query Understanding latency.
- Tỷ lệ parse/schema error.
- Tỷ lệ branch timeout.
- Token và chi phí trung bình mỗi query.
- Recall@K/MRR theo từng retrieval channel và sau fusion.
- Tỷ lệ field thừa hoặc field bị bỏ sót trong ES plan.

Điều kiện bật mặc định `parallel`:

- Không có regression contract hoặc state lifecycle.
- P95 không tệ hơn single mode quá 10% và P50 được cải thiện, hoặc retrieval quality tăng đủ để chấp nhận latency.
- Không có ES clause rỗng.
- Tỷ lệ query phải raw-fallback toàn bộ không cao hơn single mode.
- Chi phí/request và rate-limit nằm trong ngân sách vận hành.

## 14. Thứ tự triển khai

1. Tạo schema động `ESQueryPlan` và validator.
2. Tách ba prompt runtime khỏi `prompt_embedding.txt`.
3. Viết ba branch client với response schema nhỏ.
4. Viết `ParallelQueryMerger` và partial fallback.
5. Viết orchestration KIS/QA bằng `asyncio.gather`.
6. Viết fan-out theo event cho TRAKE.
7. Thêm config mode và dependency injection.
8. Thêm telemetry/token usage từng branch.
9. Hoàn thiện unit, concurrency và contract tests.
10. Chạy shadow benchmark, so sánh quality/latency/cost.
11. Canary `parallel`, sau đó mới đổi default và loại bỏ prompt/service cũ.
