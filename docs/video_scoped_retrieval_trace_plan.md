# Video-Scoped Retrieval Trace Plan

## Mục tiêu

Sau global retrieval, người dùng có thể chọn một video đáng nghi và chạy
"Tìm sâu trong video này". Lần tìm thứ hai chỉ xếp hạng keyframe của video
đó, giúp tìm đúng thời điểm mà global top-K chưa trả về.

Nguyên tắc:

- Global result và video-scoped result là hai không gian xếp hạng khác nhau.
- Không tự động chạy deep retrieval cho mọi video; chỉ chạy khi người dùng
  yêu cầu.
- Mỗi lần chạy phải có trace, latency và cấu hình đủ để tái lập/debug.
- Không thay thế hoặc làm thay đổi score/rank của kết quả global hiện có.

## Luồng

```text
Query Understanding + global retrieval
  -> Người dùng chọn video_id
  -> video-scoped retrieval (filter video_id)
       -> Qdrant visual / caption vector
       -> Elasticsearch caption / OCR / object
       -> RRF fusion cục bộ
       -> rerank cục bộ (nếu bật)
  -> VideoScopedResult + VideoScopedTrace
  -> Timeline keyframes của video
```

## API contract

### Request

`POST /api/v1/queries/{query_id}/videos/{video_id}/retrieve`

Body tùy chọn:

```json
{
  "retrieval_top_k": 100,
  "fusion_top_k": 60,
  "rerank_top_k": 30,
  "rerank_mode": "text",
  "force_refresh": false
}
```

`query_id` phải tham chiếu QueryState đã có `parsed_query` được duyệt/chạy.
`video_id` là filter bắt buộc, không nhận danh sách nhiều video trong endpoint
này.

### Response

```json
{
  "query_id": "...",
  "video_id": "L21_V001",
  "scope": "video",
  "cache_status": "miss",
  "results": [],
  "trace": {
    "scope": "video",
    "video_id": "L21_V001",
    "started_at": "...",
    "completed_at": "...",
    "duration_ms": 0,
    "retrieval_config": {},
    "engine_traces": [],
    "fusion": {},
    "rerank": {}
  }
}
```

`results[].rank` là video-local rank. UI phải hiển thị nhãn "Trong video";
không hiển thị nó như global rank.

## Trace model

Tạo model mới, tách khỏi `QueryStateRecord.engine_traces` để tránh ghi đè
global trace:

```text
VideoScopedTrace
  query_id, video_id, scope="video"
  retrieval_config: top-K, enabled engines, rerank mode
  cache_status: hit | miss | bypass
  started_at, completed_at, duration_ms
  engine_traces: EngineTraceInfo[]
  candidate_counts:
    retrieved_by_engine
    fused_unique_frames
    reranked_frames
  error: optional
```

Mỗi `EngineTraceInfo` giữ nguyên telemetry đã có, đồng thời thêm:

- `scope="video"`
- `video_id`
- filter/query thực gửi DB
- result count trước/sau mapping

Không cần copy token usage của Query Understanding: QU được tái sử dụng từ
`parsed_query` đã tồn tại. Token usage của reranker cục bộ được gắn vào trace
và trả trong response của lần deep retrieval.

## Persistence và cache

Tạo bảng/cache riêng, ví dụ `video_retrieval_runs`, không nhồi deep runs vào
payload global query state.

Cache key:

```text
query_id + video_id + dataset_language + retrieval config version
```

TTL ban đầu: 30 phút. `force_refresh=true` bỏ qua cache. Khi query plan hoặc
rerank config thay đổi, version thay đổi và cache cũ không được dùng.

Lưu trace đầy đủ, nhưng chỉ lưu results đã fusion/rerank; không lưu embedding
vector hay toàn bộ raw payload DB.

## Triển khai theo pha

1. **Models + endpoint skeleton**
   - Validation `query_id`, `video_id`, quyền state và response schema.
   - Tạo trace/persistence/cache interfaces và contract tests.

2. **Qdrant scoped retrieval**
   - Thêm optional `video_id` filter vào `QdrantIndex.search`.
   - Chạy visual và caption-vector theo cùng `SearchInput` hiện có.
   - Trace request payload, latency và candidate count.

3. **Fusion và rerank cục bộ**
   - Reuse `ParallelRetrievalRunner`, `RRFFusion`, `RerankOrchestrator`.
   - Bảo đảm dedup key là `(video_id, frame_id)` và output rank bắt đầu từ 1.

4. **Elasticsearch scoped retrieval**
   - Thêm filter `video_id.keyword` cho caption/OCR/object.
   - Chỉ bật sau khi mapping của index xác nhận field filterable.

5. **Frontend timeline**
   - Nút "Tìm sâu trong video này" trong `VideoResultCard`/dialog.
   - Loading/error/cache status độc lập với global search.
   - Hiển thị local rank, timestamp, evidence và panel trace rút gọn.

6. **Đánh giá**
   - Unit: Qdrant/ES filter, cache key, trace serialization.
   - Contract: endpoint không rò result từ video khác.
   - E2E: click video -> retrieve -> chọn frame -> submission.
   - Benchmark: recall@K trong video, p50/p95 latency, token/cost rerank.

## Tiêu chí hoàn thành

- Deep retrieval không thay đổi global result/state.
- Mọi result có đúng `video_id` được chọn.
- Trace cho biết engine nào chạy, filter nào áp dụng, số candidate ở từng pha,
  cache status, duration và token usage cục bộ.
- Cache hit trả nhanh nhưng vẫn minh bạch trên UI.
- Benchmark cho thấy tăng recall keyframe trong video với latency chấp nhận được.
