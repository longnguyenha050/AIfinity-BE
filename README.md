# AIfinity Backend

FastAPI backend cho hệ thống video-keyframe retrieval. Backend phân tích truy vấn, tìm kiếm song song trên Qdrant và Elasticsearch, fusion bằng RRF, rerank bằng LLM text và trả trace để debug.

## Luồng xử lý

```text
Query
  -> Query Understanding (Azure AI Foundry, tùy chọn)
  -> Parallel retrieval
       - Qdrant / siglip2: visual embedding
       - Qdrant / caption: Qwen embedding (tùy chọn)
       - Elasticsearch: caption, OCR, object
  -> RRF fusion + deduplication
  -> Elasticsearch enrichment
  -> LLM text rerank (tùy chọn)
  -> Result + SQLite query state/history + trace
```

ASR và VLM rerank hiện không nằm trong luồng chạy. LLM rerank chỉ dùng caption/OCR/object từ Elasticsearch, không gửi ảnh đến model.

## Yêu cầu

- Python 3.10+
- Qdrant collection `embeddings` với named vectors `siglip2` (1152 chiều) và `caption` (1024 chiều)
- Elasticsearch index `extracts`
- Embedding service tương thích `EMBED_BASE_URL`
- Azure AI Foundry nếu bật Query Understanding hoặc LLM rerank

## Cấu hình

Tạo `.env` từ `.env.example`; không commit file này.

```dotenv
# Databases
QDRANT_URL=
QDRANT_API_KEY=
QDRANT_COLLECTION=embeddings
QDRANT_COLLECTION_EN=embeddings_en
ELASTICSEARCH_URL=
ELASTICSEARCH_API_KEY=
ELASTICSEARCH_INDEX=extracts
ELASTICSEARCH_INDEX_EN=extracts_en

# Embeddings
EMBED_BASE_URL=
SIGLIP_EMBED_API_TOKEN=
SIGLIP_FAKE_ENABLED=false
CAPTION_VECTOR_RETRIEVAL_ENABLED=true
CAPTION_FAKE_ENABLED=false

# Azure AI Foundry
AZURE_FOUNDRY_ENDPOINT=
AZURE_FOUNDRY_API_KEY=
AZURE_FOUNDRY_DEPLOYMENT=gpt-5.4-mini
QUERY_UNDERSTANDING_ENABLED=true
LLM_RERANK_ENABLED=true

# Local state and thumbnails
STATE_DATABASE_PATH=./data/aic_state.db
KEYFRAME_LOCAL_ROOT=./data/keyframe_compressed_webp
```

Fake embeddings chỉ dùng để kiểm tra kết nối trong development, không dùng để đánh giá retrieval. `KEYFRAME_LOCAL_ROOT` cần có cấu trúc `<video_id>/<frame_id>.webp` hoặc định dạng ảnh được hỗ trợ.

## Chạy API

```powershell
python -m pip install -e ".[dev]"
python -m uvicorn app.main:app --reload --port 8000
```

Sau đó truy cập:

- Health: `http://localhost:8000/health`
- Database health: `http://localhost:8000/health/db`
- OpenAPI: `http://localhost:8000/docs`

## API chính

| Endpoint | Mục đích |
| --- | --- |
| `POST /api/v1/search` | Chạy tìm kiếm tự động end-to-end |
| `POST /api/v1/queries` | Tạo record cho review workflow |
| `POST /api/v1/queries/{query_id}/understand` | Chạy Query Understanding |
| `POST /api/v1/queries/{query_id}/approve-query` | Duyệt query đã chỉnh sửa |
| `POST /api/v1/queries/{query_id}/execute` | Thực thi record đã duyệt |
| `GET /api/v1/queries/{query_id}/trace` | Trace state, latency và engine result |
| `GET /api/v1/keyframes/{video_id}/{frame_id}/image` | Tải thumbnail local |

## Kiểm thử

```powershell
# Unit/integration tests không cần dịch vụ ngoài
pytest -q

# Live retrieval tests (cần cấu hình dịch vụ ngoài)
pytest -m live_retrieval
```

## Dữ liệu cục bộ

`.env`, `data/` (keyframes và SQLite state), cache Python, virtualenv và benchmark sinh ra đều được `.gitignore` loại trừ. Chỉ commit mã nguồn, test và cấu hình mẫu.
