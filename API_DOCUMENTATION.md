# AIC 2026 Retrieval Pipeline — Technical API Documentation

Tài liệu chi tiết toàn bộ các RESTful API HTTP Interface của hệ thống **AIC 2026 Retrieval Pipeline**.

---

## 1. Tổng quan (Overview)

* **Base URL:** `http://localhost:8000`
* **API Version:** `v1` (`/api/v1`)
* **Content-Type:** `application/json`
* **Format:** JSON UTF-8
* **Protocol:** HTTP / HTTPS

---

## 2. Mô hình Dữ liệu Core Schemas (Data Models)

### 2.1. Request Models

#### `QueryRequest`
```json
{
  "query": "string (bắt buộc, câu query từ người dùng)",
  "mode": "string ('auto' | 'review', mặc định 'auto')"
}
```

#### `ApproveQueryRequest`
```json
{
  "version": "integer (bắt buộc, version hiện tại của QueryStateRecord để kiểm soát xung đột)"
}
```

---

### 2.2. Response & Domain Models

#### `Candidate`
```json
{
  "candidate_id": "string (hash SHA-256 duy nhất của keyframe)",
  "keyframe_id": "string (ví dụ: 'L01_V001/1500')",
  "video_id": "string (ví dụ: 'L01_V001')",
  "frame_id": "integer (ví dụ: 1500)",
  "timestamp": "float | null (thời gian tính bằng giây)",
  "image_path": "string | null (đường dẫn file ảnh)",
  "source": "string ('visual' | 'caption' | 'ocr' | 'asr' | 'object')",
  "score": "float (điểm số từ engine)",
  "rank": "integer (xếp hạng >= 1)",
  "metadata": "object (thông tin bổ sung)"
}
```

#### `SearchStrategy`
```json
{
  "visual": "boolean (bật/tắt Visual Search, mặc định true)",
  "caption": "boolean (bật/tắt Caption Search, mặc định true)",
  "ocr": "boolean (bật/tắt OCR Text Search, mặc định false)",
  "asr": "boolean (bật/tắt ASR Speech Search, mặc định false)",
  "object": "boolean (bật/tắt Object Count/Label Search, mặc định false)"
}
```

#### `ParsedQuery`
```json
{
  "raw_query": "string",
  "task_type": "string ('KIS' | 'QA' | 'TRAKE')",
  "retrieval_query": "string",
  "question": "string | null",
  "sub_queries": ["string"],
  "entities": ["string"],
  "attributes": ["string"],
  "actions": ["string"],
  "spatial_relations": ["string"],
  "temporal_relations": ["string"],
  "events": ["string"],
  "search_strategy": "SearchStrategy Object",
  "need_vlm_rerank": "boolean",
  "need_external_image": "boolean",
  "confidence": "float"
}
```

#### `EnhancedQuery`
```json
{
  "semantic_queries": ["string (tối đa 3 variants)"],
  "visual_queries": ["string (tối đa 3 variants)"],
  "keyword_queries": ["string"],
  "ocr_keywords": ["string"],
  "asr_keywords": ["string"],
  "object_keywords": ["string"],
  "external_images": ["string (đường dẫn/URL ảnh OOV)"]
}
```

---

### 2.3. Competition Output Models

#### `KISResult` (Task KIS)
```json
{
  "task_type": "KIS",
  "results": [
    {
      "video_id": "string",
      "frame_id": "integer",
      "score": "float"
    }
  ]
}
```

#### `QAResult` (Task QA)
```json
{
  "task_type": "QA",
  "video_id": "string",
  "frame_id": "integer",
  "answer": "string (câu trả lời ngắn gọn)",
  "confidence": "float"
}
```

#### `TRAKEResult` (Task TRAKE)
```json
{
  "task_type": "TRAKE",
  "video_id": "string",
  "frame_ids": ["integer (chuỗi thứ tự frame theo thời gian)"]
}
```

---

## 3. Danh sách Endpoints Chi tiết

### 3.1. System & Health Check

#### `GET /health`
Kiểm tra trạng thái sẵn sàng của API Server.

* **Response (200 OK):**
```json
{
  "status": "ok"
}
```

---

### 3.2. Tìm kiếm Tự động End-to-End (Main Search API)

#### `POST /api/v1/search`
Endpoint chính tiếp nhận query, chạy tự động luồng: **Query Understanding ➔ Query Enhancement ➔ Multi-Engine Parallel Retrieval ➔ RRF Fusion ➔ VLM Reranking ➔ Solver Workflow**.

* **Request Body:**
```json
{
  "query": "Người đàn ông mặc áo đỏ đang đạp xe",
  "mode": "auto"
}
```

* **Response (200 OK — Ví dụ Task KIS):**
```json
{
  "task_type": "KIS",
  "results": [
    {
      "video_id": "L01_V001",
      "frame_id": 1500,
      "score": 0.9412
    },
    {
      "video_id": "L01_V001",
      "frame_id": 500,
      "score": 0.885
    }
  ]
}
```

* **Response (200 OK — Ví dụ Task QA):**
```json
{
  "task_type": "QA",
  "video_id": "L05_V005",
  "frame_id": 888,
  "answer": "blue",
  "confidence": 0.92
}
```

* **Response (200 OK — Ví dụ Task TRAKE):**
```json
{
  "task_type": "TRAKE",
  "video_id": "L10_V010",
  "frame_ids": [100, 150, 200, 250]
}
```

---

### 3.3. Luồng Quản lý Query & Duyệt Người Dùng (HITL Review Flow)

#### `POST /api/v1/queries`
Khởi tạo một Query Record mới. Nếu `mode="auto"`, hệ thống chạy tự động đến `SEARCHING`. Nếu `mode="review"`, dừng ở `PENDING_QUERY_REVIEW`.

* **Request Body:**
```json
{
  "query": "Tìm cảnh có biển ghi chữ Vinamilk",
  "mode": "review"
}
```

* **Response (201 Created):**
```json
{
  "query_id": "3a7b9c1d-8e4f-4a2b-9c1d-8e4f4a2b9c1d",
  "raw_query": "Tìm cảnh có biển ghi chữ Vinamilk",
  "mode": "review",
  "state": "PENDING_QUERY_REVIEW",
  "parsed_query": {
    "raw_query": "Tìm cảnh có biển ghi chữ Vinamilk",
    "task_type": "KIS",
    "retrieval_query": "signboard with text Vinamilk",
    "search_strategy": {
      "visual": true,
      "caption": true,
      "ocr": true,
      "asr": false,
      "object": false
    },
    "need_vlm_rerank": false,
    "need_external_image": true,
    "confidence": 0.98
  },
  "enhanced_query": null,
  "version": 3,
  "created_at": "2026-08-07T23:00:00.000Z",
  "updated_at": "2026-08-07T23:00:00.000Z",
  "audit_log": [ ... ]
}
```

---

#### `GET /api/v1/queries/{query_id}`
Lấy thông tin và trạng thái hiện tại của một Query.

* **Path Parameters:**
  * `query_id` (string): ID của query.
* **Response (200 OK):** Trả về `QueryStateRecord`.
* **Response (404 Not Found):** `{"detail": "Query ID '...' not found."}`

---

#### `GET /api/v1/queries/{query_id}/trace`
Lấy toàn bộ thông tin Debug Trace và Log Audit của Query.

* **Path Parameters:**
  * `query_id` (string): ID của query.
* **Response (200 OK):**
```json
{
  "query_id": "3a7b9c1d-8e4f-4a2b-9c1d-8e4f4a2b9c1d",
  "state": "SEARCHING",
  "mode": "review",
  "parsed_query": { ... },
  "enhanced_query": { ... },
  "audit_log": [
    {"state": "CREATED", "timestamp": "...", "action": "created"},
    {"state": "QUERY_PARSED", "timestamp": "...", "action": "query_parsed"},
    {"state": "PENDING_QUERY_REVIEW", "timestamp": "...", "action": "pending_review"}
  ],
  "version": 5
}
```

---

#### `PATCH /api/v1/queries/{query_id}/parsed-query`
Chỉnh sửa thông tin `ParsedQuery` khi query đang ở trạng thái `PENDING_QUERY_REVIEW`.

* **Query Parameters:**
  * `expected_version` (integer, bắt buộc): Version hiện tại để kiểm soát xung đột.
* **Request Body:** ParsedQuery Object mới.
* **Response (200 OK):** Trả về `QueryStateRecord` đã được cập nhật.
* **Response (400 Bad Request):** Nếu query không ở trạng thái `PENDING_QUERY_REVIEW` hoặc sai version.

---

#### `POST /api/v1/queries/{query_id}/approve-query`
Phê duyệt thông tin `ParsedQuery`. Hệ thống sẽ tự động kích hoạt bước Query Enhancement và chuyển sang `PENDING_ENHANCEMENT_REVIEW` (nếu `mode="review"`) hoặc `SEARCHING` (nếu `mode="auto"`).

* **Request Body:**
```json
{
  "version": 3
}
```
* **Response (200 OK):** Trả về `QueryStateRecord` đã chuyển trạng thái.

---

#### `PATCH /api/v1/queries/{query_id}/enhancement`
Chỉnh sửa thông tin `EnhancedQuery` khi query đang ở trạng thái `PENDING_ENHANCEMENT_REVIEW`.

* **Query Parameters:**
  * `expected_version` (integer, bắt buộc).
* **Request Body:** EnhancedQuery Object mới.
* **Response (200 OK):** Trả về `QueryStateRecord` đã cập nhật.

---

#### `POST /api/v1/queries/{query_id}/approve-enhancement`
Phê duyệt thông tin Query Enhancement và chuyển query sang trạng thái sẵn sàng tìm kiếm `SEARCHING`.

* **Request Body:**
```json
{
  "version": 6
}
```
* **Response (200 OK):** Trả về `QueryStateRecord` ở trạng thái `SEARCHING`.

---

## 4. Xử lý Lỗi (Error Handling)

Hệ thống trả về các HTTP Status Code chuẩn cùng định dạng JSON lỗi thống nhất:

| HTTP Status | Nguyên nhân | Schema Response |
| :--- | :--- | :--- |
| **400 Bad Request** | Vi phạm tham số, sai trạng thái chuyển đổi (`InvalidStateTransitionError`), hoặc xung đột phiên bản dữ liệu (`ConcurrencyError`). | `{"detail": "Mô tả chi tiết lỗi"}` |
| **404 Not Found** | Không tìm thấy `query_id`. | `{"detail": "Query ID '...' not found."}` |
| **422 Unprocessable Entity** | Body gửi lên không đúng định dạng JSON hoặc thiếu trường bắt buộc. | Schema Validation Error chuẩn của FastAPI/Pydantic. |
| **500 Internal Error** | Lỗi server nội bộ không lường trước. | `{"detail": "Internal server error"}` |

---

## 5. Ví dụ Code Gọi API (Code Examples)

### 5.1. cURL (Main Search)
```bash
curl -X POST "http://localhost:8000/api/v1/search" \
     -H "Content-Type: application/json" \
     -d '{"query": "Người đàn ông mặc áo đỏ đang đạp xe", "mode": "auto"}'
```

### 5.2. Python `httpx` (Async Client)
```python
import httpx
import asyncio


async def search_query():
    async with httpx.AsyncClient(base_url="http://localhost:8000") as client:
        response = await client.post(
            "/api/v1/search", json={"query": "Tìm logo Vinamilk", "mode": "auto"}
        )
        print("Status Code:", response.status_code)
        print("Result:", response.json())


asyncio.run(search_query())
```
