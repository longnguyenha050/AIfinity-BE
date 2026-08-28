# TRAKE v2 — hướng dẫn sử dụng

Module tự chứa giải bài toán TRAKE (chuỗi N khoảnh khắc trong một video).
Toàn bộ logic nằm trong `app/trake/`; **KIS/QA không bị ảnh hưởng** — diff
ngoài module chỉ ~40 dòng additive.

## Chạy nhanh

```bash
# 1. Cài đặt (pillow + yt-dlp đã khai báo trong pyproject)
python -m pip install -e ".[dev]"

# 2. Máy chạy cần có trên PATH:
#    - ffmpeg + ffprobe   (stage refine)
#    - node               (yt-dlp cần JS runtime cho YouTube)

# 3. .env cần:
#    EMBED_BASE_URL=...   service embed: SigLIP2-so400m (1152d) +
#                         Qwen3-Embedding-0.6B (1024d) — PHẢI đúng
#                         checkpoint đã index Qdrant, sai model = kết quả rác
#    (tùy chọn) KEYFRAME_REMOTE_BASE=https://<host>/api/v1
#                         máy KHÔNG có bộ keyframe WebP cục bộ sẽ proxy ảnh
#                         từ deployment khác; không đặt = tắt

# 4. Chạy như bình thường
python -m uvicorn app.main:app --port 8000
```

## Gọi API

Không có endpoint mới — dùng `POST /api/v1/search` với `task_type: "TRAKE"`:

```bash
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Đoạn video múa lân...\nE1: ...\nE2: ...", "mode": "auto", "task_type": "TRAKE"}'
```

Response (`TRAKEResult`):

```jsonc
{
  "task_type": "TRAKE",
  "video_id": "L24_V018",        // top-1, tương thích client cũ
  "frame_ids": [1612, 6080, 7192, 8916],
  "events": ["Lân quay vòng...", "..."],   // các sự kiện đã tách
  "sequences": [                 // TOÀN BỘ danh sách xếp hạng (<=100 dòng)
    { "video_id": "L24_V018", "frame_ids": [...], "source": "refine",
      "event_coverage": 4, "validation_score": 3.0, "score": 0.08 },
    ...
  ]
}
```

`source` của mỗi dòng: `refine` (VLM xác định frame trên frame thật —
chính xác nhất) · `dp` (căn chỉnh DP trên keyframe) · `dp_alt` (đường DP
thay thế) · `lineup` (panel do judge trích dẫn) · `hedge` (dịch ±frame) ·
`vote` (fallback khi DP bất khả thi). Lần chạy ĐẦU của một query mất
~1–2 phút (tải video + các call vision); chạy lại là tức thì nhờ cache.

## Pipeline (file nào làm gì)

```
 1. decomposer.py   1 call LLM: tách N sự kiện (VI + EN + biến thể EN),
                    subject có thuộc tính, anchor cảnh mở đầu
 2. service.py      retrieval RIÊNG từng sự kiện — EN → kênh vector siglip2
                    (multi-phrasing qua engines.MultiQueryVisualEngine),
                    VI → các kênh caption ES; semaphore 2
 3. service.py      vote video: số sự kiện tìm thấy + tổng điểm RRF
    video_ids.py    chuẩn hóa id 'L26e_V416' → 'L26_V416' TRƯỚC fusion
 4. temporal_dp.py  DP chính xác: f1<f2<…<fN, min-gap 1s, decay, k-best
 5a. validator.py   LLM xem ảnh từng sự kiện — CHỈ hiển thị điểm; chỉ
                    rerank khi anchor_match (cảnh mở đầu) phân định rõ
 5b. lineup.py      1 call vision: filmstrip 12 ô/video, so sánh cạnh
                    nhau; nhóm gần-hòa xếp theo SỐ STAGE CÓ DẪN CHỨNG
                    PANEL — không theo ranking cảm tính
 5c. refine.py      video top-1: yt-dlp tải [t−4s,t+4s] quanh mỗi sự kiện
                    (360p, ~1MB), ffmpeg tách frame thật, VLM zoom 2 bước
                    → frame chính xác ±1–2 frame
 6. service.py      sinh tối đa 100 dòng: refine → dp → hedge ±2/±5 →
                    lineup-cited → dp_alt → hedge ±12/±25
```

## Cấu hình (đọc từ `.env`, xem `settings.py` — KHÔNG nằm trong core config)

| Key | Mặc định | Ý nghĩa |
|---|---|---|
| `TRAKE_REFINE_ENABLED` | true | **Đặt `false` cho vòng OFFLINE** (cần mạng + node + ffmpeg) |
| `TRAKE_LINEUP_ENABLED` | true | judge so sánh filmstrip |
| `TRAKE_VALIDATE_ENABLED` | true | validation hiển thị |
| `TRAKE_EVENT_TOP_K` | 200 | độ sâu retrieval mỗi sự kiện |
| `TRAKE_MAX_VIDEOS` | 8 | số video vào DP |
| `TRAKE_MAX_SEQUENCES` | 100 | số dòng xếp hạng |
| `TRAKE_MIN_GAP_SECONDS` | 1.0 | khoảng cách tối thiểu giữa 2 sự kiện |
| `TRAKE_HEDGE_OFFSETS` | [-12,12,-25,25] | hedge toàn chuỗi |

## Determinism & cache

Provider không tôn trọng `seed` → mọi verdict LLM (decompose / lineup /
validate / refine) được lưu `data/trake_cache/*.json` (gitignored). Cùng
query → kết quả GIỐNG HỆT kể cả sau restart. Xóa thư mục để lấy verdict mới.

## Khắc phục sự cố

| Triệu chứng | Nguyên nhân thường gặp |
|---|---|
| `visual#eN` / `caption_qwen#eN` lỗi timeout ở query đầu | service embed chưa preload xong model — chờ `/health` của embed trả `loaded: [qwen, siglip]` rồi mới query |
| `trake_refine` = `disabled`/`empty_result` trong trace | thiếu node/ffmpeg, video mất `watch_url`, hoặc YouTube chặn — pipeline tự bỏ qua, dòng `dp` vẫn đứng đầu |
| Kết quả khác giữa 2 lần chạy | chỉ xảy ra khi xóa `data/trake_cache/` giữa 2 lần |
| Ảnh keyframe 404 trên máy dev | chưa đặt `KEYFRAME_REMOTE_BASE` |

Trace từng stage xem tại `GET /api/v1/queries/{id}/trace` (các engine
`trake_decomposer`, `trake_video_vote`, `trake_validator`, `trake_lineup`,
`trake_refine`, và `visual#e1…`, `caption_*#e1…` cho từng sự kiện).

## Nguyên tắc thiết kế (rút từ đo đạc thực tế)

**Bằng chứng retrieval > ý kiến model.** Judge chỉ được (1) THÊM giả
thuyết vào danh sách, (2) phân xử nhóm gần-hòa bằng dẫn chứng KIỂM TRA
ĐƯỢC (panel citation, cảnh mở đầu). Ranking cảm tính và boolean thuộc
tính đều đã đo là sai ở near-tie — không được override kết quả retrieval
rõ ràng. Đừng gỡ các guard này nếu chưa đo lại trên GT.

## Test

```bash
pytest tests/unit/test_trake_v2.py   # 21 test, gồm 3 guard cách ly module
```
