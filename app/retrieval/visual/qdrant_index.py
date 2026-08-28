import asyncio
import time

import httpx
import numpy as np

from app.core.config import settings
from app.core.logging import logger

# Fields required by downstream fusion, scoring, and UI rendering.
# Projecting only needed fields avoids disk I/O and network serialization
# overhead for unused large text columns (e.g. embedding_text, abs_keyframe_path).
_RETRIEVAL_PAYLOAD_FIELDS: list[str] = [
    "video_id",
    "frame_id",
    "full_keyframe_id",
    "pts_time",
    "watch_url",
    "keyframe_index",
    "relative_keyframe_path",
    "folder_id",
    "keyframe_filename",
    "caption",
    "object",
    "ocr",
    "asr",
]

# Idle threshold (seconds) after which we pre-warm the connection before
# the real request.
_IDLE_WARM_THRESHOLD: float = 45.0

class QdrantIndex:
    """Qdrant REST API vector index search wrapper."""

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        collection_name: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.url = (url or settings.QDRANT_URL or "").rstrip("/")
        self.api_key = api_key or settings.QDRANT_API_KEY or ""
        self.collection_name = (
            collection_name or settings.QDRANT_COLLECTION or "embeddings"
        )
        self._external_client = http_client
        self._last_request_at: float = 0.0

    def _get_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key
        if settings.CF_ACCESS_CLIENT_ID:
            headers["CF-Access-Client-Id"] = settings.CF_ACCESS_CLIENT_ID
        if settings.CF_ACCESS_CLIENT_SECRET:
            headers["CF-Access-Client-Secret"] = settings.CF_ACCESS_CLIENT_SECRET
        return headers

    async def _warm_connection(self) -> None:
        """Send a cheap GET to /healthz to force TCP/TLS handshake on a fresh
        connection and bring Qdrant's HNSW mmap pages back into the OS page
        cache — all *before* the real search eats its timeout budget.

        Swallows all errors: warm-up is best-effort."""
        try:
            url = f"{self.url}/healthz"
            headers = self._get_headers()
            if self._external_client is not None:
                await self._external_client.get(url, headers=headers, timeout=3.0)
            else:
                async with httpx.AsyncClient(verify=settings.QDRANT_VERIFY_SSL) as client:
                    await client.get(url, headers=headers, timeout=3.0)
        except Exception as exc:  # noqa: BLE001 - warm-up is best-effort
            logger.debug("Qdrant warm-up request failed (ignored): {}", exc)

    async def _post(self, endpoint: str, payload: dict) -> dict:
        if not self.url:
            raise ValueError("QDRANT_URL is not configured")

        # Pre-warm connection after prolonged idle to avoid stale-socket timeout.
        now = time.monotonic()
        if now - self._last_request_at > _IDLE_WARM_THRESHOLD:
            logger.debug("Qdrant connection idle >{:.0f}s — warming up", _IDLE_WARM_THRESHOLD)
            await self._warm_connection()
        self._last_request_at = now

        full_url = f"{self.url}{endpoint}"
        headers = self._get_headers()

        retries = max(0, settings.QDRANT_TRANSIENT_RETRIES)
        for attempt in range(retries + 1):
            try:
                if self._external_client is not None:
                    resp = await self._external_client.post(
                        full_url,
                        headers=headers,
                        json=payload,
                        timeout=settings.QDRANT_REQUEST_TIMEOUT_SECONDS,
                    )
                else:
                    async with httpx.AsyncClient(verify=settings.QDRANT_VERIFY_SSL) as client:
                        resp = await client.post(
                            full_url,
                            headers=headers,
                            json=payload,
                            timeout=settings.QDRANT_REQUEST_TIMEOUT_SECONDS,
                        )
                resp.raise_for_status()
                self._last_request_at = time.monotonic()
                return resp.json()
            except (
                httpx.TimeoutException,
                httpx.NetworkError,
                httpx.RemoteProtocolError,
            ) as exc:
                if attempt >= retries:
                    raise RuntimeError(
                        f"Qdrant request failed after {attempt + 1} attempts: {exc!r}"
                    ) from exc
                await asyncio.sleep(0.3 * (attempt + 1))
            except httpx.HTTPStatusError as exc:
                retryable = exc.response.status_code in (429, 502, 503, 504)
                if not retryable or attempt >= retries:
                    raise
                await asyncio.sleep(0.3 * (attempt + 1))

        raise RuntimeError("Qdrant retry loop exhausted")

    async def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 100,
        using_vector: str = "siglip2",
        video_id: str | None = None,
    ) -> list[dict]:
        """Search top-K nearest keyframe points in Qdrant using specified named vector.

        When ``video_id`` is given, only keyframes of that video are ranked
        (video-scoped deep retrieval).
        """
        # Dimension validation
        dim = (
            query_vector.shape[0]
            if hasattr(query_vector, "shape")
            else len(query_vector)
        )
        if using_vector == "siglip2" and dim != settings.SIGLIP_VECTOR_SIZE:
            raise ValueError(
                f"SigLIP vector dimension mismatch: expected {settings.SIGLIP_VECTOR_SIZE}, got {dim}"
            )
        if using_vector == "caption" and dim != settings.CAPTION_VECTOR_SIZE:
            raise ValueError(
                f"Caption vector dimension mismatch: expected {settings.CAPTION_VECTOR_SIZE}, got {dim}"
            )

        endpoint = f"/collections/{self.collection_name}/points/search"
        body = {
            "vector": {"name": using_vector, "vector": query_vector.tolist()},
            "limit": top_k,
            "params": {"hnsw_ef": settings.QDRANT_HNSW_EF},
            "with_payload": _RETRIEVAL_PAYLOAD_FIELDS,
            "with_vector": False,
        }
        if video_id:
            body["filter"] = {
                "must": [{"key": "video_id", "match": {"value": video_id}}]
            }
        data = await self._post(endpoint, body)
        raw_result = data.get("result")

        if isinstance(raw_result, list):
            raw_points = raw_result
        elif isinstance(raw_result, dict) and "points" in raw_result:
            raw_points = raw_result["points"]
        else:
            raw_points = []
        valid_matches: list[dict] = []
        rank = 1
        for p in raw_points:
            payload = p.get("payload", {})
            point_video_id = payload.get("video_id")
            frame_id = payload.get("frame_id")
            point_id = p.get("id")

            if not point_video_id or frame_id is None:
                logger.warning(
                    f"Skipping Qdrant point {point_id} missing video_id or frame_id"
                )
                continue

            match_data = {
                "_id": str(point_id) if point_id is not None else None,
                "point_id": str(point_id) if point_id is not None else None,
                "video_id": str(point_video_id),
                "frame_id": int(frame_id),
                "keyframe_id": payload.get("full_keyframe_id")
                or f"{point_video_id}_{frame_id}",
                "full_keyframe_id": payload.get("full_keyframe_id")
                or f"{point_video_id}_{frame_id}",
                "timestamp": payload.get("pts_time"),
                "watch_url": payload.get("watch_url"),
                "keyframe_index": payload.get("keyframe_index"),
                "relative_keyframe_path": payload.get("relative_keyframe_path"),
                "image_path": payload.get("relative_keyframe_path"),
                "score": float(p.get("score", 0.0)),
                "rank": rank,
                "folder_id": payload.get("folder_id"),
                "keyframe_filename": payload.get("keyframe_filename"),
                "caption": payload.get("caption"),
                "object": payload.get("object"),
                "ocr": payload.get("ocr"),
                "asr": payload.get("asr"),
            }
            valid_matches.append(match_data)
            rank += 1

        return valid_matches

    async def get_keyframe(self, video_id: str, frame_id: int) -> dict | None:
        """Fetch payload for a specific keyframe point by video_id and frame_id using scroll."""
        endpoint = f"/collections/{self.collection_name}/points/scroll"
        body = {
            "filter": {
                "must": [
                    {"key": "video_id", "match": {"value": video_id}},
                    {"key": "frame_id", "match": {"value": frame_id}},
                ]
            },
            "limit": 1,
            "with_payload": True,
            "with_vector": False,
        }

        data = await self._post(endpoint, body)
        result = data.get("result", {})
        points = result.get("points", []) if isinstance(result, dict) else (result if isinstance(result, list) else [])

        if not points:
            return None

        p = points[0]
        payload = p.get("payload", {})
        payload["score"] = float(p.get("score", 1.0))
        return payload

    async def get_video_keyframes(self, video_id: str, limit: int = 2000) -> list[dict]:
        """Fetch all keyframe points for a video_id using scroll."""
        endpoint = f"/collections/{self.collection_name}/points/scroll"
        body = {
            "filter": {
                "must": [
                    {"key": "video_id", "match": {"value": video_id}},
                ]
            },
            "limit": limit,
            "with_payload": True,
            "with_vector": False,
        }

        data = await self._post(endpoint, body)
        result = data.get("result", {})
        points = result.get("points", []) if isinstance(result, dict) else (result if isinstance(result, list) else [])
        return [p.get("payload", {}) for p in points]

    async def get_all_keyframes(self, page_size: int = 1000) -> list[dict]:
        """Fetch every keyframe payload using Qdrant scroll pagination.

        Only fields needed by the library view are projected. Qdrant offsets
        are opaque (and may be UUID strings), so they are passed back exactly
        as returned by the previous page.
        """
        endpoint = f"/collections/{self.collection_name}/points/scroll"
        payloads: list[dict] = []
        offset: int | str | None = None
        seen_offsets: set[str] = set()

        while True:
            body: dict = {
                "limit": page_size,
                "with_payload": [
                    "video_id",
                    "frame_id",
                    "full_keyframe_id",
                    "pts_time",
                    "watch_url",
                    "keyframe_index",
                    "relative_keyframe_path",
                ],
                "with_vector": False,
            }
            if offset is not None:
                body["offset"] = offset

            data = await self._post(endpoint, body)
            result = data.get("result", {})
            if not isinstance(result, dict):
                break

            points = result.get("points", [])
            if not isinstance(points, list):
                break
            payloads.extend(
                point.get("payload", {})
                for point in points
                if isinstance(point, dict)
                and isinstance(point.get("payload"), dict)
            )

            next_offset = result.get("next_page_offset")
            if next_offset is None or not points:
                break
            offset_key = repr(next_offset)
            if offset_key in seen_offsets:
                logger.warning("Qdrant scroll returned a repeated offset; stopping")
                break
            seen_offsets.add(offset_key)
            offset = next_offset

        return payloads

    async def get_video_duration(self, video_id: str, limit: int = 10000) -> float:
        """Max ``pts_time`` (seconds) across a video's keyframes ≈ video duration.

        Projects only ``pts_time`` to keep the scroll payload small. Returns 0.0
        when the video has no keyframes or no timestamps.
        """
        endpoint = f"/collections/{self.collection_name}/points/scroll"
        body = {
            "filter": {
                "must": [
                    {"key": "video_id", "match": {"value": video_id}},
                ]
            },
            "limit": limit,
            "with_payload": ["pts_time"],
            "with_vector": False,
        }

        data = await self._post(endpoint, body)
        result = data.get("result", {})
        points = result.get("points", []) if isinstance(result, dict) else (result if isinstance(result, list) else [])
        durations = [
            p["payload"]["pts_time"]
            for p in points
            if p.get("payload", {}).get("pts_time") is not None
        ]
        return float(max(durations)) if durations else 0.0

    async def check_health(self) -> dict:
        """Check connectivity to Qdrant cluster and collection status."""
        if not self.url:
            return {"status": "unconfigured", "detail": "QDRANT_URL is not set"}
        try:
            endpoint = f"/collections/{self.collection_name}"
            full_url = f"{self.url}{endpoint}"
            headers = self._get_headers()
            if self._external_client is not None:
                resp = await self._external_client.get(
                    full_url, headers=headers, timeout=10.0
                )
            else:
                async with httpx.AsyncClient(verify=settings.QDRANT_VERIFY_SSL) as client:
                    resp = await client.get(full_url, headers=headers, timeout=10.0)
            resp.raise_for_status()
            data = resp.json()
            status = data.get("result", {}).get("status") or "ok"
            return {
                "status": "healthy",
                "collection": self.collection_name,
                "collection_status": status,
            }
        except Exception as e:  # noqa: BLE001 - health endpoint must stay responsive
            return {"status": "unhealthy", "detail": str(e)}
