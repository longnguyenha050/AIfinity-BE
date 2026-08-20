import asyncio

import httpx
import numpy as np

from app.core.config import settings
from app.core.logging import logger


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

    def _get_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key
        if settings.CF_ACCESS_CLIENT_ID:
            headers["CF-Access-Client-Id"] = settings.CF_ACCESS_CLIENT_ID
        if settings.CF_ACCESS_CLIENT_SECRET:
            headers["CF-Access-Client-Secret"] = settings.CF_ACCESS_CLIENT_SECRET
        return headers

    async def _post(self, endpoint: str, payload: dict) -> dict:
        if not self.url:
            raise ValueError("QDRANT_URL is not configured")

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
                    async with httpx.AsyncClient() as client:
                        resp = await client.post(
                            full_url,
                            headers=headers,
                            json=payload,
                            timeout=settings.QDRANT_REQUEST_TIMEOUT_SECONDS,
                        )
                resp.raise_for_status()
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
                await asyncio.sleep(0.15 * (attempt + 1))
            except httpx.HTTPStatusError as exc:
                retryable = exc.response.status_code in (429, 502, 503, 504)
                if not retryable or attempt >= retries:
                    raise
                await asyncio.sleep(0.15 * (attempt + 1))

        raise RuntimeError("Qdrant retry loop exhausted")

    async def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 100,
        using_vector: str = "siglip2",
    ) -> list[dict]:
        """Search top-K nearest keyframe points in Qdrant using specified named vector."""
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

        endpoint = f"/collections/{self.collection_name}/points/query"
        body = {
            "query": query_vector.tolist(),
            "using": using_vector,
            "limit": top_k,
            "with_payload": True,
            "with_vector": False,
        }
        data = await self._post(endpoint, body)
        result = data.get("result", {})

        if isinstance(result, dict) and "points" in result:
            raw_points = result["points"]
        elif isinstance(result, list):
            raw_points = result
        else:
            raw_points = []

        valid_matches: list[dict] = []
        rank = 1
        for p in raw_points:
            payload = p.get("payload", {})
            video_id = payload.get("video_id")
            frame_id = payload.get("frame_id")
            point_id = p.get("id")

            if not video_id or frame_id is None:
                logger.warning(
                    f"Skipping Qdrant point {point_id} missing video_id or frame_id"
                )
                continue

            match_data = {
                "_id": str(point_id) if point_id is not None else None,
                "point_id": str(point_id) if point_id is not None else None,
                "video_id": str(video_id),
                "frame_id": int(frame_id),
                "keyframe_id": payload.get("full_keyframe_id")
                or f"{video_id}_{frame_id}",
                "full_keyframe_id": payload.get("full_keyframe_id")
                or f"{video_id}_{frame_id}",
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
        """Fetch payload for a specific keyframe point by video_id and frame_id."""
        endpoint = f"/collections/{self.collection_name}/points/query"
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

        if isinstance(result, dict) and "points" in result:
            points = result["points"]
        elif isinstance(result, list):
            points = result
        else:
            points = []

        if not points:
            return None

        p = points[0]
        payload = p.get("payload", {})
        payload["score"] = float(p.get("score", 1.0))
        return payload

    async def get_video_keyframes(self, video_id: str, limit: int = 2000) -> list[dict]:
        """Fetch all keyframe points for a video_id."""
        endpoint = f"/collections/{self.collection_name}/points/query"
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

        if isinstance(result, dict) and "points" in result:
            points = result["points"]
        elif isinstance(result, list):
            points = result
        else:
            points = []

        res: list[dict] = []
        for p in points:
            payload = p.get("payload", {})
            res.append(payload)
        return res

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
                    full_url, headers=headers, timeout=5.0
                )
            else:
                async with httpx.AsyncClient() as client:
                    resp = await client.get(full_url, headers=headers, timeout=5.0)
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
