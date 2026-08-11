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
            collection_name or settings.QDRANT_COLLECTION or "siglip2_vector"
        )
        self._external_client = http_client

    def _get_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key
        return headers

    async def _post(self, endpoint: str, payload: dict) -> dict:
        if not self.url:
            raise ValueError("QDRANT_URL is not configured")

        full_url = f"{self.url}{endpoint}"
        headers = self._get_headers()

        if self._external_client is not None:
            resp = await self._external_client.post(
                full_url, headers=headers, json=payload, timeout=10.0
            )
        else:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    full_url, headers=headers, json=payload, timeout=10.0
                )

        resp.raise_for_status()
        return resp.json()

    async def search(self, query_vector: np.ndarray, top_k: int = 100) -> list[dict]:
        """Search top-K nearest keyframe points in Qdrant."""
        endpoint = f"/collections/{self.collection_name}/points/query"
        body = {
            "query": query_vector.tolist(),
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

            if not video_id or frame_id is None:
                logger.warning(
                    f"Skipping Qdrant point {p.get('id')} missing video_id or frame_id"
                )
                continue

            match_data = {
                "video_id": str(video_id),
                "frame_id": int(frame_id),
                "keyframe_id": payload.get("full_keyframe_id")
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

    async def get_video_keyframes(
        self, video_id: str, limit: int = 2000
    ) -> list[dict]:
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
