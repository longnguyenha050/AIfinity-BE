import hashlib
from abc import ABC, abstractmethod
from typing import Any

import httpx
import numpy as np

from app.core.config import settings
from app.core.logging import logger


class CaptionTextEncoder(ABC):
    """Abstract interface for text embedding models for dense caption retrieval (e.g. Qwen)."""

    embedding_mode: str = "abstract"

    @abstractmethod
    async def encode_text(self, text: str) -> np.ndarray:
        """Encode text query into normalized embedding vector."""


class FakeCaptionEncoder(CaptionTextEncoder):
    """Deterministic development encoder compatible with Qwen caption vector dimensions (1024d).

    Used for local testing and CI when the remote embedding endpoint is unavailable.
    """

    embedding_mode: str = "fake"

    def __init__(self, dim: int | None = None):
        self.dim = dim or settings.CAPTION_VECTOR_SIZE or 1024

    @staticmethod
    def _seed(value: str) -> int:
        digest = hashlib.sha256(value.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % (2**32)

    async def encode_text(self, text: str) -> np.ndarray:
        rng = np.random.RandomState(self._seed(f"caption_text:{text}"))
        vec = rng.randn(self.dim).astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


class RemoteCaptionEncoder(CaptionTextEncoder):
    """Remote HTTP embedding encoder for dense Caption retrieval using Qwen model."""

    embedding_mode: str = "remote"

    def __init__(
        self,
        base_url: str | None = None,
        api_token: str | None = None,
        model: str | None = None,
        dim: int | None = None,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.base_url = (base_url or settings.EMBED_BASE_URL or "").rstrip("/")
        self.api_token = api_token or settings.SIGLIP_EMBED_API_TOKEN or ""
        self.model = model or settings.CAPTION_EMBED_MODEL or "qwen"
        self.dim = dim or settings.CAPTION_VECTOR_SIZE or 1024
        self._external_client = http_client

    @staticmethod
    def _format_qwen_query(text: str) -> str:
        """Apply Qwen3's retrieval-query wrapper after query rewriting."""
        query_content = text.strip()
        instruction = settings.QWEN_QUERY_INSTRUCTION.strip()
        return f"Instruct: {instruction}\nQuery: {query_content}"

    async def encode_text(self, text: str) -> np.ndarray:
        if not self.base_url:
            raise ValueError("EMBED_BASE_URL is not configured for Caption embedding")

        url = f"{self.base_url}/embed/text"
        headers = {
            "Content-Type": "application/json",
            "accept": "application/json",
        }
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"

        payload: dict[str, Any] = {
            "text": self._format_qwen_query(text),
            "model": self.model,
            "normalize": True,
        }

        logger.debug(
            f"Encoding text with RemoteCaptionEncoder (model={self.model}) at {url}"
        )

        if self._external_client is not None:
            resp = await self._external_client.post(
                url,
                headers=headers,
                json=payload,
                timeout=settings.EMBED_REQUEST_TIMEOUT_SECONDS,
            )
        else:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=settings.EMBED_REQUEST_TIMEOUT_SECONDS,
                )

        resp.raise_for_status()
        data = resp.json()

        if (
            "embeddings" in data
            and isinstance(data["embeddings"], list)
            and len(data["embeddings"]) > 0
        ):
            raw_vec = data["embeddings"][0]
        elif "embedding" in data and isinstance(data["embedding"], list):
            raw_vec = data["embedding"]
        elif "vector" in data and isinstance(data["vector"], list):
            raw_vec = data["vector"]
        elif isinstance(data, list):
            raw_vec = data
        else:
            raise ValueError(
                f"Unexpected response format from Caption embedding API: {data}"
            )

        vec = np.array(raw_vec, dtype=np.float32)

        if vec.ndim != 1 or vec.shape[0] != self.dim:
            raise ValueError(
                f"Caption vector dimension mismatch: expected {self.dim}, got {vec.shape}"
            )

        if not np.isfinite(vec).all():
            raise ValueError("Caption vector contains non-finite values (NaN/Inf)")

        return vec
