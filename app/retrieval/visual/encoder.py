from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np

from app.core.config import settings
from app.core.logging import logger

if TYPE_CHECKING:
    from app.image_search.input_image import NormalizedInputImage


class VisionTextEncoder(ABC):
    """Abstract vision-text embedding model interface (CLIP, SigLIP2, BEiT3, PE)."""

    @abstractmethod
    async def encode_text(self, text: str) -> np.ndarray:
        """Encode text query into normalized embedding vector."""

    @abstractmethod
    async def encode_image(self, image: NormalizedInputImage) -> np.ndarray:
        """Encode normalized image into normalized embedding vector."""


class FakeSiglipEncoder(VisionTextEncoder):
    """Deterministic development encoder compatible with SigLIP2 dimensions.

    Uses SHA-256 seeded pseudorandom vectors to remain deterministic across
    runs without downloading a large transformer model.
    """

    embedding_mode: str = "fake"

    def __init__(self, dim: int | None = None):
        self.dim = dim or settings.SIGLIP_VECTOR_SIZE

    @staticmethod
    def _seed(value: str) -> int:
        digest = hashlib.sha256(value.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % (2**32)

    async def encode_text(self, text: str) -> np.ndarray:
        rng = np.random.RandomState(self._seed(f"text:{text}"))
        vec = rng.randn(self.dim).astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    async def encode_image(self, image: NormalizedInputImage) -> np.ndarray:
        rng = np.random.RandomState(self._seed(f"image:{image.sha256}"))
        vec = rng.randn(self.dim).astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


class RemoteSiglipEncoder(VisionTextEncoder):
    """SigLIP remote HTTP embedding encoder."""

    embedding_mode: str = "remote"

    def __init__(
        self,
        base_url: str | None = None,
        api_token: str | None = None,
        model: str | None = None,
        dim: int | None = None,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.base_url = (
            base_url if base_url is not None else (settings.EMBED_BASE_URL or "")
        ).rstrip("/")
        self.api_token = api_token or settings.SIGLIP_EMBED_API_TOKEN or ""
        self.model = model or settings.SIGLIP_EMBED_MODEL or "siglip"
        self.dim = dim or settings.SIGLIP_VECTOR_SIZE or 1152
        self._external_client = http_client

    def _parse_and_validate_vector(self, data: Any) -> np.ndarray:
        """Extract and validate embedding vector from remote API response."""
        if (
            isinstance(data, dict)
            and "embeddings" in data
            and isinstance(data["embeddings"], list)
            and len(data["embeddings"]) > 0
        ):
            raw_vec = data["embeddings"][0]
        elif isinstance(data, dict) and "embedding" in data and isinstance(data["embedding"], list):
            raw_vec = data["embedding"]
        elif isinstance(data, dict) and "vector" in data and isinstance(data["vector"], list):
            raw_vec = data["vector"]
        elif isinstance(data, list):
            raw_vec = data
        else:
            raise ValueError(f"Unexpected response format from SigLIP API: {data}")

        vec = np.array(raw_vec, dtype=np.float32)

        if vec.ndim != 1 or vec.shape[0] != self.dim:
            raise ValueError(
                f"SigLIP vector dimension mismatch: expected {self.dim}, got {vec.shape}"
            )

        if not np.isfinite(vec).all():
            raise ValueError("SigLIP vector contains non-finite values (NaN/Inf)")

        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    async def encode_text(self, text: str) -> np.ndarray:
        if not self.base_url:
            raise ValueError("EMBED_BASE_URL is not configured")

        url = f"{self.base_url}/embed/text"
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "accept": "application/json",
        }
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"

        payload = {
            "text": text,
            "model": self.model,
            "normalize": True,
        }

        logger.debug(f"Encoding text with RemoteSiglipEncoder at {url}")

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
        return self._parse_and_validate_vector(resp.json())

    async def encode_image(self, image: NormalizedInputImage) -> np.ndarray:
        if not self.base_url:
            raise ValueError("EMBED_BASE_URL is not configured")

        import base64

        image_path = getattr(settings, "IMAGE_EMBED_PATH", "/embed/image")
        url = f"{self.base_url}{image_path}"
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "accept": "application/json",
        }
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"

        b64_str = base64.b64encode(image.bytes).decode("ascii")
        payload = {
            "image": f"data:{image.mime_type};base64,{b64_str}",
            "model": self.model,
            "normalize": True,
        }

        logger.debug(f"Encoding image with RemoteSiglipEncoder at {url}")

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
        return self._parse_and_validate_vector(resp.json())
