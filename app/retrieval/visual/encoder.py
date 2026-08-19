from abc import ABC, abstractmethod
import hashlib

import httpx
import numpy as np

from app.core.config import settings
from app.core.logging import logger


class VisionTextEncoder(ABC):
    """Abstract vision-text embedding model interface (CLIP, SigLIP2, BEiT3, PE)."""

    @abstractmethod
    async def encode_text(self, text: str) -> np.ndarray:
        """Encode text query into normalized embedding vector."""

    @abstractmethod
    async def encode_image(self, image_path: str) -> np.ndarray:
        """Encode image into normalized embedding vector."""


class ClipEncoder(VisionTextEncoder):
    """CLIP ViT-B/32 encoder implementation (with mock fallback for CPU/dev)."""

    embedding_mode: str = "clip"

    def __init__(self, model_name: str = "ViT-B/32"):
        self.model_name = model_name
        self.dim = 512
    async def encode_text(self, text: str) -> np.ndarray:
        logger.debug(
            f"Encoding text query with ClipEncoder({self.model_name}): '{text}'"
        )
        # Generate deterministic normalized float32 vector for text
        rng = np.random.RandomState(abs(hash(text)) % (2**32))
        vec = rng.randn(self.dim).astype(np.float32)
        norm = np.linalg.norm(vec)
        return (vec / norm) if norm > 0 else vec

    async def encode_image(self, image_path: str) -> np.ndarray:
        logger.debug(
            f"Encoding image with ClipEncoder({self.model_name}): '{image_path}'"
        )
        rng = np.random.RandomState(abs(hash(image_path)) % (2**32))
        vec = rng.randn(self.dim).astype(np.float32)
        norm = np.linalg.norm(vec)
        return (vec / norm) if norm > 0 else vec


class FakeSiglipEncoder(VisionTextEncoder):
    """Deterministic development encoder compatible with SigLIP2 dimensions.

    Its output is only for exercising Qdrant retrieval and enrichment flows; it
    is not semantically compatible with vectors indexed by the real model.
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

    async def encode_image(self, image_path: str) -> np.ndarray:
        rng = np.random.RandomState(self._seed(f"image:{image_path}"))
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
        self.base_url = (base_url or settings.EMBED_BASE_URL or "").rstrip("/")
        self.api_token = api_token or settings.SIGLIP_EMBED_API_TOKEN or ""
        self.model = model or settings.SIGLIP_EMBED_MODEL or "siglip"
        self.dim = dim or settings.SIGLIP_VECTOR_SIZE or 1152
        self._external_client = http_client

    async def encode_text(self, text: str) -> np.ndarray:
        if not self.base_url:
            raise ValueError("EMBED_BASE_URL is not configured")

        url = f"{self.base_url}/embed/text"
        headers = {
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
                url, headers=headers, json=payload, timeout=settings.EMBED_REQUEST_TIMEOUT_SECONDS
            )
        else:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    url, headers=headers, json=payload, timeout=settings.EMBED_REQUEST_TIMEOUT_SECONDS
                )

        resp.raise_for_status()
        data = resp.json()

        if "embeddings" in data and isinstance(data["embeddings"], list) and len(data["embeddings"]) > 0:
            raw_vec = data["embeddings"][0]
        elif "embedding" in data and isinstance(data["embedding"], list):
            raw_vec = data["embedding"]
        elif "vector" in data and isinstance(data["vector"], list):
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

        return vec

    async def encode_image(self, image_path: str) -> np.ndarray:
        raise NotImplementedError("Image encoding is not supported for RemoteSiglipEncoder.")
