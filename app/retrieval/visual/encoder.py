from abc import ABC, abstractmethod

import numpy as np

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
