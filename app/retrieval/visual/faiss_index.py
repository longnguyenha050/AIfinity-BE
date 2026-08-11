import json
import os
from typing import Any

import numpy as np

from app.core.config import settings
from app.core.logging import logger

try:
    import faiss  # type: ignore[import-not-found]

    FAISS_AVAILABLE = True
except ImportError:
    faiss = None
    FAISS_AVAILABLE = False


class FAISSIndex:
    """[DEPRECATED] FAISS vector index manager mapping embeddings to keyframe metadata.
    
    Note: Runtime visual search uses QdrantIndex. This class is retained for backward compatibility.
    """
    def __init__(
        self,
        index_path: str = settings.VISUAL_INDEX_PATH,
        metadata_path: str = settings.VISUAL_METADATA_PATH,
    ):
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.index: Any = None
        self.metadata: list[dict[str, Any]] = []
        self._loaded = False

    def load(self) -> bool:
        """Load FAISS index and metadata files if available."""
        if not FAISS_AVAILABLE:
            logger.info("FAISS library is not installed. VisualEngine will fallback.")
            return False

        if not os.path.exists(self.index_path) or not os.path.exists(
            self.metadata_path
        ):
            logger.info(
                f"FAISS index or metadata file not found at '{self.index_path}'. VisualEngine will fallback."
            )
            return False

        try:
            self.index = faiss.read_index(self.index_path)
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            self._loaded = True
            logger.info(
                f"Successfully loaded FAISS index with {self.index.ntotal} vectors."
            )
            return True
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to load FAISS index: {e}")
            return False

    def search(
        self, query_vector: np.ndarray, top_k: int = 100
    ) -> list[dict[str, Any]]:
        """Search top-K nearest neighbors for given query vector."""
        if not self._loaded or self.index is None or not FAISS_AVAILABLE:
            return []

        # Ensure vector shape is (1, dim) and float32
        vec = np.ascontiguousarray(query_vector.reshape(1, -1).astype(np.float32))

        # FAISS search
        distances, indices = self.index.search(vec, top_k)

        results = []
        for rank_idx, (score, vec_id) in enumerate(
            zip(distances[0], indices[0]), start=1
        ):
            if vec_id < 0 or vec_id >= len(self.metadata):
                continue
            meta = dict(self.metadata[vec_id])
            meta["score"] = float(score)
            meta["rank"] = rank_idx
            results.append(meta)

        return results
