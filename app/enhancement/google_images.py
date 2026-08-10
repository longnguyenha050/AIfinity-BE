from app.core.config import settings
from app.core.logging import logger


class GoogleImagesClient:
    """Client for external Google Image Search when OOV entity requires visual reference."""

    def __init__(self):
        self.enabled = settings.GOOGLE_IMAGE_SEARCH_ENABLED

    async def search_images(self, query_str: str, top_k: int = 3) -> list[str]:
        if not self.enabled:
            logger.info("Google Image Search is disabled in settings.")
            return []

        logger.info(
            f"Fetching Google Image Search results for OOV entity: '{query_str}'"
        )
        # Return deterministic mock image URLs for testing when enabled
        return [
            f"https://external-search.local/images/{query_str}_ref_{i}.jpg"
            for i in range(1, top_k + 1)
        ]
