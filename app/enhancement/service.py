from openai import AsyncOpenAI

from app.core.config import settings
from app.core.logging import logger
from app.domain.query import EnhancedQuery, ParsedQuery
from app.enhancement.google_images import GoogleImagesClient
from app.enhancement.mock import MockEnhancementService
from app.enhancement.oov import OOVDetector
from app.enhancement.prompts import ENHANCEMENT_SYSTEM_PROMPT, ENHANCEMENT_USER_PROMPT


class EnhancementService:
    def __init__(self, client: AsyncOpenAI | None = None):
        self.client = client or (
            AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
            if settings.OPENAI_API_KEY
            else None
        )
        self.mock_service = MockEnhancementService()
        self.oov_detector = OOVDetector()
        self.google_images_client = GoogleImagesClient()

    async def enhance_query(self, parsed_query: ParsedQuery) -> EnhancedQuery:
        """Enhance ParsedQuery into structured EnhancedQuery using OpenAI Native Pydantic Parse API."""
        # Detect OOV entities
        oov_entities = await self.oov_detector.detect(parsed_query)
        external_images: list[str] = []

        if oov_entities:
            for oov in oov_entities:
                imgs = await self.google_images_client.search_images(oov.name)
                external_images.extend(imgs)

        if not self.client or not settings.OPENAI_API_KEY:
            logger.info("OPENAI_API_KEY not set. Using MockEnhancementService.")
            enhanced = await self.mock_service.enhance_query(parsed_query)
            enhanced.external_images = external_images
            return enhanced

        max_retries = 2
        for attempt in range(max_retries + 1):
            try:
                user_prompt = ENHANCEMENT_USER_PROMPT.format(
                    raw_query=parsed_query.raw_query,
                    retrieval_query=parsed_query.retrieval_query,
                    task_type=parsed_query.task_type.value,
                    entities=parsed_query.entities,
                    search_strategy=parsed_query.search_strategy.model_dump_json(),
                )

                response = await self.client.beta.chat.completions.parse(
                    model=settings.OPENAI_MODEL_QUERY,
                    messages=[
                        {"role": "system", "content": ENHANCEMENT_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format=EnhancedQuery,
                    temperature=0.0,
                    timeout=10.0,
                )

                parsed_enhanced = response.choices[0].message.parsed
                if not parsed_enhanced:
                    raise ValueError("Received empty response from LLM enhancement.")

                enhanced = parsed_enhanced

                # Enforce MAX 3 variants rule
                enhanced.semantic_queries = enhanced.semantic_queries[:3]
                enhanced.visual_queries = enhanced.visual_queries[:3]

                # Always preserve original retrieval query as first variant if missing
                if (
                    parsed_query.retrieval_query
                    and parsed_query.retrieval_query not in enhanced.semantic_queries
                ):
                    enhanced.semantic_queries.insert(0, parsed_query.retrieval_query)
                    enhanced.semantic_queries = enhanced.semantic_queries[:3]

                enhanced.external_images = external_images
                return enhanced

            except Exception as e:  # noqa: BLE001
                logger.warning(f"Query enhancement attempt {attempt + 1} failed: {e}")

        logger.error(
            "All LLM enhancement attempts failed. Falling back to MockEnhancementService."
        )
        enhanced = await self.mock_service.enhance_query(parsed_query)
        enhanced.external_images = external_images
        return enhanced
