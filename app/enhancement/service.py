from openai import AsyncOpenAI

from app.core.config import settings
from app.core.logging import logger
from app.domain.query import EnhancedQuery, ParsedQuery
from app.enhancement.google_images import GoogleImagesClient
from app.enhancement.mock import MockEnhancementService
from app.enhancement.oov import OOVDetector
from app.enhancement.prompts import ENHANCEMENT_SYSTEM_PROMPT, ENHANCEMENT_USER_PROMPT


class EnhancementService:
    client: AsyncOpenAI | None
    model: str

    def __init__(self, client: AsyncOpenAI | None = None):
        if client is not None:
            self.client = client
            self.model = settings.AZURE_FOUNDRY_DEPLOYMENT or settings.OPENAI_MODEL_QUERY
        elif not settings.AZURE_QUERY_ENHANCEMENT_ENABLED:
            self.client = None
            self.model = settings.AZURE_FOUNDRY_DEPLOYMENT
        elif settings.AZURE_FOUNDRY_ENDPOINT and settings.AZURE_FOUNDRY_API_KEY:
            logger.info(
                f"Initializing EnhancementService with Azure AI Foundry endpoint: {settings.AZURE_FOUNDRY_ENDPOINT}"
            )
            self.client = AsyncOpenAI(
                base_url=settings.AZURE_FOUNDRY_ENDPOINT,
                api_key=settings.AZURE_FOUNDRY_API_KEY,
                max_retries=0,
                timeout=30.0,
            )
            self.model = settings.AZURE_FOUNDRY_DEPLOYMENT
        elif settings.OPENAI_API_KEY:
            self.client = AsyncOpenAI(
                api_key=settings.OPENAI_API_KEY,
                max_retries=0,
                timeout=30.0,
            )
            self.model = settings.OPENAI_MODEL_QUERY
        else:
            self.client = None
            self.model = settings.AZURE_FOUNDRY_DEPLOYMENT

        self.mock_service = MockEnhancementService()
        self.oov_detector = OOVDetector()
        self.google_images_client = GoogleImagesClient()

    async def enhance_query(self, parsed_query: ParsedQuery) -> EnhancedQuery:
        """Enhance ParsedQuery into structured EnhancedQuery using Azure AI Foundry / OpenAI API."""
        # Detect OOV entities
        oov_entities = await self.oov_detector.detect(parsed_query)
        external_images: list[str] = []

        if oov_entities:
            for oov in oov_entities:
                imgs = await self.google_images_client.search_images(oov.name)
                external_images.extend(imgs)

        if not self.client:
            logger.info("Azure Foundry / OpenAI credentials not configured. Using MockEnhancementService.")
            enhanced = await self.mock_service.enhance_query(parsed_query)
            enhanced.external_images = external_images
            return enhanced

        attempts = 2
        for attempt in range(attempts):
            try:
                user_prompt = ENHANCEMENT_USER_PROMPT.format(
                    raw_query=parsed_query.raw_query,
                    retrieval_query=parsed_query.retrieval_query,
                    task_type=parsed_query.task_type.value,
                    entities=parsed_query.entities,
                    search_strategy=parsed_query.search_strategy.model_dump_json(),
                )

                response = await self.client.beta.chat.completions.parse(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": ENHANCEMENT_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format=EnhancedQuery,
                    reasoning_effort="minimal",
                    timeout=30.0,
                )

                parsed_enhanced = response.choices[0].message.parsed
                if not parsed_enhanced:
                    raise ValueError("Received empty response from LLM enhancement.")

                enhanced = parsed_enhanced

                # Clean & deduplicate variants while preserving order
                def _clean_queries(queries: list[str]) -> list[str]:
                    seen = set()
                    cleaned = []
                    for q in queries:
                        q_str = q.strip()
                        if q_str and q_str not in seen:
                            seen.add(q_str)
                            cleaned.append(q_str)
                    return cleaned

                enhanced.semantic_queries = _clean_queries(enhanced.semantic_queries)[:3]
                enhanced.visual_queries = _clean_queries(enhanced.visual_queries)[:3]

                # Preserve original retrieval query if missing or empty
                base_query = parsed_query.retrieval_query or parsed_query.raw_query
                if not enhanced.semantic_queries and base_query:
                    enhanced.semantic_queries = [base_query]
                if not enhanced.visual_queries and base_query:
                    enhanced.visual_queries = [base_query]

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
