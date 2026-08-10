from openai import AsyncOpenAI

from app.core.config import settings
from app.core.exceptions import QueryUnderstandingError
from app.core.logging import logger
from app.domain.query import ParsedQuery
from app.query_understanding.mock import MockQueryUnderstandingService
from app.query_understanding.prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


class QueryUnderstandingService:
    def __init__(self, client: AsyncOpenAI | None = None):
        self.client = client or (
            AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
            if settings.OPENAI_API_KEY
            else None
        )
        self.mock_service = MockQueryUnderstandingService()

    async def parse_query(self, query_str: str) -> ParsedQuery:
        """Parse query string into structured ParsedQuery using LLM native Pydantic parse or mock fallback."""
        if not self.client or not settings.OPENAI_API_KEY:
            logger.info(
                "OPENAI_API_KEY not configured. Falling back to MockQueryUnderstandingService."
            )
            return await self.mock_service.parse_query(query_str)

        max_retries = 2
        last_error = None

        for attempt in range(max_retries + 1):
            try:
                user_prompt = USER_PROMPT_TEMPLATE.format(query=query_str)

                # Use OpenAI native Pydantic structured parsing API
                response = await self.client.beta.chat.completions.parse(
                    model=settings.OPENAI_MODEL_QUERY,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format=ParsedQuery,
                    temperature=0.0,
                    timeout=10.0,
                )

                parsed = response.choices[0].message.parsed
                if not parsed:
                    raise QueryUnderstandingError(
                        "Received empty Pydantic model from OpenAI LLM parse."
                    )

                # Ensure raw_query matches original query
                parsed.raw_query = query_str
                return parsed

            except Exception as e:  # noqa: BLE001
                logger.warning(f"Query parsing attempt {attempt + 1} failed: {e}")
                last_error = e

        logger.error(
            f"All query parsing attempts failed: {last_error}. Using fallback mock service."
        )
        return await self.mock_service.parse_query(query_str)
