from openai import AsyncOpenAI

from app.core.config import settings
from app.core.exceptions import QueryUnderstandingError
from app.core.logging import logger
from app.domain.enums import TaskType
from app.domain.query import Language, ParsedQuery, SearchStrategy
from app.query_understanding.mock import MockQueryUnderstandingService
from app.query_understanding.prompts import USER_PROMPT_TEMPLATE, get_system_prompt


class QueryUnderstandingService:
    def __init__(self, client: AsyncOpenAI | None = None):
        self.client = client
        self.provider = "azure_foundry"
        self.model = settings.AZURE_FOUNDRY_DEPLOYMENT
        if (
            self.client is None
            and settings.AZURE_FOUNDRY_ENDPOINT
            and settings.AZURE_FOUNDRY_API_KEY
        ):
            self.client = AsyncOpenAI(
                base_url=settings.AZURE_FOUNDRY_ENDPOINT,
                api_key=settings.AZURE_FOUNDRY_API_KEY,
            )
        elif self.client is None:
            self.provider = "unconfigured"
        self.mock_service = MockQueryUnderstandingService()

    @staticmethod
    def _normalize_caption_caption_query(parsed: ParsedQuery) -> None:
        """Keep the `caption.caption` query as one complete string.

        The public model retains a list for compatibility with older clients,
        but the Elasticsearch field itself is a single text value and should
        receive one complete description rather than attribute fragments.
        """
        values = [
            value.strip() for value in parsed.caption_caption_queries if value.strip()
        ]
        if not values:
            parsed.caption_caption_queries = []
            return
        parsed.caption_caption_queries = [" ".join(dict.fromkeys(values))]

    @staticmethod
    def _raw_fallback(
        query_str: str,
        task_type_override: TaskType | None,
        reason: str,
        language: Language = "vi",
    ) -> ParsedQuery:
        """Preserve retrieval availability without inventing decomposition."""
        return ParsedQuery(
            raw_query=query_str,
            language=language,
            retrieval_query=query_str,
            task_type=task_type_override or TaskType.KIS,
            search_strategy=SearchStrategy(
                visual=True, caption=True, ocr=True, asr=False, object=True
            ),
            understanding_source="raw_fallback",
            understanding_fallback_reason=reason,
        )

    async def parse_query(
        self,
        query_str: str,
        task_type_override: TaskType | None = None,
        language: Language = "vi",
    ) -> ParsedQuery:
        """Parse query string into structured ParsedQuery using LLM native Pydantic parse or mock fallback."""
        if not settings.QUERY_UNDERSTANDING_ENABLED:
            parsed = self._raw_fallback(
                query_str,
                task_type_override,
                "Query Understanding is disabled by configuration",
                language,
            )
            parsed.understanding_source = "disabled"
            return parsed
        if not self.client:
            reason = "Azure AI Foundry endpoint or API key is not configured"
            if not settings.QUERY_UNDERSTANDING_ALLOW_MOCK_FALLBACK:
                logger.warning("QU is unavailable; using raw retrieval fallback.")
                return self._raw_fallback(query_str, task_type_override, reason, language)
            if language == "en":
                return self._raw_fallback(query_str, task_type_override, reason, language)
            logger.info(
                "Azure AI Foundry is not configured. Falling back to MockQueryUnderstandingService."
            )
            parsed = await self.mock_service.parse_query(
                query_str, task_type_override=task_type_override
            )
            parsed.understanding_source = "mock"
            parsed.language = language
            parsed.understanding_fallback_reason = reason
            return parsed

        max_retries = settings.QUERY_UNDERSTANDING_MAX_RETRIES
        last_error = None

        for attempt in range(max_retries + 1):
            try:
                user_prompt = USER_PROMPT_TEMPLATE.format(query=query_str)
                request_options: dict[str, object] = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": get_system_prompt(language)},
                        {"role": "user", "content": user_prompt},
                    ],
                    "response_format": ParsedQuery,
                    "max_completion_tokens": settings.QUERY_UNDERSTANDING_MAX_COMPLETION_TOKENS,
                    "timeout": settings.QUERY_UNDERSTANDING_TIMEOUT_SECONDS,
                }
                if self.model.startswith("gpt-5"):
                    # GPT-5 reasoning models on Azure reject temperature.
                    request_options["reasoning_effort"] = (
                        settings.QUERY_UNDERSTANDING_REASONING_EFFORT
                    )
                    request_options["verbosity"] = (
                        settings.QUERY_UNDERSTANDING_VERBOSITY
                    )
                else:
                    # GPT-4.1-nano is non-reasoning and fastest when deployed.
                    request_options["temperature"] = 0

                # Use OpenAI native Pydantic structured parsing API
                response = await self.client.beta.chat.completions.parse(
                    **request_options  # type: ignore[arg-type]
                )

                parsed_response = response.choices[0].message.parsed
                if not isinstance(parsed_response, ParsedQuery):
                    raise QueryUnderstandingError(
                        "Received empty Pydantic model from OpenAI LLM parse."
                    )
                parsed = parsed_response

                # Ensure raw_query matches original query and apply task_type override if provided
                parsed.raw_query = query_str
                parsed.language = language
                parsed.caption_actions = [
                    action
                    for action in parsed.caption_actions
                    if action.casefold().strip()
                    not in {"tìm", "tìm kiếm", "ghi chữ", "có", "là"}
                ]
                self._normalize_caption_caption_query(parsed)
                parsed.understanding_source = "llm"
                parsed.understanding_model = f"{self.provider}:{self.model}"
                usage = getattr(response, "usage", None)
                if usage is not None:
                    completion_details = getattr(
                        usage, "completion_tokens_details", None
                    )
                    parsed.understanding_branch_metrics["single"] = {
                        "status": "success",
                        "model": parsed.understanding_model,
                        "input_tokens": getattr(usage, "prompt_tokens", None),
                        "output_tokens": getattr(usage, "completion_tokens", None),
                        "reasoning_tokens": getattr(
                            completion_details, "reasoning_tokens", None
                        )
                        if completion_details
                        else None,
                    }
                if task_type_override is not None:
                    parsed.task_type = task_type_override
                return parsed
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Query parsing attempt {attempt + 1} failed: {e}")
                last_error = e

        reason = f"Query Understanding failed: {last_error}"
        if not settings.QUERY_UNDERSTANDING_ALLOW_MOCK_FALLBACK:
            logger.error(f"{reason}. Using raw retrieval fallback.")
            return self._raw_fallback(query_str, task_type_override, reason, language)
        if language == "en":
            return self._raw_fallback(query_str, task_type_override, reason, language)
        logger.error(f"{reason}. Using fallback mock service.")
        parsed = await self.mock_service.parse_query(
            query_str, task_type_override=task_type_override
        )
        parsed.understanding_source = "mock"
        parsed.language = language
        parsed.understanding_fallback_reason = reason
        return parsed
