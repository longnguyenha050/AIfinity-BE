from app.domain.query import EnhancedQuery, ParsedQuery


class MockEnhancementService:
    """Mock query enhancement service using deterministic rules for testing."""

    async def enhance_query(self, parsed_query: ParsedQuery) -> EnhancedQuery:
        retrieval_q = parsed_query.retrieval_query or parsed_query.raw_query

        # Generate semantic query variants (max 3)
        semantic_queries = [
            retrieval_q,
            f"scene depicting {retrieval_q}",
            f"video clip showing {retrieval_q}",
        ][:3]

        # Generate visual query variants (max 3)
        visual_queries = [retrieval_q, f"high quality visual of {retrieval_q}"][:3]

        # Generate keywords
        tokens = [t.strip() for t in retrieval_q.split() if len(t.strip()) > 2]
        keyword_queries = list(dict.fromkeys(tokens))  # Deduplicated list

        ocr_keywords = [t for t in tokens if parsed_query.search_strategy.ocr]
        asr_keywords = [t for t in tokens if parsed_query.search_strategy.asr]
        object_keywords = [e for e in parsed_query.entities if e]

        return EnhancedQuery(
            semantic_queries=semantic_queries,
            visual_queries=visual_queries,
            keyword_queries=keyword_queries,
            ocr_keywords=ocr_keywords,
            asr_keywords=asr_keywords,
            object_keywords=object_keywords,
            external_images=[],
        )
