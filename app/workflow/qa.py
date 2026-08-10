from app.domain.query import EnhancedQuery, ParsedQuery
from app.domain.result import QAResult
from app.domain.retrieval import SearchInput
from app.fusion.dedup import dedup_candidates
from app.fusion.rrf import RRFFusion
from app.qa.service import QAService
from app.reranking.gpt54mini import GPT54MiniReranker
from app.retrieval.registry import ParallelRetrievalRunner


class QAWorkflow:
    def __init__(self):
        self.runner = ParallelRetrievalRunner()
        self.fusion = RRFFusion()
        self.reranker = GPT54MiniReranker()
        self.qa_service = QAService()

    async def execute(self, parsed: ParsedQuery, enhanced: EnhancedQuery) -> QAResult:
        search_input = SearchInput(
            retrieval_query=parsed.retrieval_query or parsed.raw_query,
            visual_queries=enhanced.visual_queries,
            keywords=enhanced.keyword_queries,
        )

        trace = await self.runner.execute_retrieval(
            parsed.search_strategy, search_input, top_k=50
        )
        fused = self.fusion.fuse(trace, top_k=30)
        deduped = dedup_candidates(fused, frame_threshold=25, max_per_video=3)

        reranked = await self.reranker.rerank(parsed.raw_query, deduped, top_k=10)

        question_str = parsed.question or parsed.raw_query
        return await self.qa_service.answer_question(question_str, reranked[:3])
