from app.domain.query import EnhancedQuery, ParsedQuery
from app.domain.result import TRAKEResult
from app.domain.retrieval import SearchInput
from app.fusion.rrf import RRFFusion
from app.retrieval.registry import ParallelRetrievalRunner
from app.trake.service import TRAKEService


class TRAKEWorkflow:
    def __init__(self):
        self.runner = ParallelRetrievalRunner()
        self.fusion = RRFFusion()
        self.trake_service = TRAKEService(runner=self.runner)

    async def execute(
        self, parsed: ParsedQuery, enhanced: EnhancedQuery
    ) -> TRAKEResult:
        search_input = SearchInput(
            retrieval_query=parsed.retrieval_query or parsed.raw_query,
            visual_queries=enhanced.visual_queries,
            keywords=enhanced.keyword_queries,
        )

        trace = await self.runner.execute_retrieval(
            parsed.search_strategy, search_input, top_k=50
        )
        fused = self.fusion.fuse(trace, top_k=30)

        return await self.trake_service.solve_trake(parsed, fused)
