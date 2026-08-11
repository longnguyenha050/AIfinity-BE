from app.domain.query import EnhancedQuery, ParsedQuery
from app.domain.result import KISCandidate, KISResult
from app.domain.retrieval import SearchInput
from app.fusion.dedup import dedup_candidates
from app.fusion.rrf import RRFFusion
from app.reranking.gpt54mini import GPT54MiniReranker
from app.reranking.router import should_use_vlm
from app.retrieval.registry import ParallelRetrievalRunner


class KISWorkflow:
    def __init__(self):
        self.runner = ParallelRetrievalRunner()
        self.fusion = RRFFusion()
        self.reranker = GPT54MiniReranker()

    async def execute(
        self, parsed: ParsedQuery, enhanced: EnhancedQuery, top_k: int = 100
    ) -> KISResult:
        search_input = SearchInput(
            retrieval_query=parsed.retrieval_query or parsed.raw_query,
            visual_queries=enhanced.visual_queries,
            keywords=enhanced.keyword_queries,
        )

        trace = await self.runner.execute_retrieval(
            parsed.search_strategy, search_input, top_k=top_k
        )
        fused = self.fusion.fuse(trace, top_k=50)
        deduped = dedup_candidates(fused, frame_threshold=25, max_per_video=3)

        if should_use_vlm(parsed, deduped):
            reranked = await self.reranker.rerank(parsed.raw_query, deduped, top_k=10)
            final_cands = []
            for r in reranked:
                cand = r.fused_candidate.candidate
                final_cands.append(
                    KISCandidate(
                        video_id=cand.video_id,
                        frame_id=cand.frame_id,
                        score=r.final_score,
                        timestamp=cand.timestamp if cand.timestamp is not None else cand.metadata.get("pts_time"),
                        watch_url=cand.metadata.get("watch_url"),
                        keyframe_index=cand.metadata.get("keyframe_index"),
                    )
                )
        else:
            final_cands = []
            for c in deduped:
                cand = c.candidate
                final_cands.append(
                    KISCandidate(
                        video_id=cand.video_id,
                        frame_id=cand.frame_id,
                        score=c.fused_score,
                        timestamp=cand.timestamp if cand.timestamp is not None else cand.metadata.get("pts_time"),
                        watch_url=cand.metadata.get("watch_url"),
                        keyframe_index=cand.metadata.get("keyframe_index"),
                    )
                )

        return KISResult(results=final_cands)
