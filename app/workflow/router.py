from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextvars import ContextVar

import httpx
from openai import AsyncOpenAI

from app.domain.enums import TaskType
from app.domain.query import ParsedQuery
from app.domain.result import KISResult, QAResult, TRAKEResult
from app.retrieval.es_index import ElasticsearchIndex
from app.retrieval.registry import RetrievalTrace
from app.retrieval.visual.qdrant_index import QdrantIndex
from app.workflow.kis import KISWorkflow
from app.workflow.qa import QAWorkflow
from app.workflow.trake import TRAKEWorkflow

WorkflowResult = KISResult | QAResult | TRAKEResult
WorkflowStageCallback = Callable[[str], Awaitable[None]]


class WorkflowRouter:
    """Deterministic task router dispatching to KIS, QA, or TRAKE workflow solvers."""

    def __init__(
        self,
        es_index: ElasticsearchIndex | None = None,
        qdrant_index: QdrantIndex | None = None,
        openai_client: AsyncOpenAI | None = None,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.kis_wf = KISWorkflow(
            es_index=es_index,
            qdrant_index=qdrant_index,
            openai_client=openai_client,
            http_client=http_client,
        )
        self.qa_wf = QAWorkflow(
            es_index=es_index,
            qdrant_index=qdrant_index,
            openai_client=openai_client,
            http_client=http_client,
        )
        self.trake_wf = TRAKEWorkflow(
            es_index=es_index,
            qdrant_index=qdrant_index,
            openai_client=openai_client,
            http_client=http_client,
        )
        self._last_trace: ContextVar[RetrievalTrace | None] = ContextVar(
            "workflow_last_trace", default=None
        )

    @property
    def last_trace(self) -> RetrievalTrace | None:
        """Trace for the current async request, never another concurrent request."""
        return self._last_trace.get()

    async def execute_workflow(
        self,
        parsed: ParsedQuery,
        retrieval_top_k: int = 50,
        fusion_top_k: int = 50,
        rerank_top_k: int = 20,
        qa_top_k: int = 3,
        engine_top_ks: dict[str, int] | None = None,
        top_k: int | None = None,
        on_stage: WorkflowStageCallback | None = None,
    ) -> WorkflowResult:
        eff_retrieval = retrieval_top_k or top_k or 50
        eff_fusion = min(eff_retrieval, fusion_top_k or 50)
        eff_rerank = min(eff_fusion, rerank_top_k or 20)
        eff_qa = min(eff_rerank, qa_top_k or 3)

        if parsed.task_type == TaskType.QA:
            qa_result = await self.qa_wf.execute(
                parsed,
                retrieval_top_k=eff_retrieval,
                fusion_top_k=eff_fusion,
                rerank_top_k=eff_rerank,
                qa_top_k=eff_qa,
                engine_top_ks=engine_top_ks,
                on_stage=on_stage,
            )
            self._last_trace.set(self.qa_wf.last_trace)
            return qa_result
        elif parsed.task_type == TaskType.TRAKE:
            trake_result = await self.trake_wf.execute(
                parsed,
                retrieval_top_k=eff_retrieval,
                fusion_top_k=eff_fusion,
                engine_top_ks=engine_top_ks,
                on_stage=on_stage,
            )
            self._last_trace.set(self.trake_wf.last_trace)
            return trake_result
        else:
            kis_result = await self.kis_wf.execute(
                parsed,
                retrieval_top_k=eff_retrieval,
                fusion_top_k=eff_fusion,
                rerank_top_k=eff_rerank,
                engine_top_ks=engine_top_ks,
                on_stage=on_stage,
            )
            self._last_trace.set(self.kis_wf.last_trace)
            return kis_result
