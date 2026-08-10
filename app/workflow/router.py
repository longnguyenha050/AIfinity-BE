from app.domain.enums import TaskType
from app.domain.query import EnhancedQuery, ParsedQuery
from app.domain.result import KISResult, QAResult, TRAKEResult
from app.workflow.kis import KISWorkflow
from app.workflow.qa import QAWorkflow
from app.workflow.trake import TRAKEWorkflow

WorkflowResult = KISResult | QAResult | TRAKEResult


class WorkflowRouter:
    """Deterministic task router dispatching to KIS, QA, or TRAKE workflow solvers."""

    def __init__(self):
        self.kis_wf = KISWorkflow()
        self.qa_wf = QAWorkflow()
        self.trake_wf = TRAKEWorkflow()

    async def execute_workflow(
        self, parsed: ParsedQuery, enhanced: EnhancedQuery
    ) -> WorkflowResult:
        if parsed.task_type == TaskType.QA:
            return await self.qa_wf.execute(parsed, enhanced)
        elif parsed.task_type == TaskType.TRAKE:
            return await self.trake_wf.execute(parsed, enhanced)
        else:
            return await self.kis_wf.execute(parsed, enhanced)
