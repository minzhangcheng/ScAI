"""Planning workflow facade retaining graph-facing mixin methods."""
import sys
from .planning_parts import pi as planning_pi
from .planning_parts import shared as _shared
from .planning_parts import text_dialogue as planning_text_dialogue
from .planning_parts import text_review as planning_text_review
globals().update(
    {name: value for name, value in vars(_shared).items() if not name.startswith("__")}
)

class PlanningMixin:
    """Mixin providing planning-dialogue methods. Composed into SingleCellAnalysisWorkflow."""
    @with_retry("pi_planning")
    async def _pi_planning(self, state: WorkflowState) -> WorkflowState:
        planning_pi.bind_facade(sys.modules[__name__])
        return await planning_pi.run_pi_planning(self, state)
    
    async def _planning_dialogue(self, state: WorkflowState) -> WorkflowState:
        planning_text_dialogue.bind_facade(sys.modules[__name__])
        return await planning_text_dialogue.run_text_planning_dialogue(self, state)

    async def _user_review_gate(self, state: WorkflowState) -> WorkflowState:
        planning_text_review.bind_facade(sys.modules[__name__])
        return await planning_text_review.run_text_review_gate(self, state)
