"""Graph construction mixin — builds the LangGraph StateGraph and compiles it."""
import logging

from backend.services.restart_intent import PLAN_REVIEW_TARGETS
from .state import WorkflowState
from langgraph.graph import StateGraph, END

logger = logging.getLogger(__name__)


class GraphMixin:
    """Mixin providing _build_graph for LangGraph workflow construction.

    Composed into SingleCellAnalysisWorkflow. Relies on self.checkpointer,
    self.graph, self.compiled_graph, and the routing/node methods from other
    mixins.
    """

    def _build_graph(self):
        """Build the LangGraph workflow with sequential execution for analysis nodes"""

        # Create graph
        self.graph = StateGraph(WorkflowState)

        # Add nodes
        self.graph.add_node("restore_entry", self._restore_entry)
        self.graph.add_node("initialize_round", self._initialize_round)
        self.graph.add_node("run_budget_gate", self._run_budget_gate)
        self.graph.add_node("mid_batch_park", self._mid_batch_park)
        self.graph.add_node("data_profiling", self._data_profiling)
        self.graph.add_node("pi_planning", self._pi_planning)
        self.graph.add_node("planning_dialogue", self._planning_dialogue)
        self.graph.add_node("user_review_gate", self._user_review_gate)
        self.graph.add_node("pathology_analysis", self._pathology_analysis)
        self.graph.add_node("bioinformatics_analysis", self._bioinformatics_analysis)
        self.graph.add_node("biochemistry_analysis", self._biochemistry_analysis)
        self.graph.add_node("literature_research", self._literature_research)
        self.graph.add_node("pi_synthesis", self._pi_synthesis)
        self.graph.add_node("wait_for_user_input", self._wait_for_user_input)
        self.graph.add_node("check_convergence", self._check_convergence)
        self.graph.add_node("generate_final_report", self._generate_final_report)
        self.graph.add_node("generate_graphic_abstract", self._generate_graphic_abstract)
        self.graph.add_node("generate_detailed_report", self._generate_detailed_report)
        self.graph.add_node("integration_synthesis", self._integration_synthesis)

        # Add edges - sequential execution (with early-stop check after init)
        # The _restore_resume_node field in workflow state can trigger
        # graph-node restore routing via "_should_continue_after_init".
        self.graph.add_conditional_edges(
            "initialize_round",
            self._should_continue_after_init,
            {
                "continue": "data_profiling",
                "stop": "generate_final_report",
                "round_gate": "wait_for_user_input",
                "route_run_budget_gate": "run_budget_gate",
                "route_mid_batch_park": "mid_batch_park",
                # Inert branch, kept on purpose -- see backend/workflow/initialize.py:262-277.
                **{f"route_{n}": n for n in [
                    "initialize_round", "data_profiling", "pi_planning",
                    "planning_dialogue",
                    "user_review_gate", "pathology_analysis", "bioinformatics_analysis",
                    "biochemistry_analysis", "literature_research", "pi_synthesis",
                    "wait_for_user_input", "check_convergence",
                    "generate_final_report", "generate_graphic_abstract",
                    "generate_detailed_report", "integration_synthesis",
                    "run_budget_gate", "mid_batch_park",
                ]},
            }
        )

        self.graph.add_conditional_edges(
            "run_budget_gate",
            self._after_run_budget_gate,
            {
                "initialize_round": "initialize_round",
                "bioinformatics_analysis": "bioinformatics_analysis",
                "planning_dialogue": "planning_dialogue",
                "integration_synthesis": "integration_synthesis",
                "generate_final_report": "generate_final_report",
            },
        )

        # Replicate counts are measured before anything plans against them:
        # build_experimental_design_summary is what pi_planning reads, and a
        # declared count in that string is what produced an unsatisfiable
        # acceptance condition in a plan step. The node is a pass-through
        # after round 1.
        self.graph.add_edge("data_profiling", "pi_planning")

        # pi_planning → agent pipeline, unless PI selected 0 integration directions
        # (in which case final_report_requested is set and we short-circuit to report)
        self.graph.add_conditional_edges(
            "pi_planning",
            self._after_pi_planning,
            {
                "continue": "biochemistry_analysis",
                "finalize": "generate_final_report",
            }
        )
        self.graph.add_conditional_edges(
            "planning_dialogue",
            self._after_planning_dialogue,
            {
                "review": "user_review_gate",
                "dispatch": "bioinformatics_analysis",
                # A missing Round 1 evidence item parks at the durable input
                # boundary; it does not spend a planner/model call.
                "wait_input": "wait_for_user_input",
                "report": "generate_final_report",
                "failed": END,
            },
        )

        self.graph.add_conditional_edges(
            "user_review_gate",
            self._after_review,
            {
                **PLAN_REVIEW_TARGETS,
                # A missing Round 1 evidence item is a real-input gate, not a
                # model retry. The wait node is the existing durable parking
                # boundary; no planner request is scheduled from here.
                "wait_input": "wait_for_user_input",
                "failed": END,
            }
        )

        # Sequential analysis: biochemistry -> pathology, then planning or direct to bioinformatics
        self.graph.add_edge("biochemistry_analysis", "pathology_analysis")
        self.graph.add_conditional_edges(
            "pathology_analysis",
            self._should_plan,
            {
                "do_planning": "planning_dialogue",
                "skip_planning": "bioinformatics_analysis",
            }
        )

        # After bioinformatics, may go to planning_dialogue for stage2 or revision
        self.graph.add_conditional_edges(
            "bioinformatics_analysis",
            self._after_bioinformatics,
            {
                "continue_to_synthesis": "literature_research",
                "stage2_planning": "planning_dialogue",
                "plan_revision": "planning_dialogue",
                "mid_batch_park": "mid_batch_park",
                "run_budget_gate": "run_budget_gate",
                # Early returns that exhausted the shared revision budget are
                # terminal, never a success summary.
                "failed": END,
            }
        )

        self.graph.add_conditional_edges(
            "mid_batch_park",
            self._after_run_budget_gate,
            {
                "initialize_round": "initialize_round",
                "bioinformatics_analysis": "bioinformatics_analysis",
                "planning_dialogue": "planning_dialogue",
                "integration_synthesis": "integration_synthesis",
                "generate_final_report": "generate_final_report",
            },
        )
        self.graph.add_edge("literature_research", "pi_synthesis")

        # After synthesis, wait for user input (blocks until frontend signals continue)
        self.graph.add_edge("pi_synthesis", "wait_for_user_input")

        # After user input wait, check if we should continue
        self.graph.add_conditional_edges(
            "wait_for_user_input",
            self._after_input_wait,
            {
                "continue": "check_convergence",
                "resume_stage2": "planning_dialogue",
                "resume_planning": "planning_dialogue",
                "stop": "generate_final_report"
            }
        )

        self.graph.add_conditional_edges(
            "check_convergence",
            self._check_convergence_condition,
            {
                "continue": "initialize_round",
                "integrate": "integration_synthesis",
                "stop": "generate_final_report"
            }
        )

        self.graph.add_conditional_edges(
            "integration_synthesis",
            self._after_integration,
            {
                "gate": "wait_for_user_input",
                "budget_gate": "run_budget_gate",
                "stop": "generate_final_report",
            }
        )

        # Final report flow: summary -> graphic abstract -> detailed report -> END.
        # Scientific coverage observations are reviewed by the PI and never
        # terminate this host-controlled path.
        self.graph.add_edge("generate_final_report", "generate_graphic_abstract")
        self.graph.add_edge("generate_graphic_abstract", "generate_detailed_report")
        self.graph.add_edge("generate_detailed_report", END)

        # Entry point — restore_entry routes based on intent
        self.graph.set_entry_point("restore_entry")
        self.graph.add_conditional_edges(
            "restore_entry",
            self._route_from_restore_entry,
            {
                **{f"route_{n}": n for n in [
                    "initialize_round", "data_profiling", "pi_planning",
                    "planning_dialogue",
                    "user_review_gate", "pathology_analysis", "bioinformatics_analysis",
                    "biochemistry_analysis", "literature_research", "pi_synthesis",
                    "wait_for_user_input", "check_convergence",
                    "generate_final_report", "generate_graphic_abstract",
                    "generate_detailed_report", "integration_synthesis",
                    "run_budget_gate", "mid_batch_park",
                ]},
                "hold": END,
            },
        )

        # Drift guard: the graph must register exactly the authoritative set.
        from backend.constants import WORKFLOW_GRAPH_NODES
        _registered = set(self.graph.nodes.keys())
        assert _registered == set(WORKFLOW_GRAPH_NODES), (
            f"Graph node drift: registered-only={_registered - set(WORKFLOW_GRAPH_NODES)}, "
            f"registry-only={set(WORKFLOW_GRAPH_NODES) - _registered}"
        )

        # Compile
        self.compiled_graph = self.graph.compile(checkpointer=self.checkpointer)
