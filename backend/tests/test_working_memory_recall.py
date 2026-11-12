"""Read-only recall across all retained record kinds."""
import pytest
from backend.models.schemas import (
    AnalysisState, AnalysisStep, CodeExecution, HandoffItem, HandoffRecord,
    KernelWriteEvent, MethodDecision, ObjectLineage, PublicationFigure,
    ScoreDefinition,
)
from backend.services.working_memory.recall import recall_text


def _state():
    state = AnalysisState(id="recall", user_id="u")
    receipt = CodeExecution(id="exec-1", code="print('secret')", output="output-tail")
    state.code_history.append(receipt)
    state.analysis_log.append(AnalysisStep(
        step_number=1, step_type="report_findings", round_number=1,
        finding_records=[{
            "id": "find-1", "text": "finding text", "evidence_status": "verified",
            "evidence_execution_ids": ["exec-1"],
        }],
    ))
    state.method_decisions.append(MethodDecision(
        id="method-1", method="leiden", rationale="rationale",
        execution_id="exec-1", claim_level="descriptive",
    ))
    from backend.models.schemas import ScoreDefinitionArtifactRef
    state.score_definitions.append(ScoreDefinition(
        id="score-1", score_name="score", method="score_genes",
        description="description", n_genes=10, n_genes_matched=8,
        parameters={"center": True}, gene_list=["A", "B"],
        gene_list_source="panel", definition_artifacts=[
            ScoreDefinitionArtifactRef(role="gene_set_membership", table_id="table-1"),
        ],
    ))
    state.publication_figures.append(PublicationFigure(
        id="fig-1", name="figure", description="description", figure_type="umap",
        png_path="/tmp/x.png", pdf_path="/tmp/x.pdf",
        png_base64="BASE64SECRET",
    ))
    state.analysis_journal.objects["adata"] = ObjectLineage(
        events=[KernelWriteEvent(
            execution_id="exec-1", object_name="adata",
            changes=["obs['sample'] value changed"], targets=["adata:obs:sample"],
        )],
        latest_execution_id="exec-1",
    )
    state.analysis_journal.handoffs.append(HandoffRecord(
        id="handoff-1", run_key="handoff_1", run_kind="ordinary",
        items=[HandoffItem(kind="done", text="done thing", execution_ids=["exec-1"])],
    ))
    return state


def test_tool_is_registered_in_every_executor_surface():
    from backend.agents.bioinformatics.tool_schemas import (
        FIGURE_FOLLOWUP_TOOL_NAMES, KNOWN_TOOL_NAMES, TOOLS,
    )
    assert "recall_prior_work" in KNOWN_TOOL_NAMES
    assert "recall_prior_work" in FIGURE_FOLLOWUP_TOOL_NAMES
    assert any(
        tool["function"]["name"] == "recall_prior_work" for tool in TOOLS
    )


def test_all_kinds_use_retained_records_and_bound_figures():
    state = _state()
    receipt = recall_text(state, kind="receipt", identifier="exec-1")
    assert "print('secret')" in receipt and "output-tail" in receipt
    assert "find-1" in recall_text(state, kind="finding", identifier="find-1")
    assert "leiden" in recall_text(state, kind="method_decision", identifier="method-1")
    score = recall_text(state, kind="score", identifier="score-1")
    assert "score_genes" in score and "center" in score and "table-1" in score
    figure = recall_text(state, kind="figure", identifier="fig-1")
    assert "BASE64SECRET" not in figure and "umap" in figure
    journal = recall_text(state, kind="journal", identifier="handoff-1")
    assert "done thing" in journal
    assert "exec-1" in recall_text(state, kind="journal", identifier="exec-1")


def test_query_and_no_match_and_read_only():
    state = _state()
    before = state.model_dump(mode="json")
    assert "finding text" in recall_text(state, kind="finding", query="FINDING")
    assert "no method_decision record" in recall_text(
        state, kind="method_decision", identifier="missing",
    )
    assert "unsupported kind" in recall_text(state, kind="bogus", identifier="x")
    assert "requires id or query" in recall_text(state, kind="receipt")
    assert state.model_dump(mode="json") == before


def test_more_than_64_findings_keep_oldest_recallable():
    state = AnalysisState(user_id="u")
    for index in range(100):
        state.analysis_log.append(AnalysisStep(
            step_number=index + 1, step_type="report_findings",
            round_number=1 + index // 10,
            finding_records=[{
                "id": f"finding-{index}", "text": f"retained {index}",
                "evidence_status": "unverified",
            }],
        ))
    assert "retained 0" in recall_text(state, kind="finding", identifier="finding-0")
    from backend.services.working_memory.context import collect_prior_findings
    assert len(collect_prior_findings(state)) == 100


@pytest.mark.asyncio
async def test_recall_dispatch_handler_reads_state_and_appends_tool_reply():
    from types import SimpleNamespace
    from backend.agents.bioinformatics.executor_recall import handle_recall_prior_work
    from backend.agents.bioinformatics.executor_dispatch import ToolAction

    state = _state()
    context = SimpleNamespace(
        state=state, messages=[], agent=SimpleNamespace(code_history=[]),
    )
    call = SimpleNamespace(
        id="tool-call", arguments={"kind": "finding", "id": "find-1"},
    )
    assert await handle_recall_prior_work(context, call) is ToolAction.CONTINUE
    assert context.messages[0]["tool_call_id"] == "tool-call"
    assert "finding text" in context.messages[0]["content"]
