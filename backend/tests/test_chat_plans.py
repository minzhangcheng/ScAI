"""Chat delegations own a checklist plan document (``chat-NNN``)."""

import pytest

from backend.models.schemas import AnalysisState
from backend.services import chat_plans, plan_book


@pytest.mark.parametrize("plan,expected_titles", [
    ("- Score programs\n- Plot UMAP", ["Score programs", "Plot UMAP"]),
    (["Score programs", "", "Plot UMAP"], ["Score programs", "Plot UMAP"]),
    ("## Steps\n1. Score programs\n2. Plot UMAP", ["Score programs", "Plot UMAP"]),
    ("Score the programs then plot", ["Score the programs then plot"]),
    ("", ["Answer the Chat request: Compare programs"]),
    (None, ["Answer the Chat request: Compare programs"]),
    ({"steps": 1}, ["Answer the Chat request: Compare programs"]),
])
def test_chat_plan_markdown_shapes(plan, expected_titles):
    markdown = chat_plans.chat_plan_markdown(plan, request="Compare programs")
    steps = plan_book.parse_steps(plan_book.normalize_plan_markdown(markdown))
    assert [s.title for s in steps] == expected_titles
    assert [s.number for s in steps] == list(range(1, len(expected_titles) + 1))
    assert markdown.startswith("# Chat analysis\n")
    assert "Request: Compare programs" in markdown


def test_open_chat_plan_keeps_workflow_plan_active():
    state = AnalysisState(id="s", user_id="u", current_round=2, restore_branch_id="branch-b")
    workflow = plan_book.create_plan_doc(state, round_number=2, stage="stage2",
                                         markdown="# W\n\n## Steps\n1. QC")
    plan_book.approve(workflow, by=["pi", "user"])
    first = chat_plans.open_chat_plan(state, chat_plans.chat_plan_markdown("- A", request="q"))
    second = chat_plans.open_chat_plan(state, chat_plans.chat_plan_markdown("- B", request="q"))
    assert state.active_plan_key == workflow.key
    assert (first.key, second.key) == ("chat-001", "chat-002")
    assert first.stage == "chat" and first.round_number == 2
    assert first.lineage_id == "branch-b"
    assert first.status == "approved" and first.approved_by == ["pi"]


def test_open_chat_plan_rejects_stepless_markdown():
    with pytest.raises(plan_book.PlanBookError):
        chat_plans.open_chat_plan(AnalysisState(id="s", user_id="u"), "# Chat analysis\n\nNo list")


@pytest.mark.parametrize("drop_steps,expected,reason", [
    ((), [(1, "A", True), (2, "B", False), (3, "C", False),
          (4, "PI correction: Recompute C with raw counts", False)], "PI correction"),
    ([1, 2, 9, True, "3"], [(1, "A", True), (2, "C", False),
          (3, "PI correction: Recompute C with raw counts", False)],
     "PI correction; dropped steps: 2. B"),
])
def test_add_correction_step_drops_unneeded_pending_steps(drop_steps, expected, reason):
    state = AnalysisState(id="s", user_id="u")
    doc = chat_plans.open_chat_plan(state, chat_plans.chat_plan_markdown("- A\n- B\n- C", request="q"))
    plan_book.tick(doc, 1, "done", "A ok")
    frozen = plan_book.parse_steps(doc.markdown)[0].lines
    revision = chat_plans.add_correction_step(doc, "Recompute C\nwith raw counts", drop_steps=drop_steps)
    steps = plan_book.parse_steps(doc.markdown)
    assert steps[0].lines == frozen
    assert [(s.number, s.title, s.checked) for s in steps] == expected
    assert revision.reason == reason and reason in doc.markdown
    assert (revision.proposed_by, revision.decided_by, revision.decision) == ("pi", "pi", "accepted")


@pytest.mark.parametrize("ticked", [False, True])
def test_orphan_sweep_keeps_a_done_step(ticked):
    state = AnalysisState(id="s", user_id="u")
    doc = chat_plans.open_chat_plan(
        state, chat_plans.chat_plan_markdown("- A\n- B", request="q")
    )
    if ticked:
        plan_book.tick(doc, 1, "done", "ok")

    closed = plan_book.finish_orphan_side_plans(state)

    assert [item.key for item in closed] == [doc.key]
    assert doc.status == "finished"
    steps = plan_book.parse_steps(doc.markdown)
    assert steps[0].checked is ticked
    assert steps[1].checked is False
    assert "Not run" in "".join(steps[1].lines)
    if ticked:
        assert "Done" in "".join(steps[0].lines)
