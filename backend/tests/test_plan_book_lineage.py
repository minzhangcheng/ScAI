"""Plan visibility across restored snapshot lineages (0.69.22, D9)."""
from datetime import datetime

from backend.models.schemas import AnalysisState, PlanDoc
from backend.services import plan_book as pb

T0 = datetime(2026, 12, 11, 10, 40)
T1 = datetime(2026, 12, 11, 10, 52)
T2 = datetime(2026, 12, 11, 11, 15)


def _doc(
    state,
    key,
    *,
    lineage="main",
    status="finished",
    stage="stage1",
    at=T0,
):
    doc = PlanDoc(
        key=key,
        round_number=1,
        stage=stage,
        lineage_id=lineage,
        status=status,
        markdown=f"# {key}\n\n## Steps\n- [ ] 1. Step for {key}\n",
        created_at=at,
    )
    state.plan_docs.append(doc)
    return doc


def test_branch_sees_finished_ancestor_plans():
    state = AnalysisState(user_id="u")
    _doc(state, "r01-stage1", at=T0)
    _doc(state, "r01-stage2", at=T1)
    _doc(state, "supp-001", stage="supp", at=T2)

    pb.adopt_plans_for_branch(
        state, source_lineage_id="main", branch_id="restore-a"
    )
    state.restore_branch_id = "restore-a"

    assert [d["key"] for d in pb.api_plan_docs(state)] == [
        "r01-stage1", "r01-stage2", "supp-001",
    ]
    record = pb.analysis_record_markdown(state)
    for title in ("# r01-stage1", "# r01-stage2", "# supp-001"):
        assert title in record
    files = pb.plan_files(state, lineage_id="restore-a")
    assert [f.name for f in files] == [
        "r01-stage1.md", "r01-stage2.md", "supp-001.md", "analysis-record.md",
    ]


def test_open_workflow_plan_moves_to_branch():
    state = AnalysisState(user_id="u")
    workflow = _doc(
        state, "r02-x", status="draft", stage="full", at=T0,
    )
    chat = _doc(
        state, "chat-001", status="approved", stage="chat", at=T1,
    )

    pb.adopt_plans_for_branch(
        state, source_lineage_id="main", branch_id="restore-a"
    )
    state.restore_branch_id = "restore-a"

    assert workflow.lineage_id == "restore-a"
    assert chat.lineage_id == "main"
    assert "r02-x" in [d["key"] for d in pb.api_plan_docs(state)]


def test_nested_restore_sees_all_ancestor_plans_once():
    state = AnalysisState(user_id="u")
    _doc(state, "r01-stage1", at=T0)
    _doc(state, "r02-a", lineage="restore-a", at=T1)
    state.restore_branch_id = "restore-a"
    state.plan_ancestor_lineages = ["main"]

    pb.adopt_plans_for_branch(
        state, source_lineage_id="restore-a", branch_id="restore-b"
    )
    state.restore_branch_id = "restore-b"

    assert state.plan_ancestor_lineages == ["restore-a", "main"]
    keys = [d["key"] for d in pb.api_plan_docs(state)]
    assert keys == ["r01-stage1", "r02-a"]


def test_pre_0_69_22_branch_falls_back_to_source_lineage():
    state = AnalysisState(user_id="u")
    state.restore_branch_id = "restore-x"
    state.restore_source_lineage_id = "main"
    state.plan_ancestor_lineages = []

    assert pb.visible_lineages(state) == ("restore-x", "main")


def test_visible_lineages_dedupes_own_and_ancestors_in_order():
    state = AnalysisState(user_id="u")
    state.restore_branch_id = "restore-b"
    state.plan_ancestor_lineages = [
        "restore-a", "main", "restore-a", "restore-b",
    ]

    assert pb.visible_lineages(state) == ("restore-b", "restore-a", "main")


def test_other_lineage_download_does_not_inherit():
    state = AnalysisState(user_id="u")
    _doc(state, "r01-main", at=T0)
    _doc(state, "r02-branch", lineage="restore-a", at=T1)
    state.restore_branch_id = "restore-a"
    state.plan_ancestor_lineages = ["main"]

    files = pb.plan_files(state, lineage_id="main")
    assert [f.name for f in files] == ["r01-main.md", "analysis-record.md"]
    assert "r02-branch" not in files[-1].text


def test_legacy_state_without_field_loads():
    state = AnalysisState.model_validate({"user_id": "u"})
    assert state.plan_ancestor_lineages == []
