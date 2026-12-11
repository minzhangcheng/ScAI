"""Finding/execution evidence linkage without a step-based plan.

The linkage module answers one narrow question: is a reported finding bound to
a current, successful execution receipt of the same round, branch and plan? A
plan whose steps are all ticked still owns that identity, so the tests pass an
explicit plan key instead of relying on step contents.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.models.schemas import AnalysisState
from backend.services.finding_evidence import link_finding_evidence


def _execution(
    execution_id: str,
    *,
    plan_id: str = "r01-stage1",
    round_number: int = 1,
    status: str = "succeeded",
    error: str | None = None,
) -> SimpleNamespace:
    """Build the minimal execution-receipt shape the linkage module reads."""
    return SimpleNamespace(
        id=execution_id,
        evidence_schema_version=2,
        execution_status=status,
        code="print('executed')",
        error=error,
        evidence_eligible=True,
        output="",
        round_number=round_number,
        plan_id=plan_id,
        lineage_id="main",
    )


def _state(*executions) -> AnalysisState:
    state = AnalysisState(user_id="b6-finding-evidence")
    state.current_round = 1
    state.restore_branch_id = None
    state.code_history = list(executions)
    # The plan identity used to be read off the execution plan's steps. The
    # living plan document owns no steps on the carrier and must not be needed.
    state.current_plan = SimpleNamespace(id="r01-stage1", steps=[])
    return state


def _result(*candidate_ids: str) -> dict:
    return {
        "findings": ["Marker X is enriched"],
        "finding_records": [
            {
                "text": "Marker X is enriched",
                "modality": "bioinformatics",
                "candidate_evidence_execution_ids": list(candidate_ids),
            }
        ],
    }


def test_links_current_successful_executions_without_plan_steps():
    state = _state(_execution("exec-1"))
    result = _result("exec-1")

    link_finding_evidence(state, result, plan_key="r01-stage1")

    record = result["finding_records"][0]
    assert record["evidence_status"] == "verified"
    assert record["evidence_execution_ids"] == ["exec-1"]
    assert result["evidence_execution_ids"] == ["exec-1"]
    assert result["candidate_evidence_execution_ids"] == ["exec-1"]
    assert result["evidence_linked_count"] == 1
    assert result["evidence_total_count"] == 1
    assert result["evidence_verified"] is True
    assert result["evidence_gate_findings"] == []
    assert result["evidence_gate_degraded"] is False


@pytest.mark.parametrize(
    "execution",
    [
        _execution("exec-1", plan_id="r02-stage2"),
        _execution("exec-1", status="failed", error="synthetic failure"),
    ],
    ids=["foreign-plan", "failed-execution"],
)
def test_foreign_plan_or_failed_execution_stays_unverified(execution):
    state = _state(execution)
    result = _result("exec-1")

    link_finding_evidence(state, result, plan_key="r01-stage1")

    record = result["finding_records"][0]
    assert record["evidence_status"] == "unverified"
    assert record["evidence_execution_ids"] == []
    assert record["evidence_link_reason"]
    assert result["evidence_verified"] is False
    assert result["evidence_linked_count"] == 0
    assert result["evidence_total_count"] == 1
    gates = [item.get("gate") for item in result["evidence_gate_findings"]]
    assert "execution-evidence-linkage" in gates


def test_empty_plan_key_clears_statistics():
    state = _state(_execution("exec-1"))
    result = {
        "finding_records": [],
        "evidence_verified": True,
        "evidence_linked_count": 3,
        "evidence_total_count": 3,
        "bioinformatics_evidence_linked_count": 3,
        "evidence_gate_findings": [
            {"gate": "execution-evidence-linkage", "detail": "stale linkage"},
            {"gate": "supervisor-plan-evidence", "detail": "keep me"},
        ],
    }

    link_finding_evidence(state, result, plan_key="")

    assert result["evidence_verified"] is None
    assert result["evidence_linked_count"] is None
    assert result["evidence_total_count"] is None
    assert "bioinformatics_evidence_linked_count" not in result
    gates = [item.get("gate") for item in result["evidence_gate_findings"]]
    assert "execution-evidence-linkage" not in gates
    assert "supervisor-plan-evidence" in gates
