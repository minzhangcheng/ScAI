"""Method-neutral bulk input profiling and method-decision contracts."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.agents import bioinformatics_agent as bio_facade
from backend.agents.bioinformatics import executor_collaboration
from backend.models.schemas import AnalysisState, DataFile
from backend.services.bulk_input_profile import ensure_bulk_input_profiles


def test_host_bulk_profile_reports_facts_without_selecting_a_method(tmp_path):
    path = tmp_path / "bulk.csv"
    path.write_text(
        "feature,control_1,treated_1,note\nA,1,2,x\nB,3.5,-1,y\n",
        encoding="utf-8",
    )
    state = AnalysisState(
        id="bulk-profile",
        user_id="user",
        data_files=[DataFile(
            id="bulk-file",
            filename="bulk.csv",
            file_path=str(path),
            data_type="bulk RNA-seq",
            section="sequencing",
        )],
    )

    profile = ensure_bulk_input_profiles(state)[0]

    assert profile.shape == [2, 4]
    assert profile.annotation_columns == ["feature", "note"]
    assert profile.candidate_sample_columns == ["control_1", "treated_1"]
    assert profile.integer_like_fraction == 0.75
    assert profile.negative_value_count == 1
    assert profile.declared_scale == "unknown"
    assert profile.profile_status == "complete"
    assert profile.complete is True
    assert not hasattr(profile, "method")


@pytest.mark.asyncio
async def test_consult_pi_returns_a_receipt_for_advisory_method_provenance():
    executor_collaboration.bind_facade(bio_facade)
    agent = SimpleNamespace(
        _notify=AsyncMock(),
        pi_callback=AsyncMock(return_value="Inspect the kinetic diagnostics."),
    )
    context = SimpleNamespace(
        agent=agent,
        has_substantive_work=False,
        messages=[],
        analysis_log=[],
        step_count=2,
        agent_reasoning="ask PI about an unexpected direction",
        plan_revision_needed=False,
        plan_revision_context=None,
    )
    call = SimpleNamespace(
        id="consult-call",
        arguments={
            "question": "How should the direction be interpreted?",
            "context": "The velocity result is unexpected.",
            "options": ["retain as inconclusive", "select another question"],
        },
    )

    await executor_collaboration.handle_consult_pi(context, call)

    receipt = context.analysis_log[0].id
    assert context.analysis_log[0].step_type == "consult_pi"
    assert f"PI consultation receipt: {receipt}" in context.messages[-1]["content"]


def test_report_gates_no_longer_watch_method_decisions():
    import inspect

    from backend.agents.bioinformatics import executor_report_gates

    source = inspect.getsource(executor_report_gates)
    assert "bulk-method-decision" not in source
    assert "method_decisions" not in source
