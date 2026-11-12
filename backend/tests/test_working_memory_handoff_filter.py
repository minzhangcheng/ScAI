"""Workflow handoff callback isolates exact Supervisor step UUIDs."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.workflow.messaging import MessagingMixin


class _Workflow(MessagingMixin):
    def __init__(self):
        self.supervisor_agent = SimpleNamespace(
            supervision_log=[
                SimpleNamespace(
                    analysis_step_id="step-a", execution_id="exec-a",
                    step_number=1, step_type="execute_code", code="a",
                    code_output="a", code_error=None, agent_reasoning=None,
                    technical_issues=[],
                ),
                SimpleNamespace(
                    analysis_step_id="step-b", execution_id="exec-b",
                    step_number=1, step_type="execute_code", code="b",
                    code_output="b", code_error=None, agent_reasoning=None,
                    technical_issues=[],
                ),
            ],
            generate_run_handoff=AsyncMock(return_value="{}"),
        )

    def ensure_agent_ready(self, name):
        return True


@pytest.mark.asyncio
async def test_repeated_step_numbers_are_isolated_by_exact_uuid():
    workflow = _Workflow()
    await workflow._supervisor_handoff_callback({
        "step_ids": ["step-b"],
        "receipts": [], "findings": [],
    })
    request = workflow.supervisor_agent.generate_run_handoff.await_args.args[0]
    assert [record["step_id"] for record in request["records"]] == ["step-b"]
    assert request["records"][0]["execution_id"] == "exec-b"


@pytest.mark.asyncio
async def test_old_records_without_step_id_are_not_matched_by_number():
    workflow = _Workflow()
    workflow.supervisor_agent.supervision_log = [
        SimpleNamespace(
            analysis_step_id=None, execution_id=None, step_number=1,
            step_type="execute_code", code="old", code_output="old",
            code_error=None, agent_reasoning=None, technical_issues=[],
        )
    ]
    await workflow._supervisor_handoff_callback({
        "step_ids": ["step-a"], "receipts": [], "findings": [],
    })
    request = workflow.supervisor_agent.generate_run_handoff.await_args.args[0]
    assert request["records"] == []
