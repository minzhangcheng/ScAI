"""Fresh-memory construction, findings source, and history removal."""
from types import SimpleNamespace

import pytest

from backend.agents.bioinformatics.context_mixin import ContextMixin
from backend.models.schemas import AnalysisState, AnalysisStep, RoundResult
from backend.services.working_memory.context import build_memory_context_async


class _Agent:
    def __init__(self):
        self.sandbox = None
        self._EXECUTOR_COMPLETION_RESERVE = 32_768

    def _resolve_context_window(self):
        return 1_000_000

    @property
    def COMPACT_TARGET_TOKENS(self):
        return 700_000


@pytest.mark.asyncio
async def test_stage1_findings_persist_from_analysis_log_without_round_result():
    state = AnalysisState(id="fresh", user_id="u", current_round=1)
    state.analysis_log.append(AnalysisStep(
        step_number=2, step_type="report_findings", round_number=1,
        finding_records=[{
            "id": "stage1-finding",
            "text": "stage one result",
            "evidence_status": "verified",
            "evidence_execution_ids": ["e1"],
        }],
    ))
    result = await build_memory_context_async(
        _Agent(), state,
        instruction="do work",
        static_prompt="system prompt",
        tool_schemas_json="[]",
        include_approved_plan=False,
        base_dynamic_context="data context",
    )
    assert result.budget.memory_budget > 0
    assert "stage1-finding" in result.block
    assert "stage one result" in result.block
    assert "print(" not in result.block


@pytest.mark.asyncio
async def test_round_findings_and_legacy_ids_are_shared_with_recall():
    state = AnalysisState(id="fresh2", user_id="u")
    state.round_results.append(RoundResult(
        round_number=1, bioinformatics_finding_records=[{
            "id": "round-finding", "text": "round result",
            "evidence_status": "unverified",
        }],
    ))
    from backend.services.working_memory.context import collect_prior_findings
    from backend.services.working_memory.recall import recall_text
    records = collect_prior_findings(state)
    assert records[0]["id"] == "round-finding"
    assert "round-finding" in recall_text(state, kind="finding", identifier="round-finding")


def test_dynamic_context_patchpoint_stays_single_argument_and_has_no_code_history():
    class _Stub(ContextMixin):
        def __init__(self):
            self.code_history = []
            self.analysis_context = {}
            self.sandbox = SimpleNamespace(
                get_code_history=lambda: (_ for _ in ()).throw(
                    AssertionError("must not read sandbox history")
                )
            )

        def _build_data_context(self, state):
            return "data"

        def _build_analysis_context(self):
            return ""

    text = _Stub()._build_dynamic_context(AnalysisState(user_id="u"))
    assert "data" in text
    assert "Notebook History" not in text
    assert "last 5 cells" not in text



@pytest.mark.asyncio
@pytest.mark.parametrize("run_kind", ["ordinary", "chat", "supplementary", "figure_followup"])
async def test_fresh_executor_run_injects_memory_through_prepare_loop_context(
    monkeypatch, tmp_path, run_kind,
):
    from backend.agents.bioinformatics import executor_loop
    from backend.tests.split_facade import setattr_facade
    from backend.tests.test_bioinfo_context_scopes import _bare_agent

    agent = _bare_agent(monkeypatch, tmp_path)
    state = AnalysisState(id="memory-fresh-" + run_kind, user_id="u", current_round=1)
    options = {"run_kind": run_kind}
    if run_kind == "chat":
        options["run_scope_id"] = "chat-memory"
    elif run_kind == "supplementary":
        options["supplementary_request_id"] = "supp-memory"
        state.sandbox_state["supplementary_requests_v1"] = {
            "supp-memory": {"status": "open", "request_scope_id": "supp-scope"},
        }
    elif run_kind == "figure_followup":
        from backend.services import figure_followup_runtime
        class ControlledRuntime:
            def __init__(self, sandbox, _state): self.sandbox = sandbox
            async def __aenter__(self): return self.sandbox
            async def __aexit__(self, *args): return None
        monkeypatch.setattr(figure_followup_runtime, "FigureFollowupRuntime", ControlledRuntime)
        options.update(figure_followup=True, run_scope_id="fig-memory")
        state.sandbox_state["figure_followup_scopes_v1"] = {
            "fig-memory": {"run_scope_id": "fig-memory", "round_number": 1},
        }
    state.analysis_log.append(AnalysisStep(
        step_number=1, step_type="report_findings", round_number=1,
        finding_records=[{"id": "f1", "text": "prior", "evidence_status": "verified"}],
    ))

    class _Checkpoint:
        def __init__(self, *args, **kwargs):
            pass

        async def load(self):
            return None

        async def save(self, data):
            return None

        def clear(self):
            pass

        def should_checkpoint(self, step):
            return False

    setattr_facade(
        monkeypatch, "backend.agents.bioinformatics_agent",
        "CheckpointManager", _Checkpoint,
    )
    captured = {}

    async def fake_loop(context):
        captured["messages"] = context.messages
        return {"status": "completed"}

    monkeypatch.setattr(executor_loop, "run_turn_loop", fake_loop)
    result = await agent.run_autonomous_analysis(
        state, "run", max_steps=1, resume_from_checkpoint=False, **options,
    )
    assert result["status"] == "completed"
    dynamic = captured["messages"][1]["content"]
    assert "f1" in dynamic and "prior" in dynamic


def test_dataframe_design_view_is_rendered_as_bulk_axis_not_cells():
    from backend.services.working_memory.context import render_kernel_lines
    from backend.services.working_memory.probe import ProbeOutcome
    payload = {
        "probe_version": 1, "ok": True, "complete": True,
        "object_names": ["bulk"], "objects": [{
            "name": "bulk", "kind": "dataframe", "object_token": "1",
            "shape": [2, 3], "complete": True,
            "design_views": [{
                "map_id": "m", "matched_by": "named_object",
                "measurable": True, "bulk_axis": True,
                "samples": {"s1": 1, "s2": 1}, "sample_groups": {},
            }],
        }], "design_views": [], "omitted_object_count": 0, "truncated": False,
    }
    text = "\n".join(render_kernel_lines(
        AnalysisState(user_id="u"), ProbeOutcome("ok", probe=payload),
    ))
    assert "bulk matrix-axis sample labels (not cells)" in text
    assert "s1=1" in text


def test_handoff_layer_retains_older_handoffs_as_id_lines():
    from backend.models.schemas import HandoffRecord
    from backend.services.working_memory.context import render_handoff_lines
    state = AnalysisState(user_id="u")
    for index in range(20):
        state.analysis_journal.handoffs.append(HandoffRecord(
            id=f"h{index}", run_key=f"k{index}",
        ))
    text = "\n".join(render_handoff_lines(state))
    assert "h19" in text and "h0" in text
    assert "older handoff summarized by id" in text



@pytest.mark.asyncio
async def test_memory_build_failure_is_fail_open(monkeypatch, tmp_path):
    from backend.agents.bioinformatics import executor_loop
    from backend.tests.split_facade import setattr_facade
    from backend.tests.test_bioinfo_context_scopes import _bare_agent

    agent = _bare_agent(monkeypatch, tmp_path)
    state = AnalysisState(id="memory-failopen-session", user_id="u", current_round=1)

    class _Checkpoint:
        def __init__(self, *args, **kwargs):
            pass

        async def load(self):
            return None

        async def save(self, data):
            return None

        def clear(self):
            pass

        def should_checkpoint(self, step):
            return False

    setattr_facade(
        monkeypatch, "backend.agents.bioinformatics_agent",
        "CheckpointManager", _Checkpoint,
    )
    async def _boom(*args, **kwargs):
        raise RuntimeError("malformed probe payload")
    monkeypatch.setattr(executor_loop, "_build_memory_result", _boom)
    captured = {}

    async def fake_loop(context):
        captured["messages"] = context.messages
        return {"status": "completed"}

    monkeypatch.setattr(executor_loop, "run_turn_loop", fake_loop)
    result = await agent.run_autonomous_analysis(
        state, "run", max_steps=1, resume_from_checkpoint=False,
    )
    assert result["status"] == "completed"
    assert "bounded dynamic context" in captured["messages"][1]["content"]



@pytest.mark.asyncio
async def test_execution_step_gets_current_round_for_finding_logs():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from backend.agents.bioinformatics.executor_execute import record_execution_result
    from backend.models.schemas import CodeExecution

    state = AnalysisState(user_id="u", current_round=2)
    context = SimpleNamespace(
        agent=SimpleNamespace(
            code_history=[], last_result=None,
            _notify=AsyncMock(), sandbox=SimpleNamespace(working_dir="/tmp"),
        ),
        state=state, analysis_log=[], step_count=1, agent_reasoning="r",
        all_figures=[], step_figures=[],
    )
    receipt = CodeExecution(code="print(1)", round_number=2)
    await record_execution_result(
        context, receipt, SimpleNamespace(output="ok", error=None, figures=[]),
        "print(1)", "desc", "technical", "planned", [],
    )
    assert context.analysis_log[-1].round_number == 2



@pytest.mark.asyncio
async def test_zero_measured_budget_injects_nothing_and_discloses_reason():
    class _Small(_Agent):
        def _resolve_context_window(self):
            return 64_000

        @property
        def COMPACT_TARGET_TOKENS(self):
            return 5_000

    result = await build_memory_context_async(
        _Small(), AnalysisState(user_id="u"),
        instruction="run", static_prompt="s" * 50_000,
        tool_schemas_json="[]", include_approved_plan=False,
        base_dynamic_context="data" * 10_000,
    )
    assert result.budget.memory_budget == 0
    assert result.block == ""
    assert result.diagnostic


@pytest.mark.asyncio
@pytest.mark.parametrize("rebuild", [False, True])
async def test_checkpoint_resume_probes_only_when_rebuilding(monkeypatch, tmp_path, rebuild):
    from unittest.mock import AsyncMock
    from backend.agents.bioinformatics import executor_checkpoint, executor_loop
    from backend.services.working_memory import context as memory_context
    from backend.tests.test_bioinfo_context_scopes import _bare_agent, _plan
    from backend.tests.test_working_memory_persistence import _probe
    agent = _bare_agent(monkeypatch, tmp_path)
    state = AnalysisState(id="memory-resume", user_id="u", current_round=1)
    state.current_plan = _plan(plan_id="plan")
    original = [
        {"role": "system", "content": "saved system"},
        {"role": "user", "content": "[Analysis Context]\nsaved context"},
        {"role": "user", "content": "saved instruction"},
    ]
    checkpoint = {"messages": [] if rebuild else original,
                  "active_plan_id": "plan", "completed": False,
                  "step_number": 0, "total_steps": 1}
    monkeypatch.setattr(executor_checkpoint, "load_checkpoint", AsyncMock(return_value=(checkpoint, True)))
    probe = AsyncMock(return_value=_probe())
    monkeypatch.setattr(memory_context, "probe_kernel", probe)
    async def capture(context): return {"messages": context.messages}
    monkeypatch.setattr(executor_loop, "run_turn_loop", capture)
    result = await agent.run_autonomous_analysis(state, "new instruction", max_steps=1)
    assert probe.await_count == int(rebuild)
    if rebuild:
        assert len(result["messages"]) == 4
        assert "Kernel state" in result["messages"][1]["content"]
        # The pre-existing resumed-plan injector adds this once after restore;
        # memory only replaces the dynamic message and must not duplicate it.
        assert sum("APPROVED PLAN REVISION" in message["content"] for message in result["messages"]) == 1
    else:
        assert result["messages"] == original
