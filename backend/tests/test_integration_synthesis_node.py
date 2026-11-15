import asyncio, json, types
from unittest.mock import AsyncMock, MagicMock, patch
from backend.models.schemas import AnalysisState, AnalysisPhase, TaskStatus, RoundResult
from backend.workflow.integration import IntegrationMixin


class _Harness(IntegrationMixin):
    def __init__(self, candidates):
        self.session_id = "sess"
        self._candidates = candidates
        self.sent, self.snapshots, self.segments = [], [], []
        self.analyzed_directions = []
        self._continue_event = types.SimpleNamespace(cleared=False)
        self._continue_event.clear = lambda: setattr(self._continue_event, "cleared", True)
        self.config = types.SimpleNamespace(max_rounds=10)

        pi = types.SimpleNamespace()
        async def _analyze(state, dirs):
            self.analyzed_directions = list(dirs)
            return "INTEGRATION ANALYSIS TEXT"
        async def _gen(state, cumulative_rounds, integration_report, new_literature): return list(self._candidates)
        async def _score(state, cands, evidence): return list(cands)
        pi.analyze_direction_correlations = _analyze
        pi.generate_integration_direction_candidates = _gen
        pi.score_integration_directions_with_evidence = _score
        pi.plan_direction_literature_search = lambda *args, **kwargs: None
        pi.review_direction_literature_search = lambda *args, **kwargs: None
        self.pi_agent = pi

        lit = types.SimpleNamespace()
        async def _open(state, report): return "NEW LIT"
        async def _novelty(cands, state=None, **kwargs): return [{"direction_id": c.get("direction_id", "")} for c in cands]
        lit.integration_literature_search = _open
        lit.evaluate_direction_literature_search = _novelty
        self.literature_agent = lit

    async def _send_message(self, t, c, agent=None): self.sent.append((t, c))
    async def _send_state_sync(
        self, state, change_type, *, raise_on_save_error=False,
        persist=True,
    ):
        self.sent.append(("state_sync", change_type))
        callback = getattr(self, "state_callback", None)
        if raise_on_save_error and callback is not None:
            saved = await callback(state, force=True)
            if saved is not True:
                raise RuntimeError("test state callback refused")
    async def _wait_for_llm_intervention(self, error, node, state):
        raise error
    async def _build_and_save_detailed_segment(self, state, phase, title, graph_state=None, round_result=None):
        self.segments.append(phase)
    def _set_status(self, state, status): state.status = status


def _state_with_batch():
    s = AnalysisState(name="t", user_id="u", initial_instruction="o")
    s.analysis_phase = AnalysisPhase.INNOVATION
    s.current_round = 3
    s.active_direction_batch = [{"direction": "A"}, {"direction": "B"}]
    s.user_chosen_directions = list(s.active_direction_batch)
    s.round_results = [
        RoundResult(
            round_number=2, phase="innovation", direction="A",
            pi_summary="A summary", bioinformatics_findings=["A finding"],
            round_status="completed", evidence_status="substantive",
            direction_coverage_eligible=True,
            bioinformatics_evidence_verified=True,
        ),
        RoundResult(
            round_number=3, phase="innovation", direction="B",
            pi_summary="B summary", bioinformatics_findings=["B finding"],
            round_status="completed", evidence_status="substantive",
            direction_coverage_eligible=True,
            bioinformatics_evidence_verified=True,
        ),
    ]
    s.pending_integration = True
    return s


def _attach_real_claim_proposer(harness, response):
    from backend.agents.pi_agent import PIAgent

    agent = PIAgent(settings_provider=MagicMock())
    if isinstance(response, BaseException):
        agent.chat_without_history = AsyncMock(side_effect=response)
    else:
        agent.chat_without_history = AsyncMock(return_value=response)
    harness.pi_agent.propose_integration_claims = (
        agent.propose_integration_claims
    )


def test_integration_real_proposer_writes_attributed_claims():
    from backend.models.schema_parts.ledger import Claim
    h = _Harness([{"direction": "NEW", "direction_id": "int_001"}])
    s = _state_with_batch()
    s.claims = [Claim(id="direction-claim", text="Direction result", scope="direction", created_round=2)]
    _attach_real_claim_proposer(h, json.dumps({
        "proposed_claims": [{
            "claim_key": "integrated",
            "text": "The integrated directions support a shared mechanism.",
            "status": "supported",
            "core": True,
            "evidence": [{
                "kind": "cross_modal", "ref": {"source": "cross_modal"},
                "stance": "context", "strength": "moderate",
                "rationale": "Cross-direction context.",
            }],
        }],
        "claim_relations": [{"from_claim": "integrated", "to_claim": "direction-claim", "relation": "aggregates"}],
    }))
    out = asyncio.run(h._integration_synthesis({"analysis_state": s}))
    assert out["integration_next"] == "gate"
    claim = next(
        item for item in s.claims
        if item.text == "The integrated directions support a shared mechanism."
    )
    assert claim.scope == "integration"
    assert claim.lifecycle == "active"
    assert claim.last_assessed_by == "co_pi"
    assert claim.core is True
    integration_result = next(
        result for result in s.round_results if result.phase == "integration"
    )
    assert claim.id in integration_result.claim_ids
    assert any(relation.from_claim == claim.id and relation.to_claim == "direction-claim"
               for relation in s.claim_relations)


def test_integration_malformed_claim_proposal_is_disclosed_not_silent():
    h = _Harness([{"direction": "NEW", "direction_id": "int_001"}])
    s = _state_with_batch()
    _attach_real_claim_proposer(h, "not json")
    out = asyncio.run(h._integration_synthesis({"analysis_state": s}))
    assert out["integration_next"] == "gate"
    assert s.claims == []
    integration_result = next(
        result for result in s.round_results if result.phase == "integration"
    )
    assert any(
        "claim extraction failed technically" in note.casefold()
        for note in integration_result.evidence_notes
    )


def test_integration_control_exception_propagates_before_commit():
    from backend.workflow.helpers import WorkflowTerminatedError

    h = _Harness([{"direction": "NEW", "direction_id": "int_001"}])
    s = _state_with_batch()
    _attach_real_claim_proposer(h, WorkflowTerminatedError("stopped"))
    with patch(
        "backend.services.report.generate_integration_report_html",
        return_value="/tmp/test/integration_report.html",
    ):
        try:
            asyncio.run(h._integration_synthesis({"analysis_state": s}))
        except WorkflowTerminatedError:
            pass
        else:
            raise AssertionError("control exception did not propagate")
    assert s.current_round == 3
    assert s.integration_cycle == 0
    assert not any(result.phase == "integration" for result in s.round_results)
    assert s.claims == []


def test_integration_late_proposal_cannot_overwrite_replaced_stopped_session(monkeypatch):
    from backend import state as state_module
    from backend.workflow.helpers import WorkflowTerminatedError
    import pytest

    h = _Harness([{"direction": "NEW", "direction_id": "int_001"}])
    s = _state_with_batch()
    replacement = None

    async def proposal(*args):
        nonlocal replacement
        replacement = AnalysisState.model_validate_json(s.model_dump_json())
        replacement.status = TaskStatus.STOPPED
        replacement.pending_integration = False
        monkeypatch.setitem(state_module.sessions, s.id, replacement)
        return {"status": "completed"}

    h.pi_agent.propose_integration_claims = proposal
    with pytest.raises(WorkflowTerminatedError):
        asyncio.run(h._integration_synthesis({"analysis_state": s}))
    assert s.current_round == replacement.current_round == 3
    assert s.integration_cycle == replacement.integration_cycle == 0
    assert replacement.status == TaskStatus.STOPPED
    assert s.claims == replacement.claims == []


def test_integration_with_candidates_opens_gate():
    h = _Harness([{"direction": "NEW", "direction_id": "int_001"}])
    s = _state_with_batch()
    out = asyncio.run(h._integration_synthesis({"analysis_state": s}))
    assert out["integration_next"] == "gate"
    assert s.analysis_phase == AnalysisPhase.INTEGRATION
    assert s.status == TaskStatus.WAITING_INPUT
    assert s.integration_cycle == 1
    assert s.pending_integration is False
    assert s.integration_gate_candidates
    assert s.integration_reports[-1] == "INTEGRATION ANALYSIS TEXT"
    assert s.multi_direction_correlation == "INTEGRATION ANALYSIS TEXT"
    assert h._continue_event.cleared is True
    assert any(t == "integration_gate" for t, _ in h.sent)
    assert ("state_sync", "integration_gate") in h.sent


def test_integration_cap_short_circuits_even_with_candidates():
    h = _Harness([{"direction": "NEW"}])
    h.state_callback = _explicit_conclusion_stop
    s = _state_with_batch(); s.integration_cycle = 2; s.max_integration_cycles = 3
    out = asyncio.run(h._integration_synthesis({"analysis_state": s}))
    assert out["integration_next"] == "stop"
    assert out["should_continue"] is False
    assert s.integration_cycle == 3
    assert s.analysis_phase == AnalysisPhase.INTEGRATION


def test_partial_direction_inputs_are_retained_and_mark_integration_partial():
    h = _Harness([{"direction": "NEW", "direction_id": "int_001"}])
    s = _state_with_batch()
    s.round_results[1].round_status = "partial"
    s.round_results[1].direction_coverage_eligible = False
    s.round_results[1].bioinformatics_evidence_verified = False
    s.round_results[1].evidence_notes = ["Replication was unavailable."]

    out = asyncio.run(h._integration_synthesis({"analysis_state": s}))

    assert out["integration_next"] == "gate"
    assert [item["direction"] for item in h.analyzed_directions] == ["A", "B"]
    assert h.analyzed_directions[1]["available_findings"] == ["B finding"]
    assert "Replication was unavailable." in h.analyzed_directions[1]["evidence_gaps"]
    integration_result = next(rr for rr in s.round_results if rr.phase == "integration")
    assert integration_result.round_status == "partial"
    assert integration_result.evidence_status == "substantive"
    assert any("partial direction attempts" in note for note in integration_result.evidence_notes)


def test_integration_synthesis_generates_report_stop_path():
    """Verify _integration_synthesis generates integration report HTML and
    sets integration_report_html_path (empty-candidate stop path)."""
    h = _Harness([])
    h.state_callback = _explicit_conclusion_stop
    s = _state_with_batch()
    with patch("backend.services.report.generate_integration_report_html",
               return_value="/tmp/test/integration_report.html") as mock_gen:
        out = asyncio.run(h._integration_synthesis({"analysis_state": s}))
    assert out["integration_next"] == "stop"
    mock_gen.assert_called_once()
    assert s.integration_report_html_path == "/tmp/test/integration_report.html"


async def _explicit_conclusion_stop(state, *, force=False):
    """These stop-path tests supply a user answer; silence is not a decision."""
    for row in state.escalations:
        if row.status == "open" and (row.result_summary or {}).get("subcontext") == "integration_conclusion_readiness":
            row.status = "answered"
            row.answered_by = "user"
            row.answer = {"action": "stop_integration"}
            row.resolution_phase = "received"
    return True
