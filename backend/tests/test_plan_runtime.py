"""Tests for the plan runtime carrier and the plan update projection.

Task B2 of the P2 plan (ver 0.69.x). Covers the ``AnalysisPlan`` carrier built
from a living Markdown ``PlanDoc``, plan retirement between rounds, and the
render/send/sync projection used by every plan change.
"""
import re
import shutil
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.config import ensure_session_dirs, get_session_plans
from backend.models.schemas import (
    AdataSourceSelection,
    AgentType,
    AnalysisPlan,
    AnalysisState,
    PlanDoc,
    PlanRevision,
    WebSocketMessage,
)
from backend.services import plan_book
from backend.services.session_store import load_session_from_disk, save_session_to_disk
from backend.workflow.callbacks import CallbacksMixin
from backend.workflow.messaging import MessagingMixin

T0 = datetime(2026, 12, 11, 10, 40)
T1 = datetime(2026, 12, 11, 11, 5)

KEY = "r02-stage1"
PLAN_MARKDOWN = "# Round 2 plan\n\nGoal: QC.\n\n## Steps\n- [ ] 1. QC\n"


def _doc(**overrides) -> PlanDoc:
    values = dict(
        key=KEY,
        round_number=2,
        stage="stage1",
        markdown=PLAN_MARKDOWN,
        created_at=T0,
        approved_at=T1,
    )
    values.update(overrides)
    return PlanDoc(**values)


def _carrier(**overrides) -> AnalysisPlan:
    values = dict(
        id=KEY,
        phase="exploration",
        round_number=2,
        stage="stage1",
        status="approved",
        adata_source=AdataSourceSelection(),
        adata_source_preparation_id="prep_old",
        bioinformatics_run_scope_id="run_scope_old",
        bioinformatics_settlement_scope_id="settle_scope_old",
    )
    values.update(overrides)
    return AnalysisPlan(**values)


def test_carrier_reuses_scopes_for_same_key_and_source():
    from backend.services import plan_runtime

    state = AnalysisState(user_id="u", current_plan=_carrier())
    doc = _doc()

    carrier = plan_runtime.sync_carrier_plan(state, doc, phase="innovation")

    assert carrier is state.current_plan
    assert carrier.id == KEY
    assert carrier.phase == "innovation"
    assert carrier.round_number == 2
    assert carrier.direction == ""
    assert carrier.stage == "stage1"
    assert carrier.overview == "Round 2 plan"
    assert carrier.steps == []
    assert carrier.status == "approved"
    assert carrier.approved_at == T1
    assert carrier.adata_source == doc.adata_source
    assert carrier.adata_source is not doc.adata_source
    assert carrier.adata_source_preparation_id == "prep_old"
    assert carrier.bioinformatics_run_scope_id == "run_scope_old"
    assert carrier.bioinformatics_settlement_scope_id == "settle_scope_old"


def test_carrier_new_run_scope_when_source_changes():
    from backend.services import plan_runtime

    state = AnalysisState(user_id="u", current_plan=_carrier())
    doc = _doc(
        adata_source=AdataSourceSelection(mode="checkpoint_copy", checkpoint_id="ck_1")
    )

    carrier = plan_runtime.sync_carrier_plan(state, doc, phase="exploration")

    assert carrier.id == KEY
    assert re.fullmatch(r"run_scope_[0-9a-f]{32}", carrier.bioinformatics_run_scope_id)
    assert carrier.bioinformatics_run_scope_id != "run_scope_old"
    # The settlement scope belongs to the round, not to the data source.
    assert carrier.bioinformatics_settlement_scope_id == "settle_scope_old"
    assert carrier.adata_source_preparation_id is None
    assert carrier.adata_source == doc.adata_source


def test_carrier_fresh_scopes_for_new_key():
    from backend.services import plan_runtime

    for existing in (None, _carrier(id="r01-stage1")):
        state = AnalysisState(user_id="u", current_plan=existing)
        doc = _doc(key="r03-chat", stage="chat", markdown="## Steps\n- [ ] 1. Read\n")

        carrier = plan_runtime.sync_carrier_plan(state, doc, phase="exploration")

        assert carrier.id == "r03-chat"
        assert carrier.stage == "full"
        # No level-one heading: the key is the overview.
        assert carrier.overview == "r03-chat"
        assert re.fullmatch(
            r"run_scope_[0-9a-f]{32}", carrier.bioinformatics_run_scope_id
        )
        assert re.fullmatch(
            r"settle_scope_[0-9a-f]{32}",
            carrier.bioinformatics_settlement_scope_id,
        )
        assert carrier.adata_source_preparation_id is None
        if existing is not None:
            assert carrier.bioinformatics_run_scope_id != "run_scope_old"
            assert carrier.bioinformatics_settlement_scope_id != "settle_scope_old"


def test_change_revision_count_counts_only_applied_changes():
    from backend.services import plan_runtime

    doc = _doc(
        revisions=[
            PlanRevision(
                number=1,
                at=T0,
                proposed_by="bioinformatics",
                decided_by="pi",
                decision="accepted",
                reason="accepted",
            ),
            PlanRevision(
                number=2,
                at=T0,
                proposed_by="bioinformatics",
                decided_by="pi",
                decision="rejected",
                reason="rejected",
            ),
            PlanRevision(
                number=3,
                at=T0,
                proposed_by="pi",
                decided_by="user",
                decision="edited",
                reason="edited",
            ),
            PlanRevision(
                number=4,
                at=T0,
                proposed_by="pi",
                decided_by="user",
                decision="escalated",
                reason="escalated",
            ),
            PlanRevision(
                number=5,
                at=T0,
                proposed_by="bioinformatics",
                decided_by="pi",
                decision="rejected",
                reason="rejected",
            ),
        ]
    )

    # Only accepted + edited changed the plan; rejected and escalated did not.
    assert plan_runtime.change_revision_count(doc) == 2
    assert plan_runtime.change_revision_count(_doc()) == 0


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("draft", "superseded"),
        ("approved", "superseded"),
        ("executing", "finished"),
    ],
)
def test_retire_active_plan_finishes_executing_and_supersedes_drafts(
    status, expected
):
    from backend.services import plan_runtime

    doc = _doc(status=status)
    state = AnalysisState(user_id="u")
    state.plan_docs.append(doc)
    state.active_plan_key = KEY

    retired = plan_runtime.retire_active_plan(state)

    assert retired is doc
    assert doc.status == expected
    assert state.active_plan_key is None


@pytest.mark.asyncio
async def test_publish_plan_update_renders_sends_and_syncs():
    session_id = "plan-runtime-publish"
    state = AnalysisState(id=session_id, user_id="u")
    doc = _doc()
    state.plan_docs.append(doc)
    state.active_plan_key = KEY
    workflow = SimpleNamespace(
        session_id=session_id,
        _send_message=AsyncMock(),
        _send_state_sync=AsyncMock(),
    )

    await MessagingMixin._publish_plan_update(workflow, state, doc, "approved")

    workflow._send_message.assert_awaited_once()
    send_args, _send_kwargs = workflow._send_message.await_args
    assert send_args[0] == "plan_updated"
    assert send_args[1] == plan_book.plan_doc_event(doc, "approved")
    assert send_args[2] == AgentType.PI
    workflow._send_state_sync.assert_awaited_once()
    sync_args, _sync_kwargs = workflow._send_state_sync.await_args
    assert sync_args[0] is state
    assert sync_args[1] == "plan_updated"

    rendered = get_session_plans(session_id) / f"{KEY}.md"
    assert rendered.exists()
    assert rendered.read_text(encoding="utf-8").startswith(f"> Plan {KEY}")


@pytest.mark.asyncio
async def test_plan_published_callback_publishes_the_named_plan():
    state = AnalysisState(id="plan-runtime-keyed", user_id="u")
    workflow_doc = _doc()
    side = _doc(key="supp-001", stage="supp", markdown="# Supp\n\n- [ ] 1. X\n")
    state.plan_docs.extend([workflow_doc, side])
    state.active_plan_key = KEY
    workflow = SimpleNamespace(
        session_id="plan-runtime-keyed",
        _current_analysis_state=state,
        _publish_plan_update=AsyncMock(),
    )

    await CallbacksMixin._plan_published_callback(workflow, "tick", plan_key="supp-001")

    workflow._publish_plan_update.assert_awaited_once_with(state, side, "tick")


@pytest.mark.asyncio
async def test_publish_plan_update_swallows_errors():
    session_id = "plan-runtime-publish-errors"
    state = AnalysisState(id=session_id, user_id="u")
    doc = _doc(key="r02-stage2", stage="stage2")
    state.plan_docs.append(doc)
    workflow = SimpleNamespace(
        session_id=session_id,
        _send_message=AsyncMock(),
        _send_state_sync=AsyncMock(side_effect=RuntimeError("state sync down")),
    )

    # A failing observer must never fail the plan mutation that triggered it.
    await MessagingMixin._publish_plan_update(workflow, state, doc, "tick")

    workflow._send_message.assert_awaited_once()
    workflow._send_state_sync.assert_awaited_once()


def test_session_load_renders_plan_files():
    session_id = "plan-runtime-load-render"
    ensure_session_dirs(session_id)
    state = AnalysisState(id=session_id, user_id="u")
    doc = _doc()
    state.plan_docs.append(doc)
    state.active_plan_key = KEY
    save_session_to_disk(session_id, state)

    plans_dir = get_session_plans(session_id)
    if plans_dir.exists():
        shutil.rmtree(plans_dir)
    rendered = plans_dir / f"{KEY}.md"
    assert not rendered.exists()

    loaded = load_session_from_disk(session_id)

    assert loaded is not None
    assert [plan.key for plan in loaded.plan_docs] == [KEY]
    assert loaded.active_plan_key == KEY
    assert rendered.exists()


class _PublishWorkflow(MessagingMixin):
    """Minimal workflow exposing the real ``_send_message`` model construction."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.message_callback = AsyncMock()
        self.state_callback = None
        self.sync_change = None

    async def _send_state_sync(self, analysis_state, change_type, **kwargs):
        self.sync_change = change_type


@pytest.mark.asyncio
async def test_publish_plan_update_event_is_a_valid_websocket_message():
    """R-P2-27: the emitted ``plan_updated`` event must validate as a message."""
    doc = _doc()
    payload = plan_book.plan_doc_event(doc, "approved")

    # ``_send_message`` builds exactly this model. A message type missing from
    # the Literal union makes the update undeliverable at runtime.
    message = WebSocketMessage(
        type="plan_updated", agent=AgentType.PI, content=payload
    )
    assert message.type == "plan_updated"
    assert message.content["change"] == "approved"

    session_id = "plan-runtime-ws-validate"
    state = AnalysisState(id=session_id, user_id="u")
    state.plan_docs.append(doc)
    workflow = _PublishWorkflow(session_id)

    await MessagingMixin._publish_plan_update(workflow, state, doc, "approved")

    workflow.message_callback.assert_awaited_once()
    emitted = workflow.message_callback.await_args.args[0]
    assert isinstance(emitted, WebSocketMessage)
    assert emitted.type == "plan_updated"
    assert emitted.content == payload
    assert workflow.sync_change == "plan_updated"
