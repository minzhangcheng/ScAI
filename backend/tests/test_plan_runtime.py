"""Tests for the execution plan pointer and the plan update projection."""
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
    AnalysisState,
    PlanDoc,
    PlanRevision,
    WebSocketMessage,
)
from backend.services import plan_book, plan_runtime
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


@pytest.mark.parametrize("case", ["same_key_same_source", "same_key_new_source", "new_key"])
def test_bind_execution_plan_scopes(case):
    source = AdataSourceSelection()
    new_source = AdataSourceSelection(mode="checkpoint_copy", checkpoint_id="ck_1")
    doc = _doc(
        adata_source=source,
        adata_source_preparation_id="prep_old",
        bioinformatics_run_scope_id="run_scope_old",
        bioinformatics_settlement_scope_id="settle_scope_old",
        bound_adata_source=source,
    )
    state = AnalysisState(user_id="u", execution_plan_key=KEY)
    if case == "same_key_new_source":
        doc.adata_source = new_source
    elif case == "new_key":
        doc.key = "r03-stage2"
        doc.adata_source = new_source
    state.plan_docs.append(doc)

    bound = plan_runtime.bind_execution_plan(state, doc)

    assert bound is doc
    assert state.execution_plan_key == doc.key
    assert doc.bound_adata_source == doc.adata_source
    assert doc.bound_adata_source is not doc.adata_source
    if case == "same_key_same_source":
        assert doc.adata_source_preparation_id == "prep_old"
        assert doc.bioinformatics_run_scope_id == "run_scope_old"
        assert doc.bioinformatics_settlement_scope_id == "settle_scope_old"
    elif case == "same_key_new_source":
        assert re.fullmatch(r"run_scope_[0-9a-f]{32}", doc.bioinformatics_run_scope_id)
        assert doc.bioinformatics_run_scope_id != "run_scope_old"
        # The settlement scope belongs to the round, not to the data source.
        assert doc.bioinformatics_settlement_scope_id == "settle_scope_old"
        assert doc.adata_source_preparation_id is None
    else:
        assert re.fullmatch(r"run_scope_[0-9a-f]{32}", doc.bioinformatics_run_scope_id)
        assert re.fullmatch(
            r"settle_scope_[0-9a-f]{32}",
            doc.bioinformatics_settlement_scope_id,
        )
        assert doc.adata_source_preparation_id is None


def test_clear_execution_plan_forgets_scopes_on_rebind():
    source = AdataSourceSelection()
    doc = _doc(
        adata_source=source,
        adata_source_preparation_id="prep_old",
        bioinformatics_run_scope_id="run_scope_old",
        bioinformatics_settlement_scope_id="settle_scope_old",
        bound_adata_source=source,
    )
    state = AnalysisState(user_id="u")
    state.plan_docs.append(doc)
    # A first bind of a new key starts both scopes afresh.
    plan_runtime.bind_execution_plan(state, doc)
    first_run = doc.bioinformatics_run_scope_id
    first_settlement = doc.bioinformatics_settlement_scope_id

    plan_runtime.clear_execution_plan(state)

    assert state.execution_plan_key is None
    plan_runtime.bind_execution_plan(state, doc)
    assert state.execution_plan_key == KEY
    assert doc.bioinformatics_run_scope_id != first_run
    assert doc.bioinformatics_settlement_scope_id != first_settlement
    assert re.fullmatch(r"run_scope_[0-9a-f]{32}", doc.bioinformatics_run_scope_id)
    assert re.fullmatch(
        r"settle_scope_[0-9a-f]{32}", doc.bioinformatics_settlement_scope_id
    )
    assert doc.adata_source_preparation_id is None


@pytest.mark.parametrize(
    ("stage", "expected"),
    [("stage1", "stage1"), ("stage2", "stage2"), ("full", "full"),
     ("chat", "full"), ("supp", "full")],
)
def test_execution_stage(stage, expected):
    assert plan_runtime.execution_stage(_doc(stage=stage)) == expected
    assert plan_runtime.execution_stage(None) == "full"


def test_execution_plan_survives_checkpoint_round_trip():
    from backend.utils.checkpoint import DurableJsonPlusSerializer

    doc = _doc(
        adata_source=AdataSourceSelection(),
        adata_source_preparation_id="prep_old",
        bioinformatics_run_scope_id="run_scope_old",
        bioinformatics_settlement_scope_id="settle_scope_old",
        bound_adata_source=AdataSourceSelection(),
    )
    state = AnalysisState(user_id="u")
    state.plan_docs.append(doc)
    plan_runtime.bind_execution_plan(state, doc)
    bound = (
        doc.adata_source_preparation_id,
        doc.bioinformatics_run_scope_id,
        doc.bioinformatics_settlement_scope_id,
    )

    serde = DurableJsonPlusSerializer(allowed_json_modules=[
        ("backend.models.schemas", name)
        for name in ("AnalysisState", "PlanDoc", "AdataSourceSelection")
    ])
    type_ref, payload = serde.dumps_typed(state)
    restored = serde.loads_typed((type_ref, payload))

    assert restored.execution_plan_key == KEY
    restored_doc = restored.plan_docs[0]
    assert (
        restored_doc.adata_source_preparation_id,
        restored_doc.bioinformatics_run_scope_id,
        restored_doc.bioinformatics_settlement_scope_id,
    ) == bound
    assert restored_doc.bound_adata_source == restored_doc.adata_source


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
