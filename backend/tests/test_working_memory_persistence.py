"""Working-memory persistence through actual archives and snapshot restore."""
import json
import shutil
import uuid
from types import SimpleNamespace

import pytest

from backend.models.schemas import (
    AnalysisState, AnalysisStep, DesignMap, HandoffItem, HandoffRecord,
    KernelObjectFingerprint, KernelWriteEvent, ObjectLineage,
)
from backend.services.working_memory.context import build_memory_context_async
from backend.services.working_memory.probe import ProbeOutcome


def _state(session_id):
    fingerprint = KernelObjectFingerprint(
        object_name="adata", shape=[10, 4],
        key_sets={"obs": ["sample"], "var": [], "obsm": [], "obsp": [],
                  "uns": [], "layers": []},
        scale_class="normalized_continuous",
        value_hashes={"obs:sample": "h"}, digest="d" * 64,
    )
    state = AnalysisState(id=session_id, user_id="owner", name="memory", current_round=1)
    state.design_maps.append(DesignMap(
        data_type="scRNA-seq", object_name="adata",
        sample_key={"kind": "obs_column", "value": "sample"},
        sample_to_group={"s1": "g1"}, verified=True, evidence="verified",
    ))
    state.analysis_journal.objects["adata"] = ObjectLineage(
        events=[KernelWriteEvent(
            execution_id="exec-1", object_name="adata",
            changes=["obs['sample'] value changed"],
            targets=["adata:obs:sample"], observed="complete",
            fingerprint=fingerprint,
        )],
        latest_execution_id="exec-1", last_fingerprint=fingerprint,
    )
    state.analysis_journal.processed_execution_ids.append("exec-1")
    state.analysis_journal.handoffs.append(HandoffRecord(
        id="handoff-1", run_key="handoff_1", items=[
            HandoffItem(kind="done", text="done", execution_ids=["exec-1"]),
        ],
    ))
    state.analysis_log.append(AnalysisStep(
        step_number=1, step_type="report_findings", round_number=1,
        finding_records=[{
            "id": "finding-1", "text": "retained finding",
            "evidence_status": "verified", "evidence_execution_ids": ["exec-1"],
        }],
    ))
    return state


def _probe():
    return ProbeOutcome("ok", probe={
        "probe_version": 1, "ok": True, "complete": True,
        "object_names": ["adata"],
        "objects": [{
            "name": "adata", "kind": "anndata", "object_token": "1",
            "shape": [10, 4], "complete": True,
            "key_sets": {"obs": ["sample"], "var": [], "obsm": [],
                         "obsp": [], "uns": [], "layers": []},
            "scale_class": "normalized_continuous", "raw_present": False,
            "log1p_present": False,
            "value_hashes": {"obs:sample": "h"}, "hash_complete": True,
            "design_views": [],
        }],
        "design_views": [], "omitted_object_count": 0, "truncated": False,
    })


async def _block(state, monkeypatch, tmp_path):
    from unittest.mock import AsyncMock
    from backend.services.working_memory import context as context_module
    from backend.services import session_store
    from backend.services.runtime_recompute import prepare_runtime_recompute
    from backend.agents.bioinformatics import executor_loop
    from backend.tests.test_bioinfo_context_scopes import _bare_agent
    from backend.tests.split_facade import setattr_facade

    agent = _bare_agent(monkeypatch, tmp_path)
    agent._resolve_context_window = lambda: 1_000_000
    # The controlled kernel represents the first permitted run. Results-only
    # imports require explicit recompute authorization before that run.
    prepare_runtime_recompute(state)
    monkeypatch.setattr(session_store, "async_save_session", AsyncMock(return_value=True))

    class Checkpoint:
        def __init__(self, *args, **kwargs): pass
        async def load(self): return None
        async def save(self, data): pass
        def clear(self): pass
        def should_checkpoint(self, step): return False

    async def fake_probe(_sandbox, _spec):
        return _probe()

    async def capture(context):
        return {"memory": context.messages[1]["content"]}

    setattr_facade(monkeypatch, "backend.agents.bioinformatics_agent", "CheckpointManager", Checkpoint)
    monkeypatch.setattr(context_module, "probe_kernel", fake_probe)
    monkeypatch.setattr(executor_loop, "run_turn_loop", capture)
    result = await agent.run_autonomous_analysis(
        state, "run", max_steps=1, resume_from_checkpoint=False,
    )
    assert "finding-1" in result["memory"] and "handoff-1" in result["memory"]
    return result["memory"]


@pytest.mark.asyncio
async def test_results_only_scrub_keeps_memory_fields():
    from backend.services.adata_checkpoints import scrub_runtime_dependent_state

    state = _state("scrub")
    payload = scrub_runtime_dependent_state(state.model_dump(mode="json"))
    restored = AnalysisState.model_validate(payload)
    assert restored.design_maps[0].object_name == "adata"
    assert restored.analysis_journal.handoffs[0].id == "handoff-1"
    assert restored.analysis_journal.processed_execution_ids == ["exec-1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("include_runtime", [False, True])
async def test_actual_export_import_keeps_maps_journal_and_findings(include_runtime, tmp_path, monkeypatch):
    from backend.config import get_session_dir, get_session_metadata_path
    from backend.routes.export_import import _build_session_tar, _import_tar_gz

    session_id = str(uuid.uuid4())
    get_session_dir(session_id).mkdir(parents=True, exist_ok=True)
    state = _state(session_id)
    source_memory = await _block(state, monkeypatch, tmp_path)
    get_session_metadata_path(session_id).write_text(
        json.dumps(state.model_dump(mode="json")), encoding="utf-8",
    )
    archive = tmp_path / f"memory-{include_runtime}.tar.gz"
    _build_session_tar(str(archive), session_id, include_runtime=include_runtime)
    shutil.rmtree(get_session_dir(session_id))
    imported = _import_tar_gz(str(archive), user_id="owner")
    assert imported.design_maps[0].object_name == "adata"
    assert imported.analysis_journal.handoffs[0].id == "handoff-1"
    assert imported.analysis_journal.objects["adata"].events[0].execution_id == "exec-1"
    assert imported.analysis_log[0].finding_records[0]["id"] == "finding-1"
    assert await _block(imported, monkeypatch, tmp_path) == source_memory


@pytest.mark.asyncio
async def test_first_injection_after_snapshot_restore_matches_source(tmp_path, monkeypatch):
    from backend.config import _config, get_session_dir
    from backend.services.round_snapshots.restore import restore_snapshot_into_new_session
    from backend.tests.test_round_snapshot_capture import _Sandbox, _Workflow, _seed_session, _state as seed_state
    from backend.services.round_snapshots.writer import capture_decision_snapshot
    from backend.constants import GATE_ROUND_WAIT

    monkeypatch.setattr(_config, "SNAPSHOT_DIR", tmp_path / "snapshots")
    source = "src-" + uuid.uuid4().hex[:12]
    digest = _seed_session(source, revision=71, round_number=1)
    workflow = _Workflow(_Sandbox(source, 71, digest, round_number=1))
    state = seed_state(source, round_number=1)
    source_state = _state(source)
    state.design_maps = source_state.design_maps
    state.analysis_journal = source_state.analysis_journal
    state.analysis_log = source_state.analysis_log
    snapshot = await capture_decision_snapshot(
        workflow, state, gate=GATE_ROUND_WAIT, workflow_state={"current_round": 1},
    )
    restored_id = await restore_snapshot_into_new_session(
        source_session_id=source, snapshot=snapshot, user_id="owner",
    )
    from backend.services.session_store import load_session_from_disk
    restored = load_session_from_disk(restored_id)
    assert restored is not None
    assert await _block(state, monkeypatch, tmp_path) == await _block(restored, monkeypatch, tmp_path)
    shutil.rmtree(get_session_dir(restored_id), ignore_errors=True)
