"""Diff, write-event and superseded lineage rendering tests."""
from types import SimpleNamespace

from backend.models.schemas import AnalysisState, KernelDiff, MethodDecision
from backend.services.working_memory.context import render_lineage_lines
from backend.services.working_memory.lineage import (
    compute_kernel_diff,
    mark_run_start_uncertainty,
    record_execution_lineage,
)
from backend.services.working_memory.probe import ProbeOutcome


def _obj(name="adata", token="1", hash_value="a", complete=True, shape=None):
    return {
        "name": name, "kind": "anndata", "object_token": token,
        "shape": shape or [10, 4], "complete": complete,
        "key_sets": {"obs": ["sample", "leiden"], "var": [], "obsm": [],
                     "obsp": [], "uns": [], "layers": []},
        "scale_class": "normalized_continuous", "raw_present": False,
        "log1p_present": False,
        "value_hashes": {"obs:sample": hash_value, "obs:leiden": hash_value},
        "hash_complete": True, "design_views": [],
    }


def _probe(objects, complete=True):
    return ProbeOutcome("ok", probe={
        "probe_version": 1, "ok": True, "complete": complete,
        "object_names": [o["name"] for o in objects], "objects": objects,
        "design_views": [], "omitted_object_count": 0, "truncated": not complete,
    })


def _receipt(execution_id, diff=None):
    return SimpleNamespace(
        id=execution_id, round_number=1, kernel_diff=diff,
        execution_purpose="planned",
    )


def test_repeated_existing_key_writes_are_collapsed_but_retained():
    state = AnalysisState(user_id="u")
    before = _obj(hash_value="a")
    after1 = _obj(hash_value="b")
    diff1 = compute_kernel_diff(_probe([before]), _probe([after1]))
    record_execution_lineage(
        state, _receipt("e12", diff1), _probe([before]), _probe([after1]),
        purpose_text="leiden rewrite",
    )
    after2 = _obj(hash_value="c")
    diff2 = compute_kernel_diff(_probe([after1]), _probe([after2]))
    record_execution_lineage(
        state, _receipt("e15", diff2), _probe([after1]), _probe([after2]),
        purpose_text="leiden rewrite again",
    )
    state.method_decisions.append(MethodDecision(
        method="leiden", rationale="chosen resolution", execution_id="e15",
        claim_level="descriptive", diagnostics=["silhouette checked"],
    ))
    lines = render_lineage_lines(state)
    text = "\n".join(lines)
    assert "e15" in text and "latest write" in text
    assert "earlier writes (superseded)" in text and "e12" in text
    assert "method: leiden" in text and "chosen resolution" in text
    assert "silhouette checked" in text
    assert "print(" not in text


def test_read_only_execution_does_not_replace_latest_write_fingerprint():
    state = AnalysisState(user_id="u")
    before = _obj(hash_value="a")
    after = _obj(hash_value="b")
    diff = compute_kernel_diff(_probe([before]), _probe([after]))
    record_execution_lineage(state, _receipt("e1", diff), _probe([before]), _probe([after]))
    stored = state.analysis_journal.objects["adata"].last_fingerprint.digest
    same = _obj(hash_value="b")
    read_diff = compute_kernel_diff(_probe([same]), _probe([same]))
    record_execution_lineage(state, _receipt("e2", read_diff), _probe([same]), _probe([same]))
    assert state.analysis_journal.objects["adata"].last_fingerprint.digest == stored
    assert len(state.analysis_journal.objects["adata"].events) == 1


def test_shape_change_is_not_replacement_and_partial_never_deletes():
    before = _obj(shape=[10, 4])
    after = _obj(shape=[8, 4])
    diff = compute_kernel_diff(_probe([before]), _probe([after]))
    assert diff.replaced == []
    state = AnalysisState(user_id="u")
    record_execution_lineage(state, _receipt("e-shape", diff), _probe([before]), _probe([after]))
    assert any(
        "adata:shape" in event.targets
        for event in state.analysis_journal.objects["adata"].events
    )
    partial = _probe([], complete=False)
    unknown = ProbeOutcome("unknown", reason="probe failed")
    assert compute_kernel_diff(_probe([before]), partial).deleted == []
    assert compute_kernel_diff(_probe([before]), unknown).deleted == []
    assert compute_kernel_diff(_probe([before]), unknown).status == "unknown"


def test_same_shape_new_token_is_replacement():
    diff = compute_kernel_diff(
        _probe([_obj(token="1")]), _probe([_obj(token="2")]),
    )
    assert diff.replaced == ["adata"]


def test_diff_name_cap_marks_partial():
    created = [_obj(name=f"adata_{i:03d}", token=str(i)) for i in range(201)]
    diff = compute_kernel_diff(_probe([]), _probe(created))
    assert diff.truncated is True
    assert diff.status == "partial"
    assert len(diff.created) == 200


def test_partial_run_start_probe_marks_unconfirmed_even_if_digest_matches():
    state = AnalysisState(user_id="u")
    before = _obj()
    after = _obj(hash_value="b")
    diff = compute_kernel_diff(_probe([before]), _probe([after]))
    record_execution_lineage(state, _receipt("e1", diff), _probe([before]), _probe([after]))
    partial = _probe([dict(_obj(hash_value="b"), complete=False)], complete=False)
    mark_run_start_uncertainty(state, partial)
    lineage = state.analysis_journal.objects["adata"]
    assert lineage.unconfirmed is True
    assert lineage.unconfirmed_reason == "probe partial"


def test_missing_object_complete_probe_is_unconfirmed_not_deleted():
    state = AnalysisState(user_id="u")
    before = _obj()
    after = _obj(hash_value="b")
    diff = compute_kernel_diff(_probe([before]), _probe([after]))
    record_execution_lineage(state, _receipt("e1", diff), _probe([before]), _probe([after]))
    mark_run_start_uncertainty(state, _probe([], complete=True))
    assert state.analysis_journal.objects["adata"].unconfirmed is True


def test_processed_ids_and_old_events_are_not_evicted():
    state = AnalysisState(user_id="u")
    prev = _obj(hash_value="0")
    for index in range(300):
        current = _obj(hash_value=str(index + 1))
        diff = compute_kernel_diff(_probe([prev]), _probe([current]))
        record_execution_lineage(
            state, _receipt(f"e{index}", diff), _probe([prev]), _probe([current]),
        )
        prev = current
    journal = state.analysis_journal
    assert len(journal.processed_execution_ids) == 300
    assert journal.objects["adata"].events[0].execution_id == "e0"
    from backend.services.working_memory.recall import recall_text
    assert "e0" in recall_text(
        state, kind="journal", identifier="e0", current_receipts=[],
    )


def test_many_events_render_newest_first_with_history_index():
    from backend.services.working_memory.context import render_lineage_lines
    state = AnalysisState(user_id="u")
    prev = _obj(hash_value="0")
    for index in range(250):
        current = _obj(hash_value=str(index + 1))
        diff = compute_kernel_diff(_probe([prev]), _probe([current]))
        record_execution_lineage(
            state, _receipt(f"e{index}", diff), _probe([prev]), _probe([current]),
        )
        prev = current
    lines = render_lineage_lines(state)
    text = "\n".join(lines)
    assert "e249" in text
    assert "history index:" in text and "e0" in text
    assert text.index("e249") < text.index("history index:")


def test_before_probe_unknown_does_not_create_write_baseline():
    state = AnalysisState(user_id="u")
    unknown = ProbeOutcome("unknown", reason="transient probe failure")
    after = _probe([_obj(hash_value="a")])
    diff = compute_kernel_diff(unknown, after)
    record_execution_lineage(state, _receipt("e-unknown", diff), unknown, after)
    lineage = state.analysis_journal.objects["adata"]
    event = lineage.events[0]
    assert event.observed == "partial"
    assert event.fingerprint is None
    assert not any("created" in change or "shape" in change for change in event.changes)
    assert lineage.last_fingerprint is None


def test_replacement_and_scale_collections_are_capped():
    before = [_obj(name=f"adata_{i:03d}", token=str(i)) for i in range(201)]
    after = [_obj(name=f"adata_{i:03d}", token=str(i + 1000)) for i in range(201)]
    diff = compute_kernel_diff(_probe(before), _probe(after))
    assert diff.truncated is True
    assert diff.status == "partial"
    assert len(diff.replaced) == 200
