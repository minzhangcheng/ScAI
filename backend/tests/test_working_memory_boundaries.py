"""Cross-boundary regressions for observed memory versus retained evidence."""
import json
import uuid

import pytest

from backend.models.schemas import AnalysisState, AnalysisStep, CodeExecution, RoundResult
from backend.services.working_memory import design as design_module
from backend.services.working_memory.context import collect_prior_findings
from backend.services.working_memory.design import build_design_maps, specimen_token, verify_design_maps
from backend.services.working_memory.handoff import (
    MAX_HANDOFF_TOKENS, maybe_record_handoff, validate_handoff_payload,
)
from backend.services.working_memory.lineage import compute_kernel_diff, record_execution_lineage
from backend.services.working_memory.probe import (
    MARKER, MAX_JSON_CHARS, ProbeOutcome, build_probe_code, parse_working_memory_probe,
)
from backend.tests.test_working_memory_design_map import _state, _rec, _raw, _view, _map_id
from backend.tests.test_working_memory_diff_lineage import _obj, _probe, _receipt
from backend.tests.test_working_memory_handoff import _context
from backend.utils.context_budget import estimate_text_tokens


async def _verify(monkeypatch, state, records, maps):
    async def probe(*_args, **_kwargs):
        return ProbeOutcome("ok", probe={
            "complete": True,
            "design_views": [
                _view(_map_id(item), {sample: 2 for sample in item.sample_to_group},
                      object_name=item.object_name)
                for item in maps
            ],
        })
    monkeypatch.setattr(design_module, "probe_kernel", probe)
    return await verify_design_maps(state, records, maps, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["conflicting_groups", "contradictory_method"])
async def test_map_construction_conflict_cannot_be_verified_by_equal_counts(monkeypatch, problem):
    state = _state()
    raw = [_raw("A", mapping={"a1": "A", "a2": "A"}),
           _raw("B", mapping={"b1": "B", "b2": "B"})]
    if problem == "conflicting_groups":
        raw[1]["sample_to_group"]["a1"] = "B"
    else:
        raw[0]["method"] = "barcode_suffix"
    records = [_rec("A", "g-a"), _rec("B", "g-b")]
    maps = build_design_maps(state, raw, records, ["adata"])
    assert len(maps) == 1
    verified = await _verify(monkeypatch, state, records, maps)
    assert not verified[0].verified


def test_specimen_identity_is_stable_when_group_display_name_changes():
    group = _state().treatment_groups[0]
    token = specimen_token(group, 1)
    group.name = "Renamed treatment"
    assert specimen_token(group, 1) == token


@pytest.mark.asyncio
async def test_recognized_upload_tokens_cannot_swap_equal_sized_groups(monkeypatch):
    state = _state()
    a, b = state.treatment_groups
    wrong = {specimen_token(a, n): "B" for n in (1, 2)}
    wrong.update({specimen_token(b, n): "A" for n in (1, 2)})
    records = [_rec("A", "g-a"), _rec("B", "g-b")]
    maps = build_design_maps(state, [_raw("A", mapping=wrong), _raw("B", mapping=wrong)],
                             records, ["adata"])
    assert len(maps) == 1
    verified = await _verify(monkeypatch, state, records, maps)
    assert not verified[0].verified


@pytest.mark.parametrize("missing_side", ["before", "after"])
def test_partial_inventory_absence_does_not_prove_a_shape_write(missing_side):
    live = _probe([_obj()])
    missing = _probe([], complete=False)
    before, after = (missing, live) if missing_side == "before" else (live, missing)
    state = AnalysisState(user_id="u")
    diff = compute_kernel_diff(before, after)
    record_execution_lineage(state, _receipt("partial", diff), before, after)
    for lineage in state.analysis_journal.objects.values():
        assert lineage.last_fingerprint is None
        for event in lineage.events:
            assert not any("shape" in change for change in event.changes)
            assert event.observed != "complete"


def test_static_mention_of_a_non_live_object_does_not_create_lineage():
    state = AnalysisState(user_id="u")
    observed = _probe([_obj()])
    record_execution_lineage(
        state, _receipt("read", compute_kernel_diff(observed, observed)), observed, observed,
        mutators=[{"target": "ghost", "mutator": "log1p"}],
    )
    assert "ghost" not in state.analysis_journal.objects


@pytest.mark.parametrize("to_anndata", [False, True])
def test_rebinding_same_public_name_tracks_anndata_inventory_transition(to_anndata):
    ann = _obj()
    table = {"name": "adata", "kind": "dataframe", "shape": [10, 4],
             "complete": True, "object_token": "table"}
    before, after = (table, ann) if to_anndata else (ann, table)
    diff = compute_kernel_diff(_probe([before]), _probe([after]))
    assert (diff.created if to_anndata else diff.deleted) == ["adata"]
    state = AnalysisState(user_id="u")
    record_execution_lineage(state, _receipt("transition", diff), _probe([before]), _probe([after]))
    event = state.analysis_journal.objects["adata"].events[0]
    assert ("created" if to_anndata else "deleted object") in event.changes


def test_duplicate_finding_sources_never_mix_verified_status_with_new_citations():
    state = AnalysisState(user_id="u")
    state.round_results.append(RoundResult(
        round_number=1, bioinformatics_finding_records=[{
            "id": "shared", "text": "old accepted result", "evidence_status": "verified",
            "evidence_execution_ids": ["old"],
        }],
    ))
    state.analysis_log.append(AnalysisStep(
        step_number=1, step_type="report_findings", round_number=1,
        finding_records=[{
            "id": "shared", "text": "later unverified result", "evidence_status": "unverified",
            "evidence_execution_ids": ["new"],
        }],
    ))
    item = next(item for item in collect_prior_findings(state) if item["id"] == "shared")
    assert (item["evidence_status"], tuple(item["evidence_execution_ids"])) in {
        ("verified", ("old",)), ("unverified", ("new",)),
    }


def test_legacy_stage_findings_without_round_result_remain_recallable():
    from backend.services.working_memory.recall import recall_text
    state = AnalysisState(user_id="u")
    state.analysis_log.append(AnalysisStep(
        step_number=1, step_type="report_findings", findings=["legacy stage one finding"],
    ))
    records = collect_prior_findings(state)
    assert len(records) == 1 and records[0]["text"] == "legacy stage one finding"
    assert "legacy stage one finding" in recall_text(state, kind="finding", identifier=records[0]["id"])


@pytest.mark.asyncio
async def test_handoff_with_no_execution_does_not_borrow_prior_receipts():
    requests = []
    async def callback(request):
        requests.append(request)
        return {"items": []}
    context = _context(callback=callback)
    context.attempt_execution_ids = []
    context.analysis_log = []
    # Figure-followup may keep old receipts in the agent for recall.
    assert context.agent.code_history and context.analysis_state.code_history
    await maybe_record_handoff(context)
    assert len(requests) == 1 and requests[0]["receipts"] == []


def test_handoff_budget_counts_actual_citation_text():
    state = AnalysisState(user_id="u")
    ids = [str(uuid.uuid4()) for _ in range(12)]
    state.code_history = [CodeExecution(id=rid, code="pass") for rid in ids]
    items = validate_handoff_payload(
        {"items": [{"kind": "done", "text": "x" * 320, "execution_ids": ids} for _ in range(12)]},
        state=state, current_receipts=[],
    )
    serialized = json.dumps([item.model_dump(mode="json") for item in items], ensure_ascii=False)
    assert estimate_text_tokens(serialized) <= MAX_HANDOFF_TOKENS


def test_malformed_handoff_citation_container_is_rejected():
    assert validate_handoff_payload(
        {"items": [{"kind": "done", "text": "invalid", "execution_ids": 123}]},
        state=AnalysisState(user_id="u"), current_receipts=[],
    ) == []


def _generated_view(capsys, samples):
    import anndata
    import numpy as np
    adata = anndata.AnnData(np.zeros((len(samples), 1)))
    adata.obs["sample"] = samples
    spec = {"design_maps": [{
        "map_id": "map", "object_name": "adata", "data_type": "scRNA-seq",
        "sample_key": {"kind": "obs_column", "value": "sample"},
        "sample_to_group": {sample: "group" for sample in samples},
    }]}
    exec(build_probe_code(spec), {"adata": adata})
    output = capsys.readouterr().out
    line = next(line for line in output.splitlines() if line.startswith(MARKER))
    return line[len(MARKER):], json.loads(line[len(MARKER):])


def test_generated_probe_caps_flat_design_views_too(capsys):
    text, payload = _generated_view(capsys, [f"sample_{i:05d}" for i in range(12000)])
    assert len(text) <= MAX_JSON_CHARS
    assert not payload["complete"]


def test_probe_preserves_sample_identity_separately_from_display_bounds(capsys):
    samples = ["same-prefix-" + "x" * 210 + suffix for suffix in ("a", "b")]
    _text, payload = _generated_view(capsys, samples)
    view = next(view for view in payload["design_views"] if view["map_id"] == "map")
    assert not view.get("complete", True) or set(view["samples"]) == set(samples)


def test_parser_does_not_accept_missing_object_detail_as_complete_inventory():
    payload = _probe([]).probe
    payload["object_names"] = ["adata"]
    parsed = parse_working_memory_probe(MARKER + json.dumps(payload))
    assert parsed is None or not parsed["complete"]


# Draft targeted final-review regressions; append/adapt after coder is idle.

def test_probe_rejects_non_object_inventory_before_cross_field_checks():
    payload = _probe([]).probe
    payload['object_names'] = ['adata']
    payload['objects'] = [None]
    assert parse_working_memory_probe(MARKER + json.dumps(payload)) is None


def test_generated_probe_bounds_long_public_names(capsys):
    namespace = {f'public_{i:03d}_' + 'x' * 400: 1 for i in range(512)}
    exec(build_probe_code(), namespace)
    output = capsys.readouterr().out
    text = next(line[len(MARKER):] for line in output.splitlines() if line.startswith(MARKER))
    assert len(text) <= MAX_JSON_CHARS
    payload = parse_working_memory_probe(MARKER + text)
    assert payload is not None and not payload['complete']


def test_kernel_design_summary_counts_specimens_not_cells():
    from backend.models.schemas import DesignMap
    from backend.services.working_memory.context import render_kernel_lines
    state = AnalysisState(user_id='u')
    design = DesignMap(object_name='adata', data_type='scRNA-seq',
                       sample_key={'kind': 'obs_column', 'value': 'sample'},
                       sample_to_group={'s1': 'g-a', 's2': 'g-a'}, verified=True)
    state.design_maps = [design]
    obj = _obj()
    obj['design_views'] = [_view(_map_id(design), {'s1': 3, 's2': 7})]
    text = '\n'.join(render_kernel_lines(state, _probe([obj])))
    assert 'samples per group=g-a=2' in text
    assert 's1=3' in text and 's2=7' in text


def test_unobserved_event_does_not_supersede_an_actual_write():
    from backend.models.schemas import KernelWriteEvent, ObjectLineage
    from backend.services.working_memory.context import render_lineage_lines
    state = AnalysisState(user_id='u')
    state.analysis_journal.objects['adata'] = ObjectLineage(events=[
        KernelWriteEvent(execution_id='real', object_name='adata',
                         targets=['adata:object'], changes=['created'], observed='complete'),
        KernelWriteEvent(execution_id='unknown', object_name='adata', targets=[],
                         changes=['effect unobserved'], observed='partial'),
    ], latest_execution_id='real')
    lines = render_lineage_lines(state)
    actual = next(line for line in lines if '← real ' in line)
    assert 'latest write' in actual
    assert not any('unknown' in line and 'latest write' in line for line in lines)


def test_probe_accepts_its_own_omitted_anndata_detail(capsys):
    import anndata
    import numpy as np
    from backend.services.working_memory.probe import MAX_ANNDATA_DETAIL
    adata = anndata.AnnData(np.zeros((2, 2)))
    namespace = {f'adata_{i:03d}': adata for i in range(MAX_ANNDATA_DETAIL + 1)}
    exec(build_probe_code(), namespace)
    payload = parse_working_memory_probe(capsys.readouterr().out)
    assert payload is not None and not payload['complete']
    assert len(payload['object_names']) == MAX_ANNDATA_DETAIL + 1
    assert any(obj.get('detail_omitted') for obj in payload['objects'])


def test_vectorized_sample_views_preserve_first_seen_identity_and_row_caps(capsys):
    import hashlib
    import anndata
    import numpy as np
    from backend.services.working_memory.probe import MAX_DESIGN_SAMPLES

    long_name = "x" * 301
    samples = [long_name] * 10 + [f"s{i}" for i in range(MAX_DESIGN_SAMPLES)] + ["s499", "s0"]
    groups = [f"g{i}" for i in range(10)] + ["repeat"] * (len(samples) - 10)
    adata = anndata.AnnData(np.zeros((len(samples), 1)))
    adata.obs["sample"] = samples
    adata.obs["group"] = groups
    spec = {"design_maps": [{"map_id": "map", "object_name": "adata",
                              "sample_key": {"kind": "obs_column", "value": "sample"}, "group_key": "group"}]}
    exec(build_probe_code(spec), {"adata": adata})
    output = capsys.readouterr().out
    payload = json.loads(next(line[len(MARKER):] for line in output.splitlines() if line.startswith(MARKER)))
    view = next(view for view in payload["design_views"] if view["map_id"] == "map")
    first = "sha256:" + hashlib.sha256(long_name.encode()).hexdigest()
    assert not view["complete"] and view["omitted_samples"] == 2
    assert view["samples"] == {first: 10, **{f"s{i}": 2 if i == 0 else 1 for i in range(499)}}
    assert view["sample_groups"][first] == [f"g{i}" for i in range(8)]
