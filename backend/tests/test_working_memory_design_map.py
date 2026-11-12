"""Design-map construction, upload provenance and verification tests."""
from types import SimpleNamespace

import pytest

from backend.models.schemas import (
    AnalysisState, DataFile, DesignMap, SampleCountRecord, TreatmentGroup,
)
from backend.services.working_memory import design as design_module
from backend.services.working_memory.design import (
    build_design_maps,
    host_specimen_bindings,
    specimen_token,
    verify_design_maps,
)
from backend.services.working_memory.lineage import map_id_for_value
from backend.services.working_memory.probe import ProbeOutcome


def _state():
    a = TreatmentGroup(id="g-a", name="A", sample_count=2)
    b = TreatmentGroup(id="g-b", name="B", sample_count=2)
    return AnalysisState(
        id="design", user_id="u", treatment_groups=[a, b],
        data_files=[
            DataFile(filename="a1.h5ad", file_path="/u/a1.h5ad", section="sequencing",
                     data_type="scRNA-seq", group_id="g-a", sample_number=1),
            DataFile(filename="a2.h5ad", file_path="/u/a2.h5ad", section="sequencing",
                     data_type="scRNA-seq", group_id="g-a", sample_number=2),
            DataFile(filename="b1.h5ad", file_path="/u/b1.h5ad", section="sequencing",
                     data_type="scRNA-seq", group_id="g-b", sample_number=1),
            DataFile(filename="b2.h5ad", file_path="/u/b2.h5ad", section="sequencing",
                     data_type="scRNA-seq", group_id="g-b", sample_number=2),
        ],
    )


def _rec(group_name, group_id, detected=2):
    return SampleCountRecord(
        group_id=group_id, group_name=group_name, section="sequencing",
        data_type="scRNA-seq", detected_count=detected,
        method="obs_column:sample",
    )


def _raw(group_name, method="obs_column:sample", sample_key=None, mapping=None,
         object_name="adata", group_key=None):
    return {
        "group_name": group_name, "data_type": "scRNA-seq",
        "detected_count": 2, "method": method,
        "object_name": object_name,
        "sample_key": sample_key or {"kind": "obs_column", "value": "sample"},
        "sample_to_group": mapping or {"s1": group_name, "s2": group_name},
        "group_key": group_key,
    }


def _view(map_id, samples, groups=None, object_name="adata"):
    return {
        "map_id": map_id, "object_name": object_name,
        "matched_by": "named_object", "measurable": True, "samples": samples,
        "sample_groups": groups or {},
    }


def _map_id(item):
    return map_id_for_value({
        "data_type": item.data_type, "object_name": item.object_name,
        "sample_key": item.sample_key, "group_key": item.group_key,
    })


def test_builds_all_three_key_kinds_and_merges_group_records():
    state = _state()
    raw = [
        _raw("A", mapping={"s1": "A", "s2": "A"}),
        _raw("B", mapping={"s3": "B", "s4": "B"}),
    ]
    maps = build_design_maps(state, raw, [_rec("A", "g-a"), _rec("B", "g-b")], ["adata"])
    assert len(maps) == 1
    merged = maps[0]
    assert merged.sample_key == {"kind": "obs_column", "value": "sample"}
    assert set(merged.sample_to_group.values()) == {"g-a", "g-b"}

    barcode = _raw(
        "A", method="barcode_suffix",
        sample_key={"kind": "barcode_suffix", "value": "-"},
        mapping={"s1": "A", "s2": "A"},
    )
    barcode_maps = build_design_maps(
        state, [barcode], [_rec("A", "g-a")], ["adata"],
    )
    assert barcode_maps and barcode_maps[0].sample_key["kind"] == "barcode_suffix"

    bulk = _raw(
        "A", method="matrix_columns",
        sample_key={"kind": "matrix_axis", "value": "columns"},
        mapping={"s1": "A", "s2": "A"}, object_name="bulk",
    )
    bulk_maps = build_design_maps(state, [bulk], [_rec("A", "g-a")], ["bulk"])
    assert bulk_maps and bulk_maps[0].sample_key["value"] == "columns"


def test_tool_schema_exposes_group_key_and_large_map_is_not_truncated():
    from backend.agents.bioinformatics.tool_schemas import REGISTER_SAMPLE_COUNTS_TOOL
    props = REGISTER_SAMPLE_COUNTS_TOOL["function"]["parameters"]["properties"]["records"]["items"]["properties"]
    assert "group_key" in props and "sample_key" in props
    from backend.agents.bioinformatics.profiling import _SYSTEM_PROMPT
    assert '{"kind":"obs_column","value":"<column name>"}' in _SYSTEM_PROMPT
    state = _state()
    mapping = {f"sample_{i}": "A" for i in range(300)}
    raw = [_raw("A", mapping=mapping)]
    maps = build_design_maps(state, raw, [_rec("A", "g-a", detected=300)], ["adata"])
    assert len(maps) == 1
    assert len(maps[0].sample_to_group) == 300


def test_undetermined_or_unknown_group_produces_no_map_or_invalid_map():
    state = _state()
    undetermined = _raw("A")
    maps = build_design_maps(
        state, [undetermined], [_rec("A", "g-a", detected=0)], ["adata"],
    )
    assert maps == []
    unknown_group = _raw("A", mapping={"s1": "Missing"})
    assert build_design_maps(state, [unknown_group], [_rec("A", "g-a")], ["adata"]) == []


def test_upload_provenance_requires_exact_host_tokens_not_equal_counts():
    state = _state()
    state.data_files.append(DataFile(
        filename="a1.loom", file_path="/u/a1.loom", section="sequencing",
        data_type="scRNA-seq", group_id="g-a", sample_number=1,
    ))
    tokens = host_specimen_bindings(state, "scRNA-seq")
    assert len(tokens) == 4
    a1 = specimen_token(state.treatment_groups[0], 1)
    a2 = specimen_token(state.treatment_groups[0], 2)
    raw = [
        _raw("A", mapping={a1: "A", a2: "A"}),
    ]
    maps = build_design_maps(state, raw, [_rec("A", "g-a")], ["adata"])
    assert maps[0].source == "upload_records"

    subset = _raw("A", mapping={a1: "A"})
    subset_map = build_design_maps(
        state, [subset], [_rec("A", "g-a")], ["adata"],
    )[0]
    assert subset_map.source == "profiling"

    # Equal counts swapped assignment was not advertised as upload provenance
    # and verification must reject it against the exact host binding.
    swapped = DesignMap(
        data_type="scRNA-seq", object_name="adata",
        sample_key={"kind": "obs_column", "value": "sample"},
        sample_to_group={a1: "g-b", a2: "g-b"},
        source="upload_records",
    )
    outcome = ProbeOutcome("ok", probe={
        "probe_version": 1, "ok": True, "complete": True,
        "object_names": ["adata"], "objects": [],
        "design_views": [_view(_map_id(swapped), {a1: 5, a2: 5})],
        "omitted_object_count": 0, "truncated": False,
    })
    import asyncio

    async def fake_probe(_sandbox, _spec):
        return outcome

    original = design_module.probe_kernel
    design_module.probe_kernel = fake_probe
    try:
        verified = asyncio.run(verify_design_maps(
            state, [_rec("B", "g-b")], [swapped], None,
        ))
    finally:
        design_module.probe_kernel = original
    assert verified[0].verified is False
    assert "upload" in verified[0].evidence


def test_group_key_consistency_is_checked():
    state = _state()
    item = DesignMap(
        data_type="scRNA-seq", object_name="adata",
        sample_key={"kind": "obs_column", "value": "sample"},
        sample_to_group={"s1": "g-a"}, group_key="group",
    )
    bad_view = _view(_map_id(item), {"s1": 3}, {"s1": ["B"]})
    outcome = ProbeOutcome("ok", probe={
        "probe_version": 1, "ok": True, "complete": True,
        "object_names": ["adata"], "objects": [],
        "design_views": [bad_view], "omitted_object_count": 0, "truncated": False,
    })

    async def fake_probe(_sandbox, _spec):
        return outcome

    original = design_module.probe_kernel
    design_module.probe_kernel = fake_probe
    try:
        verified = __import__("asyncio").run(verify_design_maps(
            state, [_rec("A", "g-a", detected=1)], [item], None,
        ))
    finally:
        design_module.probe_kernel = original
    assert verified[0].verified is False


@pytest.mark.asyncio
async def test_named_view_unmeasurable_while_derived_view_is_measurable():
    state = _state()
    item = DesignMap(
        data_type="scRNA-seq", object_name="adata",
        sample_key={"kind": "obs_column", "value": "sample"},
        sample_to_group={"s1": "g-a"}, contributing_group_ids=["g-a"],
    )
    outcome = ProbeOutcome("ok", probe={
        "probe_version": 1, "ok": True, "complete": True,
        "object_names": ["adata", "subset"], "objects": [],
        "design_views": [
            dict(_view(_map_id(item), {}), measurable=False, object_name="adata"),
            _view(_map_id(item), {"s1": 3}, object_name="subset"),
        ],
        "omitted_object_count": 0, "truncated": False,
    })

    async def fake_probe(_sandbox, _spec):
        return outcome

    original = design_module.probe_kernel
    design_module.probe_kernel = fake_probe
    try:
        verified = await verify_design_maps(
            state, [_rec("A", "g-a", detected=1)], [item], None,
        )
    finally:
        design_module.probe_kernel = original
    assert verified[0].verified is False


@pytest.mark.asyncio
async def test_unrelated_object_groups_do_not_invalidate_a_valid_map():
    state = _state()
    state.treatment_groups.append(TreatmentGroup(id="g-c", name="C"))
    item = DesignMap(
        data_type="scRNA-seq", object_name="adata",
        sample_key={"kind": "obs_column", "value": "sample"},
        sample_to_group={"s1": "g-a"}, contributing_group_ids=["g-a"],
    )
    outcome = ProbeOutcome("ok", probe={
        "probe_version": 1, "ok": True, "complete": True,
        "object_names": ["adata"], "objects": [],
        "design_views": [_view(_map_id(item), {"s1": 1})],
        "omitted_object_count": 0, "truncated": False,
    })

    async def fake_probe(_sandbox, _spec):
        return outcome

    original = design_module.probe_kernel
    design_module.probe_kernel = fake_probe
    try:
        verified = await verify_design_maps(
            state,
            [_rec("A", "g-a", detected=1), _rec("C", "g-c", detected=5)],
            [item], None,
        )
    finally:
        design_module.probe_kernel = original
    assert verified[0].verified is True


@pytest.mark.asyncio
async def test_partial_probe_never_marks_map_verified():
    state = _state()
    item = DesignMap(
        data_type="scRNA-seq", object_name="adata",
        sample_key={"kind": "obs_column", "value": "sample"},
        sample_to_group={"s1": "g-a"}, contributing_group_ids=["g-a"],
    )
    outcome = ProbeOutcome("ok", probe={
        "probe_version": 1, "ok": True, "complete": False,
        "object_names": ["adata"], "objects": [],
        "design_views": [_view(_map_id(item), {"s1": 1})],
        "omitted_object_count": 1, "truncated": True,
    })

    async def fake_probe(_sandbox, _spec):
        return outcome

    original = design_module.probe_kernel
    design_module.probe_kernel = fake_probe
    try:
        verified = await verify_design_maps(
            state, [_rec("A", "g-a", detected=1)], [item], None,
        )
    finally:
        design_module.probe_kernel = original
    assert verified[0].verified is False
    assert "partial" in verified[0].evidence
