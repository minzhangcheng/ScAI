"""Real-kernel working-memory probe and design-map integration."""
import pytest

from backend.models.schemas import AnalysisState, DesignMap, TreatmentGroup
from backend.services.working_memory.lineage import build_probe_spec
from backend.services.working_memory.probe import probe_kernel


@pytest.mark.asyncio
async def test_real_probe_inventory_fingerprint_and_design_view(sandbox):
    code = """
import anndata as ad
import numpy as np
import pandas as pd
adata = ad.AnnData(X=np.arange(120, dtype=float).reshape(20, 6))
adata.obs['sample'] = pd.Categorical(['s1'] * 10 + ['s2'] * 10)
adata.obs['group'] = pd.Categorical(['A'] * 20)
adata.obs['partition_A'] = pd.Categorical(['p1'] * 10 + ['p2'] * 10)
adata.obs_names = [f'cell{i}-{1 if i < 10 else 2}' for i in range(20)]
adata.layers['counts'] = adata.X.copy()
adata.uns['log1p'] = {'base': None}
adata.raw = adata.copy()
subset = adata[:5].copy()
table = pd.DataFrame({'v': [1, 2]}, index=['s1', 's2'])
array = np.zeros((3, 2))
"""
    result = await sandbox.execute(code, records_history=False, skip_safety_check=True)
    assert result.success, result.error

    state = AnalysisState(
        id="probe-integration", user_id="u",
        treatment_groups=[TreatmentGroup(id="g-a", name="A")],
        design_maps=[
            DesignMap(
                data_type="scRNA-seq", object_name="adata",
                sample_key={"kind": "obs_column", "value": "sample"},
                sample_to_group={"s1": "g-a", "s2": "g-a"},
                group_key="group",
            ),
            DesignMap(
                data_type="bulk RNA-seq", object_name="table",
                sample_key={"kind": "matrix_axis", "value": "rows"},
                sample_to_group={"s1": "g-a", "s2": "g-a"},
            ),
        ],
    )
    spec = build_probe_spec(state)
    outcome = await probe_kernel(sandbox, spec)
    assert outcome.ok, outcome.reason
    payload = outcome.probe
    names = set(payload["object_names"])
    assert {"adata", "subset", "table", "array"} <= names
    assert "_private" not in names
    adata = next(item for item in payload["objects"] if item["name"] == "adata")
    assert adata["shape"] == [20, 6]
    assert adata["complete"] is True
    assert "obs:sample" in adata["value_hashes"]
    assert "obs:partition_A" in adata["value_hashes"]
    assert adata["design_views"]
    bulk = next(item for item in payload["objects"] if item["name"] == "table")
    assert bulk["design_views"][0]["bulk_axis"] is True

    # A real in-place write is visible through the hash diff; it is a write,
    # not a replacement or a shape change.
    from backend.services.working_memory.lineage import compute_kernel_diff
    changed = await sandbox.execute(
        "adata.obs['sample'] = adata.obs['sample'].cat.rename_categories("
        "{'s1': 's1', 's2': 's3'})\nprint('changed')",
        records_history=False, skip_safety_check=True,
    )
    assert changed.success, changed.error
    after_probe = await probe_kernel(sandbox, spec)
    assert after_probe.ok
    diff = compute_kernel_diff(outcome, after_probe)
    assert "adata" in diff.changed_keys
    assert diff.changed_keys["adata"]
    assert diff.replaced == []

    from types import SimpleNamespace
    from backend.services.working_memory.context import build_memory_context_async
    memory = await build_memory_context_async(
        SimpleNamespace(
            sandbox=sandbox, _resolve_context_window=lambda: 1_000_000,
            COMPACT_TARGET_TOKENS=700_000,
        ),
        state, instruction="run", static_prompt="system",
        tool_schemas_json="[]", include_approved_plan=False,
        base_dynamic_context="data",
    )
    assert memory.budget.memory_budget > 0
    assert "adata" in memory.block and "Kernel state" in memory.block

    # Save/restore must not change the value-based fingerprint.
    from backend.utils.sandbox import LocalJupyterSandbox
    before = next(
        item for item in after_probe.probe["objects"] if item["name"] == "adata"
    )
    assert await sandbox.save_session()
    restored = LocalJupyterSandbox(
        session_id=sandbox.session_id,
        state_dir=str(sandbox.state_dir),
        working_dir=str(sandbox.working_dir),
    )
    await restored.start()
    try:
        outcome2 = await probe_kernel(restored, spec)
        assert outcome2.ok
        after = next(
            item for item in outcome2.probe["objects"] if item["name"] == "adata"
        )
        from backend.services.working_memory.probe import fingerprint_from_object
        assert fingerprint_from_object(before)["digest"] == fingerprint_from_object(after)["digest"]
    finally:
        await restored.stop(save=False)


@pytest.mark.asyncio
async def test_inventory_cap_counts_other_objects_and_omissions(sandbox):
    result = await sandbox.execute(
        "for i in range(513):\n    globals()[f'value_{i}'] = i\nprint('created')",
        records_history=False, skip_safety_check=True,
    )
    assert result.success, result.error
    outcome = await probe_kernel(sandbox, {"design_maps": [], "cluster_columns": {}})
    assert outcome.ok
    payload = outcome.probe
    assert len(payload["object_names"]) == 512
    assert payload["complete"] is False
    assert payload["omitted_object_count"] >= 1
    assert any(item["kind"] == "other" for item in payload["objects"])


@pytest.mark.asyncio
async def test_filter_without_design_map_retains_canonical_cohort_change(sandbox_with_adata, analysis_state):
    from backend.services.cohort_identity import probe_canonical_cohort, record_cohort_transition

    sb = sandbox_with_adata
    before = await probe_canonical_cohort(sb)
    result = await sb.execute("adata = adata[:7].copy()", records_history=False)
    assert result.success, result.error
    after = await probe_canonical_cohort(sb)
    probe = await probe_kernel(sb, {"design_maps": []})
    assert probe.ok and not probe.probe["design_views"]
    identity = record_cohort_transition(analysis_state, before, after)
    assert identity["parent_cohort_digest"] == before["cohort_digest"]
    assert identity["cohort_digest"] == after["cohort_digest"] != before["cohort_digest"]
    assert analysis_state.sandbox_state["cohort_transition_notice"]["reason"] == "canonical_cohort_changed"
