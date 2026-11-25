"""Current and historical inventories must produce distinguishable planning evidence."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.agents.bioinformatics_agent import BioinformaticsAgent
from backend.constants import PROFILED_OBJECTS_KEY
from backend.tests.test_phase2_plan_lifecycle import _PlanAgent, _state
from backend.services.working_memory.probe import MARKER
from backend.tests.test_working_memory_probe import _object, _payload


@pytest.mark.asyncio
async def test_planning_observes_the_kernel_before_describing_profiled_objects():
    prompts = []
    for present in [False, True]:
        state = _state()
        state.sandbox_state = {PROFILED_OBJECTS_KEY: ["adata_probe_test"]}
        state.runtime_restore_status = "complete"
        agent = _PlanAgent()
        observed = [_object(name="adata_probe_test")] if present else []
        agent.sandbox = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(
            error=None, output=MARKER + json.dumps(_payload(objects=observed)),
        )))
        async def supply_plan(prompt, *args, **kwargs):
            assert agent.sandbox.execute.await_count >= 1, "observe kernel before asking planner"
            prompts.append(prompt)
            return {"body": "# Review the input\n\nInspect the available objects and perform QC.",
                    "cohort_declaration": {"scope": "full"}}
        agent._call_text_plan_json = supply_plan
        await BioinformaticsAgent._generate_text_analysis_plan(
            agent, state, pi_tasks=[], overview="", phase="exploration", planning_stage="stage1",
            previous_results={}, existing_plan=None,
        )
    assert all("adata_probe_test" in prompt for prompt in prompts)
    assert prompts[0] != prompts[1], "a historical object and an observed live object need different instructions"


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_group", [False, True])
async def test_binding_rechecks_the_planning_map_content_across_reload(replace_group):
    from backend.models.schemas import AnalysisPlan, AnalysisState
    from backend.services.plan_versions import bind_cohort_declaration
    from backend.tests.test_phase2_plan_lifecycle import _design_state

    state = _design_state()
    agent = _PlanAgent()
    agent.sandbox = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(
        error=None, output=MARKER + json.dumps(_payload(objects=[_object(name="adata")])),
    )))
    agent._call_text_plan_json = AsyncMock(return_value={
        "body": "# Review the input\n\nInspect QC and compare the retained samples.",
        "cohort_declaration": {"scope": "subset", "excluded_samples": ["Ctrl_1"]},
    })
    plan = await BioinformaticsAgent._generate_text_analysis_plan(
        agent, state, pi_tasks=[], overview="", phase="exploration", planning_stage="stage1",
        previous_results={}, existing_plan=None,
    )
    plan = AnalysisPlan.model_validate_json(plan.model_dump_json())
    state = AnalysisState.model_validate_json(state.model_dump_json())
    design = state.design_maps[0]
    replaced = dict(reversed(list(design.sample_to_group.items())))
    if replace_group:
        replaced["Ctrl_2"] = "Treatment_A"
    design.sample_to_group = replaced
    recorded = bind_cohort_declaration(
        state, plan, {"scope": "subset", "excluded_samples": ["Ctrl_1"]},
        actor="user", decision_id="check-the-current-map",
    )
    assert recorded.labels_verified is True
    assert recorded.labels_source_changed is replace_group


@pytest.mark.asyncio
async def test_pi_switches_the_source_between_drafting_and_binding():
    from backend.models.schemas import AdataLiveBindingRecord, AdataSourceSelection, AnalysisPlan
    from backend.services.plan_versions import bind_cohort_declaration
    from backend.tests.test_phase2_plan_lifecycle import _design_map, _design_state

    state = _design_state()
    state.design_maps.append(_design_map(object_name="paired", labels=["P01"], verified=True))
    state.adata_live_bindings.append(AdataLiveBindingRecord(
        binding_id="binding-paired", name="paired", anchor_name="anchor_paired",
        mode_created="live_binding", adata_lineage_id="lineage-paired", preparation_id="prep-paired",
    ))
    agent = _PlanAgent()
    agent.sandbox = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(
        error=None, output=MARKER + json.dumps(_payload(objects=[_object(name="adata"), _object(name="paired")])),
    )))
    agent._call_text_plan_json = AsyncMock(return_value={
        "body": "# Source selection\n\nInspect the input and compare the retained samples.",
        "cohort_declaration": {"scope": "full"},
    })
    plan = await BioinformaticsAgent._generate_text_analysis_plan(
        agent, state, pi_tasks=[], overview="", phase="exploration", planning_stage="stage1",
        previous_results={}, existing_plan=None,
    )
    prompt = agent._call_text_plan_json.await_args.args[0]
    assert "Ctrl_1" in prompt and "P01" not in prompt
    plan = AnalysisPlan.model_validate_json(plan.model_dump_json())
    plan.adata_source = AdataSourceSelection(mode="live_binding", live_binding_id="binding-paired")
    with pytest.raises(ValueError, match="unknown sample"):
        bind_cohort_declaration(state, plan, {"scope": "subset", "excluded_samples": ["Ctrl_1"]},
                                actor="user", decision_id="reviewed")
    record = bind_cohort_declaration(state, plan, {"scope": "subset", "excluded_samples": ["P01"]},
                                     actor="user", decision_id="reviewed")
    assert record.labels_verified is True and record.labels_source_changed is True
    projection, = state._bounded_cohort_projection()
    assert projection["labels_verified"] is True and projection["labels_source_changed"] is True


@pytest.mark.parametrize("modality", ["bulk RNA-seq", "scRNA-seq", None])
def test_stage_objectives_follow_the_observed_inputs(modality):
    from backend.models.schemas import DataFile

    state = _state()
    if modality:
        state.data_files = [DataFile(id="f", filename="input", file_path="/tmp/input", section="sequencing", data_type=modality)]
    agent = _PlanAgent()
    def objective(stage):
        context = agent._plan_shared_context(state, phase="exploration", planning_stage=stage, pi_tasks=[], overview="")
        return context.split("## Stage and observed modalities", 1)[1].split("\n## ", 1)[0].lower()
    first, second, full = (objective(stage) for stage in ("stage1", "stage2", "full"))
    assert "foundation" in first and "downstream" in second and "direction" in full
    if modality == "scRNA-seq":
        assert "cluster" in first and "annotat" in first
    elif modality == "bulk RNA-seq":
        assert "sample" in first and "cluster" not in first
    else:
        assert "this is a bulk-only design" not in first and "bulk foundation" not in first
