"""Detected replicate counts are resolved independently per modality."""
from backend.models.schemas import AnalysisState, SampleCountRecord


import backend.agents.bioinformatics_agent as bio_mod
from backend.models.schemas import DataFile, TreatmentGroup
from backend.services.sample_design import (
    SCRNA_MODALITY,
    has_replicated_condition_design,
    sequencing_design_instruction,
)


def _state_with(records, groups, files=()):
    state = AnalysisState(name="s", user_id="u")
    state.treatment_groups = list(groups)
    state.data_files = list(files)
    state.detected_sample_counts = list(records)
    return state


def _rec(group_id, group_name, section, data_type, detected, declared,
         method="obs_column:sample"):
    return SampleCountRecord(
        group_id=group_id, group_name=group_name, section=section,
        data_type=data_type, detected_count=detected, declared_count=declared,
        method=method, evidence="test", conflicts=detected != declared,
    )


def test_explicit_undetermined_record_does_not_fall_back_to_upload_numbers():
    """A failed measurement must outrank UI file numbering."""
    state = _state_with(
        records=[
            _rec(group_id, name, "sequencing", "scRNA-seq", 0, 3,
                 "undetermined")
            for group_id, name in (("g1", "Con"), ("g2", "DKO"))
        ],
        groups=[TreatmentGroup(id="g1", name="Con", sample_count=3),
                TreatmentGroup(id="g2", name="DKO", sample_count=3)],
        files=[
            DataFile(
                filename=f"{group_id}_{number}.h5ad",
                file_path=f"/{group_id}_{number}.h5ad",
                section="sequencing", data_type="scRNA-seq",
                group_id=group_id, sample_number=number,
            )
            for group_id in ("g1", "g2") for number in (1, 2, 3)
        ],
    )

    assert bio_mod._gate_samples_per_group_by_modality(state) == {
        "scRNA-seq": {},
    }
    assert has_replicated_condition_design(state, SCRNA_MODALITY) is False


def test_unreplicated_single_cell_design_is_a_pi_fact_not_a_host_decision():
    state = _state_with(
        records=[
            _rec(group_id, name, "sequencing", "scRNA-seq", 1, 3)
            for group_id, name in (("g1", "Con"), ("g2", "DKO"))
        ],
        groups=[TreatmentGroup(id="g1", name="Con", sample_count=3),
                TreatmentGroup(id="g2", name="DKO", sample_count=3)],
    )

    rendered = sequencing_design_instruction(state)
    assert "Single-cell independent-unit counts are" in rendered
    assert "Con=1" in rendered and "DKO=1" in rendered
    assert "PI must decide" in rendered
    assert "do not plan" not in rendered.lower()
    assert "blocked" not in rendered.lower()


import json
import pytest

from backend.utils.llm_client import ToolCall


class _FakeResult:
    def __init__(self, output="", error=None):
        self.output = output
        self.error = error


class _FakeSandbox:
    def __init__(self):
        self.calls = []

    async def execute(self, code, **kwargs):
        self.calls.append((code, kwargs))
        return _FakeResult(output="AnnData object with n_obs 8927")


class _FakeResponse:
    def __init__(self, tool_calls=None, content=""):
        self.tool_calls = tool_calls or []
        self.content = content
        # None here so profile_data exercises the hand-built assistant-message
        # fallback (the branch that needs json.dumps on call.arguments), the
        # same branch a plain OpenAI-compatible response takes in production.
        self.raw_assistant_message = None


@pytest.mark.asyncio
async def test_profile_data_registers_what_the_model_reports():
    """The loop's only job: run reads, then convert one tool call to records."""
    from backend.agents.bioinformatics.profiling import ProfilingMixin

    class Agent(ProfilingMixin):
        def __init__(self):
            self.sandbox = _FakeSandbox()
            self.model = "m"
            self.llm_client = self
            self.config = type("C", (), {"temperature": 0.2})()
            self.sent_messages = []
            self.stream_preferences = []
            self._responses = [
                _FakeResponse([ToolCall(id="c1", name="execute_code", arguments={
                    "code": "import scanpy as sc\nadata = sc.read_loom('Con.loom')",
                    "description": "load", "step_type": "technical",
                    "persistent_outputs": ["adata"],
                })]),
                _FakeResponse([ToolCall(id="c2", name="register_sample_counts",
                                        arguments={"records": [{
                                            "group_name": "Con",
                                            "data_type": "scRNA-seq",
                                            "detected_count": 1,
                                            "method": "obs_column:sample",
                                            "evidence": "1 unique value",
                                        }]})]),
            ]

        async def chat_with_tools(self, **kwargs):
            # Captured so the assistant-message fallback (Correction 2) can be
            # verified, not just exercised: a wrong key or a missing json.dumps
            # would otherwise fail nothing here.
            self.sent_messages.append(list(kwargs["messages"]))
            self.stream_preferences.append(kwargs.get("prefer_stream"))
            return self._responses.pop(0)

        def _validate_code(self, code):
            return True, ""

        async def _notify(self, kind, payload):
            return None

    state = AnalysisState(name="s", user_id="u")
    state.treatment_groups = [TreatmentGroup(id="g1", name="Con", sample_count=3)]

    agent = Agent()
    result = await agent.profile_data(state)

    assert result["status"] == "completed"
    assert result["objects"] == ["adata"]
    assert len(result["records"]) == 1
    record = result["records"][0]
    assert (record.group_id, record.detected_count, record.declared_count) == ("g1", 1, 3)
    assert record.conflicts is True
    assert agent.stream_preferences == [True, True]

    # Correction 2's fallback (raw_assistant_message is None on the fake): the
    # second call must have been handed the hand-built assistant entry from the
    # first response, with arguments re-serialized to a JSON string -- that
    # last detail is the whole point of the json.dumps on that path.
    replayed = agent.sent_messages[1]
    assistant_entries = [m for m in replayed if m.get("role") == "assistant"]
    assert len(assistant_entries) == 1
    assistant_entry = assistant_entries[0]
    assert assistant_entry["content"] == ""
    tool_calls_out = assistant_entry["tool_calls"]
    assert len(tool_calls_out) == 1
    call_out = tool_calls_out[0]
    assert call_out["id"] == "c1"
    assert call_out["type"] == "function"
    assert call_out["function"]["name"] == "execute_code"
    assert isinstance(call_out["function"]["arguments"], str)
    assert json.loads(call_out["function"]["arguments"]) == {
        "code": "import scanpy as sc\nadata = sc.read_loom('Con.loom')",
        "description": "load", "step_type": "technical",
        "persistent_outputs": ["adata"],
    }


@pytest.mark.asyncio
async def test_profile_data_reminds_the_model_before_ending_without_registration():
    """Ending the turn without register_sample_counts gets one nudge, not silence."""
    from backend.agents.bioinformatics.profiling import ProfilingMixin

    class Agent(ProfilingMixin):
        def __init__(self):
            self.sandbox = _FakeSandbox()
            self.model = "m"
            self.llm_client = self
            self.config = type("C", (), {"temperature": 0.2})()
            self.sent_messages = []
            self._responses = [
                _FakeResponse([], "I inspected the files."),
                _FakeResponse([ToolCall(id="c2", name="register_sample_counts",
                                        arguments={"records": [{
                                            "group_name": "Con",
                                            "data_type": "scRNA-seq",
                                            "detected_count": 1,
                                            "method": "obs_column:sample",
                                            "evidence": "1 unique value",
                                        }]})]),
            ]

        async def chat_with_tools(self, **kwargs):
            self.sent_messages.append(list(kwargs["messages"]))
            return self._responses.pop(0)

        def _validate_code(self, code):
            return True, ""

        async def _notify(self, kind, payload):
            return None

    state = AnalysisState(name="s", user_id="u")
    state.treatment_groups = [TreatmentGroup(id="g1", name="Con", sample_count=3)]
    agent = Agent()
    result = await agent.profile_data(state)

    assert result["status"] == "completed"
    assert len(result["records"]) == 1
    reminder = agent.sent_messages[1]
    assert any(
        "register_sample_counts" in str(m.get("content") or "")
        for m in reminder if m.get("role") == "user"
    )


@pytest.mark.asyncio
async def test_profile_data_reports_incomplete_when_registration_never_happens():
    """A text-only pass must not look like a completed zero-record profile."""
    from backend.agents.bioinformatics.profiling import ProfilingMixin

    class Agent(ProfilingMixin):
        def __init__(self):
            self.sandbox = _FakeSandbox()
            self.model = "m"
            self.llm_client = self
            self.config = type("C", (), {"temperature": 0.2})()
            self.sent_messages = []
            self._responses = [
                _FakeResponse([], "I inspected the files."),
                _FakeResponse([], "I am done."),
            ]

        async def chat_with_tools(self, **kwargs):
            self.sent_messages.append(list(kwargs["messages"]))
            return self._responses.pop(0)

        def _validate_code(self, code):
            return True, ""

        async def _notify(self, kind, payload):
            return None

    state = AnalysisState(name="s", user_id="u")
    state.treatment_groups = [TreatmentGroup(id="g1", name="Con", sample_count=3)]
    agent = Agent()
    result = await agent.profile_data(state)

    assert result["status"] == "incomplete"
    assert result["records"] == []
    assert "register_sample_counts" in result["reason"]
    assert len(agent.sent_messages) == 2


@pytest.mark.asyncio
async def test_profile_data_gets_one_extra_turn_when_steps_are_exhausted():
    """Hitting MAX_PROFILING_STEPS without registration still gets one reminder turn."""
    from backend.agents.bioinformatics.profiling import (
        MAX_PROFILING_STEPS, ProfilingMixin,
    )

    class Agent(ProfilingMixin):
        def __init__(self):
            self.sandbox = _FakeSandbox()
            self.model = "m"
            self.llm_client = self
            self.config = type("C", (), {"temperature": 0.2})()
            self.sent_messages = []
            self._responses = [
                _FakeResponse([ToolCall(id=f"c{i}", name="execute_code", arguments={
                    "code": "print('inspect')", "description": "inspect",
                    "step_type": "technical", "persistent_outputs": [],
                })]) for i in range(MAX_PROFILING_STEPS + 1)
            ]

        async def chat_with_tools(self, **kwargs):
            self.sent_messages.append(list(kwargs["messages"]))
            return self._responses.pop(0)

        def _validate_code(self, code):
            return True, ""

        async def _notify(self, kind, payload):
            return None

    state = AnalysisState(name="s", user_id="u")
    state.treatment_groups = [TreatmentGroup(id="g1", name="Con", sample_count=3)]
    agent = Agent()
    result = await agent.profile_data(state)

    assert result["status"] == "incomplete"
    assert len(agent.sent_messages) == MAX_PROFILING_STEPS + 1
    final_messages = agent.sent_messages[-1]
    assert any(
        "register_sample_counts" in str(m.get("content") or "")
        for m in final_messages if m.get("role") == "user"
    )


@pytest.mark.asyncio
async def test_profile_data_retries_registration_when_a_group_name_is_unrecognized():
    """A group_name that matches no group must not silently succeed as "0
    records registered" -- the model is told which names it sent and which
    names exist, and gets another turn to correct it.
    """
    from backend.agents.bioinformatics.profiling import ProfilingMixin

    class Agent(ProfilingMixin):
        def __init__(self):
            self.sandbox = _FakeSandbox()
            self.model = "m"
            self.llm_client = self
            self.config = type("C", (), {"temperature": 0.2})()
            self.messages_seen = []
            self._responses = [
                _FakeResponse([ToolCall(id="c1", name="register_sample_counts",
                                        arguments={"records": [{
                                            "group_name": "Control",
                                            "data_type": "scRNA-seq",
                                            "detected_count": 1,
                                            "method": "obs_column:sample",
                                            "evidence": "1 unique value",
                                        }]})]),
            ]

        async def chat_with_tools(self, **kwargs):
            self.messages_seen.append(list(kwargs["messages"]))
            if self._responses:
                return self._responses.pop(0)
            return _FakeResponse()

        def _validate_code(self, code):
            return True, ""

        async def _notify(self, kind, payload):
            return None

    state = AnalysisState(name="s", user_id="u")
    state.treatment_groups = [TreatmentGroup(id="g1", name="Con", sample_count=3)]

    agent = Agent()
    result = await agent.profile_data(state)

    assert result["status"] == "failed"
    assert result["records"] == []

    reply = next(m for m in agent.messages_seen[1] if m.get("tool_call_id") == "c1")
    assert "Control" in reply["content"]
    assert "Con" in reply["content"]




_MINIMAL_PLAN_JSON = (
    '{"overview":"ok","steps":[{"id":1,"title":"Verify","method":'
    '"scanpy.read_h5ad","depends_on":[]}]}'
)


# Image observations: the upload's sample number describes the uploaded
# specimen, not necessarily every bar the picture prints. These tests run the
# real registration and real count derivation, then check all three outputs the
# design summary exposes: detected, declared and the conflict evidence.

from backend.agents.biochemistry_agent import BiochemistryAgent
from backend.agents.biochemistry_parts.image_measurements import register_rows
from backend.workflow.agent_nodes.modality_nodes import biochemistry_sample_counts


class _RegistrationAgent:
    # add_result is a pure append; the method needs no agent state.
    add_result = BiochemistryAgent.add_result


def _bio_image(filename, *, sample_number=None, group_id=None):
    return DataFile(
        filename=filename,
        file_path=f"/synthetic/{filename}",
        section="biochemistry",
        data_type="image",
        group_id=group_id,
        sample_number=sample_number,
    )


def _indicator_counts(state):
    return {
        record.group_id: record
        for record in biochemistry_sample_counts(state)
        if record.data_type == "indicator"
    }


@pytest.mark.asyncio
async def test_multi_group_mean_image_does_not_turn_an_upload_number_into_a_replicate():
    """A two-group means figure uploaded as sample 1 must not read as n=1."""
    state = _state_with(
        records=[],
        groups=[
            TreatmentGroup(id="g1", name="Con", sample_count=3),
            TreatmentGroup(id="g2", name="DKO", sample_count=3),
        ],
    )
    image = _bio_image("group_means.png", sample_number=1)

    await register_rows(_RegistrationAgent(), image, [
        {"indicator": "Relative Fe level", "value": 1.0, "group": "Con",
         "sample": None, "observation_unit": "summary"},
        {"indicator": "Relative Fe level", "value": 2.2, "group": "DKO",
         "sample": None, "observation_unit": "summary"},
    ], state)

    assert [row.sample_number for row in state.biochemistry_indicators] == [None, None]
    counts = _indicator_counts(state)
    for group_id in ("g1", "g2"):
        record = counts[group_id]
        assert record.detected_count == 0
        assert record.declared_count == 3
        assert record.conflicts is False
        assert "no sample_number" in record.evidence
    assert all(
        "several groups" in " ".join(row.provenance_notes)
        for row in state.biochemistry_indicators
    )


@pytest.mark.asyncio
async def test_single_group_summary_image_does_not_reuse_the_upload_number():
    """One group is not proof of one specimen: means/distributions are summaries."""
    state = _state_with(
        records=[],
        groups=[TreatmentGroup(id="g1", name="Con", sample_count=3)],
    )
    image = _bio_image("single_group_summary.png", sample_number=2, group_id="g1")

    await register_rows(_RegistrationAgent(), image, [
        {"indicator": "ALT", "value": 1.0, "group": "Con",
         "sample": "mean ± SEM", "observation_unit": "summary"},
        {"indicator": "AST", "value": 2.0, "group": "Con",
         "sample": None, "observation_unit": "summary",
         "value_description": "median and interquartile range from a violin plot"},
    ], state)

    assert [row.sample_number for row in state.biochemistry_indicators] == [None, None]
    record = _indicator_counts(state)["g1"]
    assert record.detected_count == 0
    assert record.declared_count == 3
    assert record.conflicts is False
    assert "no sample_number" in record.evidence
    assert all(
        "summary" in " ".join(row.provenance_notes)
        for row in state.biochemistry_indicators
    )


@pytest.mark.asyncio
async def test_sample_field_repeating_a_group_label_is_not_a_specimen():
    state = _state_with(
        records=[],
        groups=[TreatmentGroup(id="g1", name="Con", sample_count=1)],
    )
    await register_rows(
        _RegistrationAgent(),
        _bio_image("group_label_sample.png", sample_number=1, group_id="g1"),
        [{"indicator": "ALT", "value": 1.0, "group": "Con", "sample": "Con"}],
        state,
    )

    row = state.biochemistry_indicators[0]
    assert row.sample_number is None
    assert any("group label" in note for note in row.provenance_notes)
    assert _indicator_counts(state)["g1"].detected_count == 0


@pytest.mark.asyncio
async def test_two_independent_numbered_images_are_two_detected_samples():
    state = _state_with(
        records=[],
        groups=[TreatmentGroup(id="g1", name="Con", sample_count=3)],
    )
    for number in (1, 2):
        await register_rows(
            _RegistrationAgent(),
            _bio_image(f"sample_{number}.png", sample_number=number, group_id="g1"),
            [{"indicator": "ALT", "value": float(number), "group": None,
              "sample": None, "observation_unit": "individual"}],
            state,
        )

    record = _indicator_counts(state)["g1"]
    assert record.detected_count == 2
    assert record.declared_count == 3
    assert record.conflicts is True
    assert "2 distinct sample number(s)" in record.evidence
    assert [row.sample_number for row in state.biochemistry_indicators] == [1, 2]


@pytest.mark.asyncio
async def test_repeated_sample_number_counts_once():
    state = _state_with(
        records=[],
        groups=[TreatmentGroup(id="g1", name="Con", sample_count=1)],
    )
    for filename in ("repeat_a.png", "repeat_b.png"):
        await register_rows(
            _RegistrationAgent(),
            _bio_image(filename, sample_number=1, group_id="g1"),
            [{"indicator": "ALT", "value": 1.0, "group": None,
              "sample": None, "observation_unit": "individual"}],
            state,
        )

    record = _indicator_counts(state)["g1"]
    assert record.detected_count == 1
    assert record.declared_count == 1
    assert record.conflicts is False
    assert "1 distinct sample number(s)" in record.evidence
    assert [row.sample_number for row in state.biochemistry_indicators] == [1, 1]


@pytest.mark.asyncio
async def test_explicit_per_specimen_labels_are_counted_per_group():
    state = _state_with(
        records=[],
        groups=[
            TreatmentGroup(id="g1", name="Con", sample_count=3),
            TreatmentGroup(id="g2", name="DKO", sample_count=3),
        ],
    )
    await register_rows(_RegistrationAgent(), _bio_image("points.png"), [
        {"indicator": "Fe", "value": 1.0, "group": "Con", "sample": "Con_1",
         "observation_unit": "individual"},
        {"indicator": "Fe", "value": 2.0, "group": "Con", "sample": "Con_2",
         "observation_unit": "individual"},
        {"indicator": "Fe", "value": 3.0, "group": "DKO", "sample": "DKO_1",
         "observation_unit": "individual"},
        {"indicator": "Fe", "value": 4.0, "group": "DKO", "sample": "DKO_2",
         "observation_unit": "individual"},
    ], state)

    counts = _indicator_counts(state)
    assert counts["g1"].detected_count == 2
    assert counts["g2"].detected_count == 2
    assert counts["g1"].conflicts is True
    assert [row.sample_number for row in state.biochemistry_indicators] == [1, 2, 1, 2]


@pytest.mark.asyncio
async def test_declared_sample_number_still_wins_and_records_the_conflict():
    """The shared per-sample rule is unchanged: declared wins, conflict noted."""
    state = _state_with(
        records=[],
        groups=[TreatmentGroup(id="g1", name="Con", sample_count=1)],
    )
    await register_rows(
        _RegistrationAgent(),
        _bio_image("labeled.png", sample_number=1, group_id="g1"),
        [{"indicator": "ALT", "value": 1.0, "group": "Con", "sample": "2",
          "observation_unit": "individual"}],
        state,
    )

    row = state.biochemistry_indicators[0]
    assert row.sample_number == 1
    assert any("sample-number conflict" in note for note in row.provenance_notes)


@pytest.mark.asyncio
async def test_unstated_unit_row_is_not_given_the_uploaded_number():
    state = _state_with(
        records=[],
        groups=[TreatmentGroup(id="g1", name="Con", sample_count=3)],
    )
    await register_rows(
        _RegistrationAgent(),
        _bio_image("mixed.png", sample_number=1, group_id="g1"),
        [
            {"indicator": "ALT", "value": 1.0, "group": "Con", "sample": "Con_1",
             "observation_unit": "individual"},
            {"indicator": "AST", "value": 2.0, "group": None, "sample": None,
             "observation_unit": "unknown"},
        ],
        state,
    )

    labeled, unlabeled = state.biochemistry_indicators
    assert labeled.sample_number == 1
    assert unlabeled.sample_number is None
    assert any(
        "observation unit is not stated" in note
        for note in unlabeled.provenance_notes
    )
    assert _indicator_counts(state)["g1"].detected_count == 1


@pytest.mark.asyncio
async def test_single_group_mean_without_a_specimen_label_does_not_inherit_the_file_number():
    """A one-group bar chart is still a summary, not the uploaded specimen."""
    state = _state_with(
        records=[],
        groups=[TreatmentGroup(id="g1", name="Con", sample_count=3)],
    )
    await register_rows(
        _RegistrationAgent(),
        _bio_image("one_group_means.png", sample_number=1, group_id="g1"),
        [
            {"indicator": "ALT", "value": 1.0, "group": "Con", "sample": None,
             "observation_unit": "summary",
             "value_description": "bar height is the group mean"},
            # A model sometimes writes the bar's number into "sample"; the
            # explicit summary unit must still win over that token.
            {"indicator": "AST", "value": 2.0, "group": "Con", "sample": "1",
             "observation_unit": "summary"},
        ],
        state,
    )

    assert [row.sample_number for row in state.biochemistry_indicators] == [None, None]
    assert all(
        any("summary" in note for note in row.provenance_notes)
        for row in state.biochemistry_indicators
    )
    record = _indicator_counts(state)["g1"]
    assert record.detected_count == 0
    assert record.conflicts is False


@pytest.mark.asyncio
async def test_single_group_unknown_unit_does_not_inherit_the_file_number():
    """Missing and explicitly-unknown observation units are both conservative."""
    state = _state_with(
        records=[],
        groups=[TreatmentGroup(id="g1", name="Con", sample_count=3)],
    )
    await register_rows(
        _RegistrationAgent(),
        _bio_image("unknown_unit.png", sample_number=2, group_id="g1"),
        [
            {"indicator": "ALT", "value": 1.0, "group": "Con", "sample": None,
             "observation_unit": "unknown"},
            {"indicator": "AST", "value": 2.0, "group": "Con", "sample": None},
        ],
        state,
    )

    explicit, missing = state.biochemistry_indicators
    assert explicit.sample_number is None
    assert missing.sample_number is None
    assert any("explicitly unknown" in note for note in explicit.provenance_notes)
    assert any(
        "observation unit is not stated" in note
        for note in missing.provenance_notes
    )
    assert _indicator_counts(state)["g1"].detected_count == 0


@pytest.mark.asyncio
async def test_single_group_individual_reading_reuses_the_declared_number():
    """The explicit individual unit is what makes the single-sample reuse valid."""
    state = _state_with(
        records=[],
        groups=[TreatmentGroup(id="g1", name="Con", sample_count=3)],
    )
    await register_rows(
        _RegistrationAgent(),
        _bio_image("one_specimen.png", sample_number=2, group_id="g1"),
        [
            {"indicator": "ALT", "value": 1.0, "group": "Con", "sample": None,
             "observation_unit": "individual"},
        ],
        state,
    )

    assert [row.sample_number for row in state.biochemistry_indicators] == [2]
    assert all(
        any("single-sample image" in note for note in row.provenance_notes)
        for row in state.biochemistry_indicators
    )
    record = _indicator_counts(state)["g1"]
    assert record.detected_count == 1
    assert record.declared_count == 3
    assert record.conflicts is True


@pytest.mark.asyncio
async def test_multi_group_named_replicates_are_not_overwritten_by_the_file_number():
    """Each named specimen keeps its own label; the upload number is not copied."""
    state = _state_with(
        records=[],
        groups=[
            TreatmentGroup(id="g1", name="Con", sample_count=3),
            TreatmentGroup(id="g2", name="DKO", sample_count=3),
        ],
    )
    await register_rows(
        _RegistrationAgent(),
        _bio_image("two_group_points.png", sample_number=1),
        [
            {"indicator": "Fe", "value": 1.0, "group": "Con", "sample": "Con_2",
             "observation_unit": "individual"},
            {"indicator": "Fe", "value": 2.0, "group": "DKO", "sample": "DKO_3",
             "observation_unit": "individual"},
        ],
        state,
    )

    assert [row.sample_number for row in state.biochemistry_indicators] == [2, 3]
    assert all(
        any("cannot be copied" in note for note in row.provenance_notes)
        for row in state.biochemistry_indicators
    )
    counts = _indicator_counts(state)
    assert counts["g1"].detected_count == 1
    assert counts["g2"].detected_count == 1
    assert counts["g1"].declared_count == 3
    assert counts["g1"].conflicts is True


@pytest.mark.asyncio
async def test_one_group_named_individuals_keep_their_own_labels_over_the_file_number():
    state = _state_with(
        records=[],
        groups=[TreatmentGroup(id="g1", name="Con", sample_count=2)],
    )
    await register_rows(
        _RegistrationAgent(),
        _bio_image("one_group_replicates.png", sample_number=1, group_id="g1"),
        [
            {"indicator": "ALT", "value": 1.0, "group": "Con", "sample": "rep_2",
             "observation_unit": "individual"},
            {"indicator": "ALT", "value": 2.0, "group": "Con", "sample": "rep_4",
             "observation_unit": "individual"},
        ],
        state,
    )

    assert [row.sample_number for row in state.biochemistry_indicators] == [2, 4]
    assert _indicator_counts(state)["g1"].detected_count == 2


@pytest.mark.asyncio
async def test_unlabelled_row_in_a_named_figure_gets_no_file_number():
    """A file number must not bridge a named specimen and an unnamed row."""
    state = _state_with(
        records=[],
        groups=[TreatmentGroup(id="g1", name="Con", sample_count=2)],
    )
    await register_rows(
        _RegistrationAgent(),
        _bio_image("mixed_individuals.png", sample_number=1, group_id="g1"),
        [
            {"indicator": "ALT", "value": 1.0, "group": "Con", "sample": "rep_2",
             "observation_unit": "individual"},
            {"indicator": "AST", "value": 2.0, "group": "Con", "sample": None,
             "observation_unit": "individual"},
        ],
        state,
    )

    assert [row.sample_number for row in state.biochemistry_indicators] == [2, None]
    unnamed = state.biochemistry_indicators[1]
    assert any("names other specimens" in note for note in unnamed.provenance_notes)


def test_image_extraction_prompt_requires_an_explicit_observation_unit():
    from backend.agents.biochemistry_parts.prompts import (
        image_measurement_extraction_prompt,
    )

    prompt = image_measurement_extraction_prompt("figure.png", "visual analysis")
    assert "observation_unit" in prompt
    for unit in ("individual", "summary", "unknown"):
        assert unit in prompt
    assert "single bar can be a group mean" in prompt


@pytest.mark.asyncio
async def test_unlabelled_individual_points_do_not_share_the_upload_number():
    state = _state_with(records=[], groups=[TreatmentGroup(id="g1", name="Con", sample_count=3)])
    await register_rows(
        _RegistrationAgent(), _bio_image("points.png", sample_number=2, group_id="g1"),
        [{"indicator": "ALT", "value": v, "group": "Con", "observation_unit": "individual"}
         for v in (1.1, 2.3)], state,
    )
    assert [r.sample_number for r in state.biochemistry_indicators] == [None, None]
    assert _indicator_counts(state)["g1"].detected_count == 0

@pytest.mark.asyncio
async def test_sd_specimen_labels_and_summary_statistics_in_one_image():
    state = _state_with(records=[], groups=[TreatmentGroup(id="g1", name="Con", sample_count=5)])
    cases = [
        ("SD-1", "Reading for SD-1", "individual", 1),
        ("SD rat 2", "", "individual", 2),
        ("Mouse_SD3", "Mouse_SD3", "individual", 3),
        ("SEM-4", "", "individual", 4),
        ("STD-5", "", "individual", 5),
        ("SD-1", "SD-1 mean ± SD", "individual", None),
        ("Mouse_SD3 n=3", "", "individual", None),
        ("SD-1", "SD 0.5", "individual", None),
        ("SD=3", "", "individual", None),
        ("(SD)", "", "individual", None),
        ("SD 3", "", "individual", None),
        ("SD-1.5", "", "individual", None),
        ("SD.5", "", "individual", None),
        ("3", "n=3", "individual", None),
        ("SD-1", "标准差", "individual", None),
        ("SD-1", "", "summary", None),
    ]
    rows = [
        {"indicator": "ALT", "value": i, "group": "Con", "sample": label,
         "observation_unit": unit, "value_description": description}
        for i, (label, description, unit, _) in enumerate(cases, 1)
    ]
    await register_rows(_RegistrationAgent(), _bio_image("sd.png", sample_number=1, group_id="g1"), rows, state)
    assert [r.sample_number for r in state.biochemistry_indicators] == [case[3] for case in cases]
    assert _indicator_counts(state)["g1"].detected_count == 5
