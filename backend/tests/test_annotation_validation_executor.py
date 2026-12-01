import json
import asyncio
import pytest
from types import SimpleNamespace
from backend.agents.bioinformatics_agent import BioinformaticsAgent

_SIG = {"id": 1, "n_obs": 100, "n_vars": 50, "obs_columns": ["leiden"],
        "cluster_counts": {"0": 60, "1": 40}, "layers": ["counts"], "x_id": 2,
        "x_sum": 10.0, "x_nnz": 80, "obs_hash": "h", "var_hash": "v",
        "layers_fingerprint": {"counts": {"sum": 10.0, "nnz": 80}}}
_META = {"var": "adata", "cluster_key": "leiden", "obs_columns": ["leiden"],
         "qc_like": [], "condition_like": [], "layers": ["counts"], "n_obs": 100, "n_vars": 50}


def _sig_for(code, mutated=False):
    s = dict(_SIG)
    if mutated:
        s["x_sum"] = 999.0
    return json.dumps(s)


class _Sandbox:
    def __init__(self, mutate_after=None):
        self.executed = []
        self._sig_calls = 0
        self._mutate_after = mutate_after  # iteration index after which signature changes

    async def execute(
        self, code, records_history=True, skip_safety_check=False, **_kwargs
    ):
        self.executed.append(code)
        if "'var'" in code:                       # introspection
            return SimpleNamespace(success=True, output=json.dumps(_META), error=None)
        if "_sig =" in code:                      # signature capture
            self._sig_calls += 1
            mutated = self._mutate_after is not None and self._sig_calls > self._mutate_after
            return SimpleNamespace(success=True, output=_sig_for(code, mutated), error=None)
        return SimpleNamespace(success=True, output="ran", error=None)  # validation code


def _agent(sandbox, chat_responses):
    a = BioinformaticsAgent.__new__(BioinformaticsAgent)
    a.sandbox = sandbox; a.session_id = "s"
    a._q = list(chat_responses)

    async def fake_chat(prompt, temperature=None):
        return a._q.pop(0)
    a.chat_without_history = fake_chat
    return a


@pytest.mark.asyncio
async def test_executor_aborts_on_first_iteration_mutation():
    # Signature changes after the first validation execution -> abort immediately.
    chat = [json.dumps({"code": "adata.X.data[:] = 0", "done": False}),
            json.dumps({"code": "print('should not run')", "done": False})]
    a = _agent(_Sandbox(mutate_after=1), chat)  # pre-sig is call 1; post first exec is call 2 -> mutated
    out = await a.validate_annotations_with_plan(
        validation_plan={"tasks": []}, annotations={"0": {}}, cluster_markers={"0": ["A"]},
        tissue="liver", organism="mouse", context=_META, max_iterations=5, timeout_seconds=30)
    assert out["status"] == "failed"
    assert any("invariant" in w.lower() for w in out["warnings"])
    assert not any("should not run" in c for c in a.sandbox.executed)  # loop aborted


class _StaticCheckSandbox(_Sandbox):
    """Records the static-check flag and refuses one harmless synthetic cell."""

    def __init__(self):
        super().__init__()
        self.submissions = []
        self._last_execution_reached_kernel = False

    async def execute(
        self, code, records_history=True, skip_safety_check=False, **_kwargs
    ):
        self.submissions.append((code, skip_safety_check))
        if not skip_safety_check and "BLOCKED_BY_GENERAL_STATIC_CHECK" in code:
            self._last_execution_reached_kernel = False
            return SimpleNamespace(
                success=False,
                output="",
                error="Code execution blocked: synthetic static refusal",
            )
        self._last_execution_reached_kernel = True
        return await super().execute(
            code,
            records_history=records_history,
            skip_safety_check=skip_safety_check,
            **_kwargs,
        )


@pytest.mark.asyncio
async def test_model_validation_code_uses_general_static_check_and_keeps_observations():
    sandbox = _StaticCheckSandbox()
    unsafe = "rename = 'BLOCKED_BY_GENERAL_STATIC_CHECK'; print(adata_val.n_obs)"
    valid = "print(adata_val.obs.groupby('leiden').size())"
    a = _agent(sandbox, [
        json.dumps({"code": unsafe, "done": False}),
        json.dumps({"code": valid, "done": False}),
        json.dumps({
            "done": True,
            "validation_result": {
                "status": "completed",
                "summary": "Validated cluster sizes.",
                "cluster_results": {},
                "artifacts": [],
                "warnings": [],
            },
        }),
    ])

    out = await a.validate_annotations_with_plan(
        validation_plan={"tasks": []},
        annotations={"0": {}},
        cluster_markers={"0": ["A"]},
        tissue="liver",
        organism="mouse",
        context=_META,
        max_iterations=5,
        timeout_seconds=30,
    )

    model_submissions = [
        (code, skip) for code, skip in sandbox.submissions
        if code in {unsafe, valid}
    ]
    assert (unsafe, False) in model_submissions
    assert (valid, False) in model_submissions
    # Fixed Host cells are the only trusted submissions.
    assert all(
        skip is True
        for code, skip in sandbox.submissions
        if code not in {unsafe, valid}
    )
    # The refused cell never reached the kernel; the valid standalone cell did.
    assert not any("BLOCKED_BY_GENERAL_STATIC_CHECK" in code for code in sandbox.executed)
    assert valid in sandbox.executed
    observations = "\n".join(out.get("execution_observations") or [])
    assert "[rejected]" in observations
    assert "synthetic static refusal" in observations
    assert valid in observations
    assert out["status"] == "completed"
    # Host-owned signature capture and finally cleanup are still submitted on
    # the trusted path, outside the model text.
    assert any(
        "_sig =" in code and skip is True
        for code, skip in sandbox.submissions
    )
    assert (
        "globals().pop('adata_val', None)", True
    ) in sandbox.submissions


@pytest.mark.asyncio
async def test_executor_timeout_releases_validation_copy(monkeypatch):
    sandbox = _Sandbox()
    a = _agent(sandbox, [])

    async def slow_chat(prompt, temperature=None):
        await asyncio.sleep(1)

    a.chat_without_history = slow_chat
    original_wait_for = asyncio.wait_for
    observed_timeouts = []

    async def expire_request(awaitable, *, timeout):
        observed_timeouts.append(timeout)
        return await original_wait_for(awaitable, timeout=0.01)

    monkeypatch.setattr(asyncio, "wait_for", expire_request)
    out = await a.validate_annotations_with_plan(
        validation_plan={"tasks": []}, annotations={"0": {}}, cluster_markers={"0": ["A"]},
        tissue="liver", organism="mouse", context=_META,
        max_iterations=3, timeout_seconds=0.01,
    )

    assert out["status"] == "partial"
    assert out["warnings"] == ["timeout"]
    assert observed_timeouts == [600]
    assert "adata_val = adata.copy()" in sandbox.executed
    assert "globals().pop('adata_val', None)" in sandbox.executed
