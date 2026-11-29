"""Offline regression tests for method-guidance pilot identity and recovery.

The tests call the real ``_generate`` and ``_score`` coroutines with synthetic
source logs, a fake OpenAI-compatible client, and an in-memory config.  They
never read real journals, secrets, or services.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import shutil
import sqlite3
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


SCRIPTS = Path(__file__).resolve().parent
DIMENSIONS = (
    "question_alignment",
    "observed_fact_use",
    "non_equivalent_method_distinction",
    "material_parameter_rationale",
    "assumptions_uncertainty_limitations",
    "executable_specificity",
)
BASE_PROMPT = (
    "Plan the analysis.\n\n"
    "## PI's Analysis Goals\nQuantify the requested groups.\n\n"
    "## Data Context\nbulk RNA-seq\n\n"
    "## Evidence Policy\nUse observed facts.\n"
)


def _load_module(name: str, filename: str) -> ModuleType:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def eval_manifest_module():
    if "eval_manifest" not in sys.modules:
        _load_module("eval_manifest", "eval_manifest.py")
    return sys.modules["eval_manifest"]


@pytest.fixture(scope="session")
def pilot_modules(eval_manifest_module):
    generate = _load_module(
        "pilot_generate_module", "evaluate-method-guidance-pilot.py"
    )
    score = _load_module(
        "pilot_score_module", "score-method-guidance-pilot.py"
    )
    return SimpleNamespace(
        generate=generate, score=score, manifest=eval_manifest_module
    )


def _ensure_package(monkeypatch, name: str) -> None:
    if name in sys.modules:
        return
    module = ModuleType(name)
    module.__path__ = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, name, module)


def _valid_review(score: int = 1) -> dict:
    return {
        "scores": {
            label: {dimension: score for dimension in DIMENSIONS}
            for label in ("A", "B")
        },
        "preference": "tie",
        "critical_regressions": {"A": [], "B": []},
        "rationale": "Synthetic review.",
        "uncertainties": [],
    }


def _install_backend_fakes(monkeypatch, pilot_modules):
    _ensure_package(monkeypatch, "backend")
    _ensure_package(monkeypatch, "backend.services")
    _ensure_package(monkeypatch, "backend.utils")

    class FakeResponse:
        def __init__(self, content: str, model: str) -> None:
            self.content = content
            self.model = model
            self.usage = {"total_tokens": 7}

    class FakeClient:
        calls: list[dict] = []

        def __init__(self, **kwargs) -> None:
            self.options = kwargs
            self.closed = False

        async def chat(self, **kwargs):
            type(self).calls.append(kwargs)
            if str(kwargs["model"]).startswith("pi-"):
                content = json.dumps(_valid_review())
            else:
                content = json.dumps(
                    {"steps": [{"id": 1, "title": "Synthetic step"}]}
                )
            return FakeResponse(content, str(kwargs["model"]))

        async def close(self) -> None:
            self.closed = True

    cards = ModuleType("backend.services.method_decision_cards")

    def build_planning_guidance_query(**kwargs):
        return "\n".join(
            f"{key}: {value}" for key, value in kwargs.items() if value
        )

    cards.build_planning_guidance_query = build_planning_guidance_query
    cards.search_cards = lambda query: [{"id": "card-1"}]
    cards.guidance_for_query = lambda query: "Synthetic unranked guidance."
    monkeypatch.setitem(
        sys.modules, "backend.services.method_decision_cards", cards
    )

    formatting = ModuleType("backend.utils.formatting")

    def safe_parse_json(text, default=None):
        try:
            return json.loads(text)
        except (TypeError, ValueError):
            return default

    formatting.safe_parse_json = safe_parse_json
    monkeypatch.setitem(sys.modules, "backend.utils.formatting", formatting)

    llm_client = ModuleType("backend.utils.llm_client")
    llm_client.OpenAICompatibleClient = FakeClient
    monkeypatch.setitem(sys.modules, "backend.utils.llm_client", llm_client)
    return FakeClient


def _config(
    *,
    generation_model: str = "bio-model",
    scoring_model: str = "pi-model",
    generation_prompt: str = "GENERATION SYSTEM PROMPT",
    scoring_prompt: str = "PI SYSTEM PROMPT",
) -> SimpleNamespace:
    return SimpleNamespace(
        models=SimpleNamespace(
            bioinformatics_model=generation_model,
            pi_model=scoring_model,
        ),
        temperatures=SimpleNamespace(bioinformatics=0.2, pi=0.3),
        prompts=SimpleNamespace(
            bioinformatics_prompt=generation_prompt,
            pi_prompt=scoring_prompt,
        ),
        api=SimpleNamespace(
            api_key="synthetic-key",
            llm_base_url=(
                "https://user:synthetic-userinfo@gateway.example.test/v1"
                "?token=signed#fragment"
            ),
            proxy_url=None,
            require_key=lambda: None,
        ),
    )


class Harness:
    def __init__(self, tmp_path: Path, pilot_modules, monkeypatch):
        self.tmp_path = tmp_path
        self.modules = pilot_modules
        self.monkeypatch = monkeypatch
        self.current_data = tmp_path / "current-data"
        self.legacy_data = tmp_path / "legacy-data"
        self.output_dir = tmp_path / "evidence"
        self.current_data.mkdir()
        self.legacy_data.mkdir()
        self.config = _config()
        monkeypatch.setattr(
            pilot_modules.generate,
            "CASES",
            (("case-01", "legacy", pilot_modules.score.LEGACY_SESSION_ID, 1),),
        )
        monkeypatch.setattr(
            pilot_modules.generate,
            "_load_config",
            lambda database, secret, output: self.config,
        )
        monkeypatch.setattr(
            pilot_modules.score,
            "_load_config",
            lambda database, secret, output: self.config,
        )
        self.fake_client = _install_backend_fakes(
            monkeypatch, pilot_modules
        )
        self.fake_client.calls.clear()
        self.write_source(BASE_PROMPT)

    def write_source(self, prompt: str) -> None:
        self.write_source_rows([prompt])

    def write_source_rows(self, prompts: list[str]) -> None:
        session = self.modules.score.LEGACY_SESSION_ID
        log_dir = self.legacy_data / "sessions" / session / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        rows = [
            {
                "timestamp": f"2026-08-31T00:00:0{index}Z",
                "agent": "bioinformatics",
                "interaction_type": "chat",
                "messages": [{"role": "user", "content": prompt}],
            }
            for index, prompt in enumerate(prompts)
        ]
        (log_dir / "llm.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )

    def args(self, *, resume: bool, case_limit: int = 0) -> SimpleNamespace:
        return SimpleNamespace(
            current_data=self.current_data,
            legacy_data=self.legacy_data,
            database=self.tmp_path / "config.db",
            secret_file=self.tmp_path / "secret.txt",
            output_dir=self.output_dir,
            source_commit="synthetic-source-commit",
            case_limit=case_limit,
            max_tokens=None,
            timeout=900.0,
            resume=resume,
        )

    def generate(self, *, resume: bool) -> None:
        asyncio.run(self.modules.generate._generate(self.args(resume=resume)))

    def score(self, *, resume: bool) -> None:
        asyncio.run(self.modules.score._score(self.args(resume=resume)))

    def snapshot(self, *paths: Path) -> dict:
        result = {}
        for path in paths:
            if path.is_file():
                result[path] = (
                    path.read_bytes(),
                    path.stat().st_mtime_ns,
                )
        return result

    def assert_preserved(self, snapshot: dict) -> None:
        for path, (data, mtime_ns) in snapshot.items():
            assert path.read_bytes() == data, f"{path} was overwritten"
            assert path.stat().st_mtime_ns == mtime_ns, f"{path} was touched"

    def pair_path(self, case_id: str = "case-01") -> Path:
        return self.output_dir / "pairs" / f"{case_id}.json"

    def mapping_path(self, case_id: str = "case-01") -> Path:
        return self.output_dir / "mapping" / f"{case_id}.json"

    def marker_path(self, case_id: str = "case-01") -> Path:
        return self.output_dir / "completed" / f"{case_id}.json"

    def score_path(self, case_id: str = "case-01") -> Path:
        return self.output_dir / "blind-scores" / f"{case_id}.json"

    def private_path(self) -> Path:
        return self.output_dir / "run.private.json"

    def public_path(self) -> Path:
        return self.output_dir / "run.json"

    def scoring_manifest_path(self) -> Path:
        return self.output_dir / "blind-review-run.json"

    def rewrite_private_without_case(self, case_id: str = "case-01") -> None:
        payload = json.loads(self.private_path().read_text(encoding="utf-8"))
        payload["cases"].pop(case_id, None)
        self.private_path().write_bytes(
            self.modules.manifest.json_bytes(payload)
        )

    def set_cases(self, cases: tuple) -> None:
        self.monkeypatch.setattr(self.modules.generate, "CASES", cases)


@pytest.fixture
def harness(tmp_path, pilot_modules, monkeypatch):
    return Harness(tmp_path, pilot_modules, monkeypatch)


def test_generate_score_and_both_resumes_add_no_calls(harness):
    harness.generate(resume=False)
    assert len(harness.fake_client.calls) == 2

    harness.score(resume=False)
    assert len(harness.fake_client.calls) == 3

    # Endpoint identity must not retain userinfo, signed query, or fragment.
    for path in (
        harness.private_path(),
        harness.public_path(),
        harness.scoring_manifest_path(),
        harness.score_path(),
    ):
        text = path.read_text(encoding="utf-8")
        assert "synthetic-userinfo" not in text
        assert "token=signed" not in text
        assert "#fragment" not in text
        assert "user:" not in text
        assert "https://gateway.example.test/v1" in text

    pair = harness.pair_path()
    mapping = harness.mapping_path()
    marker_path = harness.marker_path()
    private = harness.private_path()
    public = harness.public_path()
    score_file = harness.score_path()
    scoring_manifest = harness.scoring_manifest_path()
    created_at = json.loads(private.read_text(encoding="utf-8"))["created_at"]
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    public_manifest = json.loads(public.read_text(encoding="utf-8"))
    assert marker["generation_identity_sha256"] == public_manifest[
        "identity"
    ]["generation_identity_sha256"]
    assert "condition_by_label" not in marker
    assert "allocation" not in marker
    assert "condition_by_label" not in public_manifest
    before = harness.snapshot(
        pair, mapping, marker_path, private, public, score_file, scoring_manifest
    )

    harness.fake_client.calls.clear()
    harness.generate(resume=True)
    assert harness.fake_client.calls == []
    harness.assert_preserved(before)

    harness.fake_client.calls.clear()
    harness.score(resume=True)
    assert harness.fake_client.calls == []
    harness.assert_preserved(before)
    assert (
        json.loads(private.read_text(encoding="utf-8"))["created_at"]
        == created_at
    )


def test_scoring_reads_only_blinded_material_and_messages(harness):
    harness.generate(resume=False)
    pair = json.loads(harness.pair_path().read_text(encoding="utf-8"))
    for label in ("A", "B"):
        assert "prompt_sha256" not in pair["outputs"][label]
        assert "usage" not in pair["outputs"][label]
        assert "latency_ms" not in pair["outputs"][label]
        for attempt in pair["outputs"][label]["attempts"]:
            assert "prompt_sha256" not in attempt
            assert "usage" not in attempt
    # Remove every private mapping/manifest file before scoring.  The blind
    # side must still succeed from public pair/marker data only.
    shutil.rmtree(harness.output_dir / "mapping")
    harness.private_path().unlink()

    harness.fake_client.calls.clear()
    harness.score(resume=False)

    assert len(harness.fake_client.calls) == 1
    call = harness.fake_client.calls[0]
    assert [message["role"] for message in call["messages"]] == [
        "system",
        "user",
    ]
    assert call["messages"][0]["content"] == "PI SYSTEM PROMPT"
    user_prompt = call["messages"][1]["content"]
    assert harness.modules.score.RUBRIC in user_prompt
    assert "## Frozen planning request" in user_prompt
    assert "## Plan A" in user_prompt and "## Plan B" in user_prompt
    assert "condition_by_label" not in user_prompt
    assert "mapping" not in user_prompt.lower()
    assert BASE_PROMPT in user_prompt


@pytest.mark.parametrize("change", ["frozen_request", "plan", "model"])
def test_generation_conflicts_before_skip_or_rewrite(harness, change):
    harness.generate(resume=False)

    if change == "frozen_request":
        harness.write_source(BASE_PROMPT.replace("Quantify", "Compare"))
    elif change == "plan":
        payload = json.loads(
            harness.pair_path().read_text(encoding="utf-8")
        )
        payload["outputs"]["A"]["content"] += "\nChanged plan."
        harness.pair_path().write_text(
            json.dumps(payload), encoding="utf-8"
        )
    else:
        harness.config = _config(generation_model="bio-model-v2")

    # Baseline the on-disk state after the deliberate tamper so the test
    # proves the tampered bytes themselves are preserved.
    before = harness.snapshot(
        harness.pair_path(),
        harness.mapping_path(),
        harness.marker_path(),
        harness.private_path(),
        harness.public_path(),
    )

    harness.fake_client.calls.clear()
    with pytest.raises(harness.modules.manifest.ManifestConflict):
        harness.generate(resume=True)
    assert harness.fake_client.calls == []
    harness.assert_preserved(before)


@pytest.mark.parametrize("change", ["frozen_request", "plan", "model", "rubric"])
def test_scoring_conflicts_before_skip_or_metadata(harness, change):
    harness.generate(resume=False)
    harness.score(resume=False)

    if change == "frozen_request":
        harness.write_source(BASE_PROMPT.replace("Quantify", "Compare"))
    elif change == "plan":
        payload = json.loads(
            harness.pair_path().read_text(encoding="utf-8")
        )
        payload["outputs"]["B"]["content"] += "\nChanged plan."
        harness.pair_path().write_text(
            json.dumps(payload), encoding="utf-8"
        )
    elif change == "model":
        harness.config = _config(scoring_model="pi-model-v2")
    else:
        harness.monkeypatch.setattr(
            harness.modules.score,
            "RUBRIC",
            harness.modules.score.RUBRIC + "\nChanged rubric.",
        )

    # Baseline after the deliberate tamper: the tampered pair and every
    # existing scoring artifact must remain byte-for-byte intact.
    before = harness.snapshot(
        harness.pair_path(),
        harness.marker_path(),
        harness.score_path(),
        harness.scoring_manifest_path(),
    )

    harness.fake_client.calls.clear()
    with pytest.raises(harness.modules.manifest.ManifestConflict):
        harness.score(resume=True)
    assert harness.fake_client.calls == []
    harness.assert_preserved(before)


def test_partial_commit_recovers_from_complete_staging(harness):
    harness.generate(resume=False)
    pair_before = harness.pair_path().read_bytes()
    mapping_before = harness.mapping_path().read_bytes()
    created_at = json.loads(
        harness.private_path().read_text(encoding="utf-8")
    )["created_at"]

    # Simulate an interruption after the pair was published but before the
    # mapping, private record, and public marker.
    harness.marker_path().unlink()
    harness.mapping_path().unlink()
    harness.rewrite_private_without_case()

    harness.fake_client.calls.clear()
    harness.generate(resume=True)

    assert harness.fake_client.calls == []
    assert harness.pair_path().read_bytes() == pair_before
    assert harness.mapping_path().read_bytes() == mapping_before
    assert harness.marker_path().is_file()
    assert (
        json.loads(harness.private_path().read_text(encoding="utf-8"))[
            "created_at"
        ]
        == created_at
    )


def test_orphaned_pair_is_preserved_without_guessing(harness):
    harness.generate(resume=False)
    pair_before = harness.pair_path().read_bytes()
    harness.marker_path().unlink()
    harness.mapping_path().unlink()
    shutil.rmtree(harness.output_dir / ".staging")
    harness.rewrite_private_without_case()

    harness.fake_client.calls.clear()
    with pytest.raises(harness.modules.manifest.ManifestConflict):
        harness.generate(resume=True)
    assert harness.fake_client.calls == []
    assert harness.pair_path().read_bytes() == pair_before


def test_completed_generation_but_no_score_is_scored_once(harness):
    harness.generate(resume=False)
    assert len(harness.fake_client.calls) == 2
    assert not harness.scoring_manifest_path().exists()
    assert not harness.score_path().exists()

    harness.fake_client.calls.clear()
    harness.score(resume=False)
    assert len(harness.fake_client.calls) == 1
    assert harness.score_path().is_file()

    harness.fake_client.calls.clear()
    harness.score(resume=True)
    assert harness.fake_client.calls == []


def test_old_format_is_not_consumed_or_overwritten(harness):
    harness.output_dir.mkdir()
    old_run = {"evaluation": "method-guidance-b2"}  # no version/identity
    (harness.output_dir / "run.json").write_text(
        json.dumps(old_run), encoding="utf-8"
    )
    (harness.output_dir / "pairs").mkdir()
    (harness.output_dir / "mapping").mkdir()
    old_pair = harness.pair_path()
    old_pair.write_text('{"case_id": "case-01"}', encoding="utf-8")
    old_mapping = harness.mapping_path()
    old_mapping.write_text(
        '{"case_id": "case-01", "condition_by_label": {"A": "off"}}',
        encoding="utf-8",
    )
    before = harness.snapshot(
        harness.output_dir / "run.json", old_pair, old_mapping
    )

    with pytest.raises(harness.modules.manifest.ManifestConflict):
        harness.generate(resume=False)
    with pytest.raises(harness.modules.manifest.ManifestConflict):
        harness.score(resume=False)
    assert harness.fake_client.calls == []
    harness.assert_preserved(before)


def test_marker_without_run_proof_is_not_consumed(harness):
    harness.generate(resume=False)
    marker_payload = json.loads(
        harness.marker_path().read_text(encoding="utf-8")
    )
    marker_payload.pop("generation_identity_sha256")
    harness.marker_path().write_text(
        json.dumps(marker_payload), encoding="utf-8"
    )
    before = harness.snapshot(
        harness.pair_path(),
        harness.mapping_path(),
        harness.marker_path(),
        harness.private_path(),
        harness.public_path(),
    )

    harness.fake_client.calls.clear()
    with pytest.raises(harness.modules.manifest.ManifestConflict):
        harness.generate(resume=True)
    with pytest.raises(harness.modules.manifest.ManifestConflict):
        harness.score(resume=False)
    assert harness.fake_client.calls == []
    assert not harness.scoring_manifest_path().exists()
    harness.assert_preserved(before)


def test_version_mismatch_is_a_conflict(harness):
    harness.generate(resume=False)
    private = json.loads(
        harness.private_path().read_text(encoding="utf-8")
    )
    private["manifest_version"] = 999
    harness.private_path().write_bytes(
        harness.modules.manifest.json_bytes(private)
    )
    before = harness.snapshot(harness.private_path(), harness.pair_path())

    with pytest.raises(harness.modules.manifest.ManifestConflict):
        harness.generate(resume=True)
    harness.assert_preserved(before)


def test_concurrent_non_resume_generation_does_not_overwrite(harness):
    results: list[str] = []
    barrier = threading.Barrier(2)

    def worker() -> None:
        barrier.wait()
        try:
            harness.generate(resume=False)
        except harness.modules.manifest.ManifestConflict:
            results.append("conflict")

    first = threading.Thread(target=worker)
    second = threading.Thread(target=worker)
    first.start()
    second.start()
    first.join(timeout=30)
    second.join(timeout=30)

    assert not first.is_alive() and not second.is_alive()
    assert len(harness.fake_client.calls) == 2
    assert harness.pair_path().is_file()
    assert harness.marker_path().is_file()


def test_condition_order_uses_first_raw_digest_byte(pilot_modules):
    module = pilot_modules.generate
    for case_id in (
        "case-01",
        "case-02",
        "case-05",
        "case-10",
        "synthetic-odd",
        "synthetic-even",
    ):
        raw_first_byte = hashlib.sha256(
            f"{module.ORDER_SEED}:{case_id}".encode()
        ).digest()[0]
        expected = (
            ["off", "on"] if raw_first_byte % 2 == 0 else ["on", "off"]
        )
        assert module._condition_order(case_id) == expected


@pytest.mark.parametrize("change", ["model", "intervention"])
def test_cross_run_pair_and_marker_are_rejected_before_first_score(
    harness, change
):
    run_a = harness.output_dir
    config_a = harness.config
    cards = sys.modules["backend.services.method_decision_cards"]
    guidance_a = cards.guidance_for_query

    harness.generate(resume=False)

    if change == "model":
        harness.config = _config(generation_model="bio-model-other")
    else:
        cards.guidance_for_query = (
            lambda query: "Different synthetic unranked guidance."
        )
    run_b = harness.tmp_path / f"evidence-{change}"
    harness.output_dir = run_b
    harness.generate(resume=False)

    harness.config = config_a
    cards.guidance_for_query = guidance_a
    harness.output_dir = run_a

    public_a = json.loads((run_a / "run.json").read_text(encoding="utf-8"))
    public_b = json.loads((run_b / "run.json").read_text(encoding="utf-8"))
    digest_a = public_a["identity"]["generation_identity_sha256"]
    digest_b = public_b["identity"]["generation_identity_sha256"]
    assert digest_a != digest_b
    marker_b = json.loads(
        (run_b / "completed" / "case-01.json").read_text(encoding="utf-8")
    )
    assert marker_b["generation_identity_sha256"] == digest_b

    # Transplant a valid pair and its matching marker from the other run.
    shutil.copyfile(
        run_b / "pairs" / "case-01.json", run_a / "pairs" / "case-01.json"
    )
    shutil.copyfile(
        run_b / "completed" / "case-01.json",
        run_a / "completed" / "case-01.json",
    )
    before = harness.snapshot(
        harness.pair_path(),
        harness.marker_path(),
        harness.private_path(),
        harness.public_path(),
    )

    harness.fake_client.calls.clear()
    with pytest.raises(harness.modules.manifest.ManifestConflict):
        harness.score(resume=False)
    assert harness.fake_client.calls == []
    assert not harness.scoring_manifest_path().exists()
    assert not harness.score_path().exists()
    harness.assert_preserved(before)

    # The generation side must make the same run binding check before it
    # skips, repairs, or generates anything.
    harness.fake_client.calls.clear()
    with pytest.raises(harness.modules.manifest.ManifestConflict):
        harness.generate(resume=True)
    assert harness.fake_client.calls == []
    harness.assert_preserved(before)


@pytest.mark.parametrize("first_state", ["new", "recover"])
def test_later_case_conflict_blocks_early_generation_and_publication(
    harness, first_state
):
    session = harness.modules.score.LEGACY_SESSION_ID
    harness.set_cases(
        (
            ("case-01", "legacy", session, 1),
            ("case-02", "legacy", session, 2),
        )
    )
    harness.write_source_rows(
        [BASE_PROMPT, BASE_PROMPT.replace("Quantify", "Compare")]
    )
    harness.generate(resume=False)
    assert len(harness.fake_client.calls) == 4
    created_at = json.loads(
        harness.private_path().read_text(encoding="utf-8")
    )["created_at"]

    if first_state == "new":
        shutil.rmtree(harness.output_dir / ".staging" / "case-01")
        harness.pair_path("case-01").unlink(missing_ok=True)
        harness.mapping_path("case-01").unlink(missing_ok=True)
        harness.marker_path("case-01").unlink(missing_ok=True)
    else:
        harness.mapping_path("case-01").unlink(missing_ok=True)
        harness.marker_path("case-01").unlink(missing_ok=True)
    harness.rewrite_private_without_case("case-01")

    # Tamper the later case while its marker still records the old digest.
    pair_two = json.loads(
        harness.pair_path("case-02").read_text(encoding="utf-8")
    )
    pair_two["outputs"]["A"]["content"] += "\nTampered later case."
    harness.pair_path("case-02").write_text(
        json.dumps(pair_two), encoding="utf-8"
    )

    # Force a deferred public-manifest repair as well as the case work.
    harness.public_path().unlink()
    before = harness.snapshot(
        harness.pair_path("case-01"),
        harness.mapping_path("case-01"),
        harness.marker_path("case-01"),
        harness.pair_path("case-02"),
        harness.marker_path("case-02"),
        harness.private_path(),
        harness.public_path(),
    )

    harness.fake_client.calls.clear()
    with pytest.raises(harness.modules.manifest.ManifestConflict):
        harness.generate(resume=True)

    assert harness.fake_client.calls == []
    assert not harness.public_path().exists()
    assert not harness.mapping_path("case-01").exists()
    assert not harness.marker_path("case-01").exists()
    if first_state == "new":
        assert not harness.pair_path("case-01").exists()
    harness.assert_preserved(before)
    assert (
        json.loads(harness.private_path().read_text(encoding="utf-8"))[
            "created_at"
        ]
        == created_at
    )


def test_hidden_atomic_temp_files_are_preserved_not_consumed(harness):
    harness.output_dir.mkdir()
    top_level_temp = harness.output_dir / ".unproven.tmp"
    top_level_temp.write_bytes(b"foreign top-level temporary bytes")

    harness.generate(resume=False)
    assert len(harness.fake_client.calls) == 2
    assert (
        top_level_temp.read_bytes() == b"foreign top-level temporary bytes"
    )

    pair_temp = harness.output_dir / "pairs" / ".case-01.json.tmp-crash"
    marker_temp = (
        harness.output_dir / "completed" / ".case-01.json.tmp-crash"
    )
    pair_temp.write_bytes(b"foreign pair temporary bytes")
    marker_temp.write_bytes(b"foreign marker temporary bytes")

    harness.fake_client.calls.clear()
    harness.score(resume=False)
    assert len(harness.fake_client.calls) == 1
    assert pair_temp.read_bytes() == b"foreign pair temporary bytes"
    assert marker_temp.read_bytes() == b"foreign marker temporary bytes"

    score_temp = (
        harness.output_dir / "blind-scores" / ".case-01.json.tmp-crash"
    )
    score_temp.write_bytes(b"foreign score temporary bytes")

    harness.fake_client.calls.clear()
    harness.generate(resume=True)
    harness.score(resume=True)
    assert harness.fake_client.calls == []
    assert top_level_temp.read_bytes() == b"foreign top-level temporary bytes"
    assert pair_temp.read_bytes() == b"foreign pair temporary bytes"
    assert marker_temp.read_bytes() == b"foreign marker temporary bytes"
    assert score_temp.read_bytes() == b"foreign score temporary bytes"


def test_load_config_reads_database_read_only_without_evidence_snapshots(
    tmp_path, pilot_modules, monkeypatch
):
    database = tmp_path / "config.db"
    payload = {"synthetic": True}
    connection = sqlite3.connect(database)
    try:
        connection.execute(
            "CREATE TABLE app_meta (key TEXT PRIMARY KEY, value TEXT)"
        )
        connection.execute(
            "INSERT INTO app_meta VALUES (?, ?)",
            ("global_system_config", json.dumps(payload)),
        )
        connection.commit()
    finally:
        connection.close()
    database_before = database.read_bytes()
    secret = tmp_path / "secret.txt"
    secret.write_text("synthetic-secret\n", encoding="utf-8")

    output_dir = tmp_path / "evidence"
    output_dir.mkdir()
    sentinels = {
        output_dir / "config-snapshot.db": b"existing-generation-bytes",
        output_dir / "pi-config-snapshot.db": b"existing-scoring-bytes",
    }
    for path, data in sentinels.items():
        path.write_bytes(data)

    _ensure_package(monkeypatch, "backend")
    _ensure_package(monkeypatch, "backend.config")
    _ensure_package(monkeypatch, "backend.utils")
    config_module = ModuleType("backend.config._config")

    class FakeSystemConfig:
        @classmethod
        def model_validate(cls, value):
            assert value == payload
            return SimpleNamespace(
                api=SimpleNamespace(require_key=lambda: None)
            )

    config_module.SystemConfig = FakeSystemConfig
    monkeypatch.setitem(
        sys.modules, "backend.config._config", config_module
    )
    secret_module = ModuleType("backend.utils.secret_redaction")
    secret_module.open_system_config_payload = lambda value: value
    monkeypatch.setitem(
        sys.modules, "backend.utils.secret_redaction", secret_module
    )

    connections: list[tuple[str, object]] = []
    real_connect = sqlite3.connect

    def spy_connect(database_argument, *args, **kwargs):
        connections.append((database_argument, kwargs.get("uri")))
        return real_connect(database_argument, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", spy_connect)
    monkeypatch.setenv("SCAI_DATA_DIR", str(tmp_path / "data"))

    for loader in (
        pilot_modules.generate._load_config,
        pilot_modules.score._load_config,
    ):
        loader(database, secret, output_dir)

    assert len(connections) == 2
    for database_argument, uri in connections:
        assert uri is True
        assert database_argument.startswith("file:")
        assert database_argument.endswith("?mode=ro")
        assert database.resolve().as_uri() in database_argument
    for path, data in sentinels.items():
        assert path.read_bytes() == data
    assert database.read_bytes() == database_before


def test_resume_refuses_score_that_differs_from_the_recorded_model_response(harness):
    harness.generate(resume=False)
    harness.score(resume=False)
    payload = json.loads(harness.score_path().read_bytes())
    payload["review"]["preference"] = "B" if payload["review"]["preference"] == "A" else "A"
    harness.score_path().write_text(json.dumps(payload))
    baseline = harness.snapshot(harness.score_path(), harness.scoring_manifest_path())
    harness.fake_client.calls.clear()
    with pytest.raises(harness.modules.manifest.ManifestConflict):
        harness.score(resume=True)
    assert harness.fake_client.calls == []
    harness.assert_preserved(baseline)


def test_publication_reports_failed_directory_flush(tmp_path, eval_manifest_module, monkeypatch):
    import os
    import stat

    flush = os.fsync
    def fail_directory(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("directory flush failed")
        return flush(fd)

    monkeypatch.setattr(os, "fsync", fail_directory)
    with pytest.raises(OSError, match="directory flush failed"):
        eval_manifest_module.atomic_write_bytes(tmp_path / "case.json", b"{}")
