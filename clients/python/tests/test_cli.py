"""Focused contracts for the unified ``scai`` entry point."""

import importlib
import importlib.util
import re
import stat
from pathlib import Path

import pytest


def _load_cli():
    if importlib.util.find_spec("scai_client.cli") is None:
        pytest.fail("scai_client.cli is required for the unified entry point")
    return importlib.import_module("scai_client.cli")


def _parse(cli, *argv):
    return cli.build_parser().parse_args(list(argv))


def test_every_retained_subcommand_has_a_handler():
    cli = _load_cli()
    commands = (
        ["login"], ["new", "config.json"], ["list"], ["status", "s1"],
        ["watch", "s1"], ["start", "s1"], ["stop", "s1"],
        ["delete", "s1"], ["config", "s1"], ["artifacts", "s1"],
        ["import", "archive.tar.gz"], ["export", "s1"],
    )
    for argv in commands:
        assert callable(_parse(cli, *argv).handler), argv


def test_module_entrypoint_version_and_bare_invocation():
    cli = _load_cli()
    package = importlib.import_module("scai_client")
    root = Path(__file__).resolve().parents[3]
    constants = (root / "backend/constants.py").read_text()
    expected = re.search(r'^VERSION\s*=\s*["\']([^"\']+)', constants, re.MULTILINE)
    assert expected and package.__version__ == expected.group(1)
    with pytest.raises(SystemExit):
        cli.main([])


def test_stored_key_is_created_mode_0600(tmp_path, monkeypatch):
    _load_cli()
    credentials = importlib.import_module("scai_client.cli._credentials")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    path = credentials.write_key("scai_secret")
    assert path.read_text().strip() == "scai_secret"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_print_jwt_stores_nothing(tmp_path, monkeypatch, capsys):
    cli = _load_cli()
    commands = importlib.import_module("scai_client.cli.commands")
    credentials = importlib.import_module("scai_client.cli._credentials")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(
        commands,
        "login",
        lambda *_args, **_kwargs: {
            "access_token": "jwt-token",
            "username": "u",
            "role": "user",
            "status": "active",
        },
    )

    assert commands.cmd_login(
        _parse(cli, "login", "--username", "u", "--password", "p", "--print-jwt")
    ) == 0
    assert capsys.readouterr().out.strip() == "jwt-token"
    assert not credentials.key_path().exists()


def test_the_snapshot_listing_says_what_each_one_costs(capsys, monkeypatch):
    """An operator choosing what to give up is choosing by size.

    The table shipped without one. Running it against a real session made that
    obvious in a way reading it did not: a listing that ranks snapshots by what
    to drop first, and does not say what dropping any of them frees.

    The session total is printed separately because it is not the column's sum
    -- snapshots share a dump through one inode and share one copy of the
    inputs -- and it is the number that actually changes when one goes.
    """
    from scai_client.cli import commands

    listing = {
        "enabled": True,
        "bytes_total": 1_600_000_000,
        "snapshots": [
            {
                "snapshot_id": "r001-annotation-g106",
                "gate": "annotation_confirmation",
                "round": 1,
                "retention_rank": 1,
                "deletion_order": 2,
                "bytes_total": 1_297_980_839,
                "created_at": "2026-09-09T00:50:21+00:00",
            },
            {
                "snapshot_id": "r003-round-g140",
                "gate": "round_wait",
                "round": 3,
                "retention_rank": 4,
                "deletion_order": 1,
                "bytes_total": 20_000_000,
                "created_at": "2026-09-09T01:50:21+00:00",
            },
        ],
        "failed": [],
    }

    class _Client:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def list_snapshots(self, _session_id):
            return listing

    monkeypatch.setattr(commands, "_client", lambda _args: _Client())

    import argparse

    assert commands.cmd_snapshots(
        argparse.Namespace(action="list", session_id="s1", json=False),
    ) == 0

    out, err = capsys.readouterr()
    assert "SIZE" in out
    assert "1.2 GiB" in out
    assert "19.1 MiB" in out
    assert "1.5 GiB on disk for this session" in err


# --- watch exits on a question; answer sends the displayed choice -------------

def _question_status(**over):
    status = {
        "session_id": "s1",
        "status": "waiting_annotation",
        "run_state": "needs_decision",
        "blocking": {
            "answer_endpoint": "/api/session/s1/escalations/7/answer",
            "ids": {"escalation_id": 7, "gate_instance_id": "g1",
                    "question_revision": 2, "presentation_revision": 5},
            "hard_wait": False,
            "reasons": [{"code": "differs", "detail": "slide differs",
                         "requires_human": True}],
            "options": [{"label": "keep native", "action": "confirm_annotations",
                         "answer_body": {}},
                        {"label": "pick direction", "action": "direction",
                         "answer_body": {"direction": "left"}}],
            "question_text": "Which annotations should be used?",
            "context": {"secret_path": "/etc/passwd"},
        },
    }
    status.update(over)
    return status


class _FakeJob:
    def __init__(self, statuses, posts=None):
        self.statuses = list(statuses)
        self.posts = posts if posts is not None else []
        self.answered = []

    def status(self):
        return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]

    def current_question(self):
        blocking = self.status()["blocking"]
        question = dict(blocking, session_id="s1")
        for key, value in blocking.get("ids", {}).items():
            question[key] = value
        return question

    def answer_question(self, question, index, **kwargs):
        self.answered.append((question, index, kwargs))
        return {"accepted": True}


class _FakeClient:
    def __init__(self, job):
        self.job = job

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def get_job(self, _session_id):
        return self.job


def _args(**kw):
    import argparse
    base = dict(base_url="u", api_key="k", timeout=1, session_id="s1")
    base.update(kw)
    return argparse.Namespace(**base)


def test_watch_exits_on_question_and_prints_only_the_question(capsys, monkeypatch):
    from scai_client.cli import commands

    job = _FakeJob([_question_status()])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    monkeypatch.setattr(commands.time, "sleep", lambda _s: (_ for _ in ()).throw(
        AssertionError("must not keep polling")))

    assert commands.cmd_watch(_args(poll=1, watch_timeout=None)) == 3
    out, err = capsys.readouterr()
    assert "Which annotations should be used?" in err
    assert "slide differs" in err
    assert "[0] keep native" in err and "[1] pick direction" in err
    assert "/etc/passwd" not in err and "/etc/passwd" not in out


def test_watch_paused_exits_with_reason(capsys, monkeypatch):
    from scai_client.cli import commands

    job = _FakeJob([_question_status(status="paused", run_state="paused")])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    assert commands.cmd_watch(_args(poll=1, watch_timeout=None)) == 4
    _out, err = capsys.readouterr()
    assert "paused" in err


def test_watch_failed_and_legacy_stopped_exit_1(capsys, monkeypatch):
    from scai_client.cli import commands

    for payload in ({"status": "failed", "run_state": "failed", "error": "OOM"},
                    {"status": "stopped", "run_state": "stopped"}):
        monkeypatch.setattr(commands, "_client", lambda _a, p=payload: _FakeClient(_FakeJob([p])))
        assert commands.cmd_watch(_args(poll=1, watch_timeout=None)) == 1


def test_watch_completed_exits_0(monkeypatch):
    from scai_client.cli import commands

    job = _FakeJob([{"status": "completed", "run_state": "completed"}])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    assert commands.cmd_watch(_args(poll=1, watch_timeout=None)) == 0


# --- watch polls an armed timer; manual or revoked exits 3 --------------------

def _timed_status(**over):
    status = _question_status()
    status["blocking"].update({
        "requires_human": False,
        "requires_confirmation": False,
        "hard_wait": False,
        "timeout_source": "soft",
        "deadline_at": "2000-01-01T00:00:00+00:00",
    })
    status["blocking"].update(over)
    return status


def test_watch_polls_an_expired_armed_timer_until_completed(monkeypatch):
    from scai_client.cli import commands

    job = _FakeJob([
        _timed_status(),
        {"status": "completed", "run_state": "completed"},
    ])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    monkeypatch.setattr(commands.time, "sleep", lambda _s: None)

    assert commands.cmd_watch(_args(poll=1, watch_timeout=10)) == 0


@pytest.mark.parametrize("manual", [
    {"timeout_source": None, "deadline_at": None},
    {"timeout_source": "unknown"},
    {"timeout_source": None, "requires_human": True},
    {"deadline_at": None},
])
def test_watch_exits_3_when_an_armed_timer_turns_manual_or_is_revoked(
    capsys, monkeypatch, manual,
):
    from scai_client.cli import commands

    job = _FakeJob([_timed_status(), _timed_status(**manual)])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    monkeypatch.setattr(commands.time, "sleep", lambda _s: None)

    assert commands.cmd_watch(_args(poll=1, watch_timeout=10)) == 3
    _out, err = capsys.readouterr()
    assert "Which annotations should be used?" in err


def test_watch_applies_the_caller_timeout_while_a_timer_is_armed(monkeypatch):
    from scai_client.cli import commands

    job = _FakeJob([_timed_status()])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    monkeypatch.setattr(commands.time, "sleep", lambda _s: (_ for _ in ()).throw(
        AssertionError("must not sleep")))

    assert commands.cmd_watch(_args(poll=1, watch_timeout=0)) == 2


def test_watch_manual_question_exits_3_even_at_timeout_zero(monkeypatch):
    from scai_client.cli import commands

    job = _FakeJob([_question_status()])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    monkeypatch.setattr(commands.time, "sleep", lambda _s: (_ for _ in ()).throw(
        AssertionError("must not sleep")))

    assert commands.cmd_watch(_args(poll=1, watch_timeout=0)) == 3


def test_watch_infers_an_old_server_soft_deadline_without_timeout_source(capsys, monkeypatch):
    from scai_client.cli import commands

    first = _timed_status()
    first["blocking"].pop("timeout_source")
    job = _FakeJob([first, {"status": "completed", "run_state": "completed"}])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    monkeypatch.setattr(commands.time, "sleep", lambda _s: None)

    assert commands.cmd_watch(_args(poll=1, watch_timeout=10)) == 0
    _out, err = capsys.readouterr()
    assert "Waiting for server countdown." in err
    assert "soft" not in err


def test_watch_names_the_round_wait_countdown_without_internal_code(capsys, monkeypatch):
    from scai_client.cli import commands

    job = _FakeJob([
        _timed_status(timeout_source="round_wait"),
        {"status": "completed", "run_state": "completed"},
    ])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    monkeypatch.setattr(commands.time, "sleep", lambda _s: None)

    assert commands.cmd_watch(_args(poll=1, watch_timeout=10)) == 0
    _out, err = capsys.readouterr()
    assert "Waiting for round countdown." in err
    assert "round_wait" not in err


def test_watch_keeps_an_old_server_b5b_hard_prompt_manual(monkeypatch):
    from scai_client.cli import commands

    status = _timed_status(requires_confirmation=True)
    status["blocking"].pop("timeout_source")
    job = _FakeJob([status])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    monkeypatch.setattr(commands.time, "sleep", lambda _s: (_ for _ in ()).throw(
        AssertionError("must not sleep")))

    assert commands.cmd_watch(_args(poll=1, watch_timeout=10)) == 3


# --- repeated timer observations are announced once per distinct clock -------

def test_watch_reports_each_distinct_armed_timer_once(capsys, monkeypatch):
    from scai_client.cli import commands

    job = _FakeJob([
        _timed_status(ids={"presentation_revision": 1}),
        _timed_status(ids={"presentation_revision": 1}),
        _timed_status(ids={"presentation_revision": 2}),
        _timed_status(
            timeout_source="unattended",
            deadline_at="2000-01-01T00:05:00+00:00",
        ),
        {"status": "completed", "run_state": "completed"},
    ])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    monkeypatch.setattr(commands.time, "sleep", lambda _s: None)

    assert commands.cmd_watch(_args(poll=1, watch_timeout=10)) == 0
    _out, err = capsys.readouterr()
    # Same question/revision/source/deadline: announced once. A changed
    # source and deadline is a new observation and is announced again. The
    # output names the countdown, never the internal timer code.
    assert err.count("Waiting for decision countdown") == 2
    assert err.count("2000-01-01T00:00:00+00:00") == 2
    assert err.count("Waiting for unattended decision countdown") == 1
    assert "2000-01-01T00:05:00+00:00" in err
    assert "Waiting for soft timer" not in err
    assert "Waiting for unattended timer" not in err


def test_watch_reports_the_timer_again_after_leaving_it(capsys, monkeypatch):
    from scai_client.cli import commands

    waiting = {"status": "waiting_input", "run_state": "waiting_input", "blocking": None}
    job = _FakeJob([
        _timed_status(),
        waiting,
        _timed_status(),
        {"status": "completed", "run_state": "completed"},
    ])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    monkeypatch.setattr(commands.time, "sleep", lambda _s: None)

    assert commands.cmd_watch(_args(poll=1, watch_timeout=10)) == 0
    _out, err = capsys.readouterr()
    assert err.count("Waiting for decision countdown") == 2


def test_watch_no_consumer_asks_for_recovery_not_an_answer(capsys, monkeypatch):
    from scai_client.cli import commands

    status = _question_status()
    status["blocking"].update({
        "requires_human": False,
        "requires_confirmation": True,
        "hard_wait": True,
        "timeout_source": None,
        "deadline_at": None,
        "timer_unavailable": "no_consumer",
    })
    job = _FakeJob([status])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    monkeypatch.setattr(commands.time, "sleep", lambda _s: (_ for _ in ()).throw(
        AssertionError("must not keep polling")))

    assert commands.cmd_watch(_args(poll=1, watch_timeout=0)) == 3
    _out, err = capsys.readouterr()
    assert "Which annotations should be used?" in err
    assert "No workflow is running" in err
    assert "Open the session in the ScAI web interface" in err
    assert "Resume Analysis if offered" in err
    assert "then watch again" in err
    assert "Use Job.answer_question" not in err
    assert "explicit confirmation" in err


# --- cleanup pending exits 5; terminal and explicit pause keep precedence -----

def _assert_cleanup_explained(err):
    assert "still retrying to close the prior workflow" in err
    assert "Contact the administrator if this persists" in err
    assert "Resume" not in err and "resubmit" not in err.lower()


def test_watch_cleanup_pending_without_a_question_exits_5(capsys, monkeypatch):
    from scai_client.cli import commands

    job = _FakeJob([{"status": "cleanup_pending", "run_state": "cleanup_pending",
                     "blocking": None}])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    monkeypatch.setattr(commands.time, "sleep", lambda _s: (_ for _ in ()).throw(
        AssertionError("must not keep polling")))

    assert commands.cmd_watch(_args(poll=1, watch_timeout=0)) == 5
    _out, err = capsys.readouterr()
    _assert_cleanup_explained(err)


def test_watch_cleanup_pending_on_a_timed_question_exits_5(capsys, monkeypatch):
    from scai_client.cli import commands

    job = _FakeJob([_timed_status(timer_unavailable="cleanup_pending")])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    monkeypatch.setattr(commands.time, "sleep", lambda _s: (_ for _ in ()).throw(
        AssertionError("must not keep polling")))

    assert commands.cmd_watch(_args(poll=1, watch_timeout=0)) == 5
    _out, err = capsys.readouterr()
    _assert_cleanup_explained(err)
    assert "Deadline" not in err


def test_watch_terminal_failure_keeps_precedence_over_cleanup_pending(capsys, monkeypatch):
    from scai_client.cli import commands

    job = _FakeJob([{"status": "failed", "run_state": "cleanup_pending", "error": "OOM"}])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    monkeypatch.setattr(commands.time, "sleep", lambda _s: (_ for _ in ()).throw(
        AssertionError("must not keep polling")))

    assert commands.cmd_watch(_args(poll=1, watch_timeout=0)) == 1
    _out, err = capsys.readouterr()
    assert "failed: OOM" in err
    assert "cleanup" not in err.lower()


def test_watch_explicit_pause_keeps_precedence_over_cleanup_pending(capsys, monkeypatch):
    from scai_client.cli import commands

    status = _timed_status(timer_unavailable="cleanup_pending")
    status.update(status="paused", run_state="paused", paused_reason="operator paused this run")
    job = _FakeJob([status])
    monkeypatch.setattr(commands, "_client", lambda _a: _FakeClient(job))
    monkeypatch.setattr(commands.time, "sleep", lambda _s: (_ for _ in ()).throw(
        AssertionError("must not keep polling")))

    assert commands.cmd_watch(_args(poll=1, watch_timeout=0)) == 4
    _out, err = capsys.readouterr()
    assert "paused: operator paused this run" in err
    assert "retrying to close" not in err
