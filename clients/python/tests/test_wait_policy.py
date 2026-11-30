"""The shared decision about whether a blocking question has an armed timer."""

import pytest

from scai_client.wait_policy import blocking_timer_armed

_OMIT = object()


def _blocking(**over):
    blocking = {
        "question_text": "Continue?",
        "timeout_source": "soft",
        "deadline_at": "2026-11-30T12:00:00+00:00",
        "requires_human": False,
        "requires_confirmation": False,
        "hard_wait": False,
    }
    for key, value in over.items():
        if value is _OMIT:
            blocking.pop(key, None)
        else:
            blocking[key] = value
    return blocking


@pytest.mark.parametrize("source", ["round_wait", "soft", "unattended"])
def test_explicit_supported_sources_are_armed(source):
    assert blocking_timer_armed(_blocking(timeout_source=source))


@pytest.mark.parametrize("deadline", [
    "2000-01-01T00:00:00+00:00",
    "2026-11-30T12:00:00Z",
    "2026-11-30T12:00:00",
])
def test_armed_timer_never_compares_the_deadline_to_now(deadline):
    """Expiry belongs to the server, so a past deadline is still armed."""
    assert blocking_timer_armed(_blocking(deadline_at=deadline))


def test_explicit_source_ignores_confirmation_and_hard_wait_flags():
    assert blocking_timer_armed(
        _blocking(
            timeout_source="unattended",
            requires_confirmation=True,
            hard_wait=True,
        )
    )


def test_requires_human_disqualifies_an_explicit_source():
    assert not blocking_timer_armed(_blocking(requires_human=True))


@pytest.mark.parametrize("source", [None, "", "SOFT", "client", 7])
def test_explicit_null_or_unknown_source_is_always_manual(source):
    assert not blocking_timer_armed(_blocking(timeout_source=source))


@pytest.mark.parametrize("deadline", [_OMIT, None, "", "   ", "not-a-date", 123])
def test_explicit_source_needs_a_usable_deadline(deadline):
    assert not blocking_timer_armed(_blocking(deadline_at=deadline))


def test_missing_source_infers_an_unambiguous_soft_deadline():
    assert blocking_timer_armed(_blocking(timeout_source=_OMIT))


@pytest.mark.parametrize("hard_wait", [True, None, 0, _OMIT])
def test_missing_source_requires_explicit_hard_wait_false(hard_wait):
    assert not blocking_timer_armed(_blocking(timeout_source=_OMIT, hard_wait=hard_wait))


@pytest.mark.parametrize("hold", ["requires_human", "requires_confirmation"])
def test_missing_source_requires_no_human_or_confirmation_hold(hold):
    assert not blocking_timer_armed(_blocking(timeout_source=_OMIT, **{hold: True}))


@pytest.mark.parametrize("deadline", [_OMIT, None, "", "later"])
def test_missing_source_requires_a_usable_deadline(deadline):
    assert not blocking_timer_armed(_blocking(timeout_source=_OMIT, deadline_at=deadline))


@pytest.mark.parametrize("blocking", [None, {}, "question"])
def test_absent_or_malformed_blocking_is_not_armed(blocking):
    assert not blocking_timer_armed(blocking)
