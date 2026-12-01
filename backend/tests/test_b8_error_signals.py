"""B8: one normalized decision for switch / retry / terminate."""
import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openai import (
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    RateLimitError,
)

import backend.utils.llm_client as llm_mod
from backend.utils.llm_client_parts.error_signals import (
    REASON_AUTHENTICATION,
    REASON_DETERMINISTIC_REQUEST,
    REASON_MODEL_NOT_FOUND,
    REASON_RATE_LIMITED,
    REASON_ROUTE_NOT_SUPPORTED,
    REASON_TIMEOUT,
    REASON_TRANSIENT_UPSTREAM,
    RETRY_BACKOFF,
    SWITCH_PROTOCOL,
    TERMINATE,
    classify_error_fields,
    classify_upstream_error,
    is_model_not_found_error,
    is_responses_endpoint_absent,
)


def _sdk_error(cls, status, message, *, code=None, error_type=None, param=None):
    detail = {"message": message}
    if code is not None:
        detail["code"] = code
    if error_type is not None:
        detail["type"] = error_type
    if param is not None:
        detail["param"] = param
    return cls(
        message=message,
        response=MagicMock(status_code=status),
        body={"error": detail},
    )


@pytest.fixture(autouse=True)
def _clear_protocol_caches():
    llm_mod._NO_RESPONSES_ENDPOINT.clear()
    llm_mod._PROBE_CACHE.clear()
    yield
    llm_mod._NO_RESPONSES_ENDPOINT.clear()
    llm_mod._PROBE_CACHE.clear()


def test_authentication_is_terminal_and_never_switches_protocol():
    error = _sdk_error(
        AuthenticationError, 401, "Invalid API key",
        code="invalid_api_key", error_type="authentication_error",
    )
    decision = classify_upstream_error(error, protocol="responses")
    assert decision.action == TERMINATE
    assert decision.reason == REASON_AUTHENTICATION
    assert decision.status_code == 401
    assert decision.protocol_hint is None


def test_missing_model_and_missing_route_are_classified_separately():
    model_missing = _sdk_error(
        NotFoundError, 404, "The model 'm' does not exist",
        code="model_not_found", error_type="invalid_request_error",
    )
    route_missing = NotFoundError(
        message="404 page not found",
        response=MagicMock(status_code=404),
        body=None,
    )

    model_decision = classify_upstream_error(model_missing, protocol="responses")
    route_decision = classify_upstream_error(route_missing, protocol="responses")

    assert model_decision.action == TERMINATE
    assert model_decision.reason == REASON_MODEL_NOT_FOUND
    assert route_decision.action == SWITCH_PROTOCOL
    assert route_decision.reason == REASON_ROUTE_NOT_SUPPORTED
    assert route_decision.protocol_hint == "chat"
    assert is_model_not_found_error(model_missing) is True
    assert is_model_not_found_error(route_missing) is False


def test_a_bare_404_or_word_soup_is_not_route_evidence():
    generic = NotFoundError(
        message="Error code: 404 - model server api unavailable",
        response=MagicMock(status_code=404),
        body={"error": {"message": "model server api unavailable"}},
    )
    decision = classify_upstream_error(generic, protocol="responses")
    assert decision.action == TERMINATE
    assert decision.reason == REASON_DETERMINISTIC_REQUEST
    assert is_responses_endpoint_absent(generic) is False


def test_transient_failures_keep_the_retry_outcome():
    rate_limited = _sdk_error(RateLimitError, 429, "slow down")
    server_error = _sdk_error(InternalServerError, 500, "upstream failed")
    timeout = asyncio.TimeoutError()

    for error, reason in (
        (rate_limited, REASON_RATE_LIMITED),
        (server_error, REASON_TRANSIENT_UPSTREAM),
        (timeout, REASON_TIMEOUT),
    ):
        decision = classify_upstream_error(error, protocol="chat")
        assert decision.action == RETRY_BACKOFF
        assert decision.reason == reason


def test_protocol_only_and_explicit_route_markers_switch():
    chat_only = _sdk_error(
        BadRequestError, 400,
        "This model is only supported in v1/chat/completions",
    )
    decision = classify_upstream_error(chat_only, protocol="responses")
    assert decision.action == SWITCH_PROTOCOL
    assert decision.protocol_hint == "chat"

    field_decision = classify_error_fields(
        500,
        message="not implemented (request id: x)",
        code="local:convert_request_failed",
        protocol="responses",
    )
    assert field_decision.action == SWITCH_PROTOCOL
    assert field_decision.protocol_hint == "chat"


def test_auth_failure_does_not_write_a_capability_cache_or_redirect():
    client = SimpleNamespace(agent_name="test", base_url="https://x/v1")
    auth = _sdk_error(AuthenticationError, 401, "Invalid API key")

    redirect = llm_mod.OpenAICompatibleClient._note_probe_protocol_failure(
        client, "m", "responses", auth
    )

    assert redirect is None
    assert "https://x/v1" not in llm_mod._NO_RESPONSES_ENDPOINT
    assert llm_mod._PROBE_CACHE == {}


def test_model_not_found_does_not_mark_the_whole_endpoint_unsupported():
    client = SimpleNamespace(agent_name="test", base_url="https://x/v1")
    missing = _sdk_error(
        NotFoundError, 404, "model m not found",
        code="model_not_found",
    )

    redirect = llm_mod.OpenAICompatibleClient._note_probe_protocol_failure(
        client, "m", "responses", missing
    )

    assert redirect is None
    assert "https://x/v1" not in llm_mod._NO_RESPONSES_ENDPOINT


def test_explicit_route_rejection_still_redirects_and_caches_the_site():
    client = SimpleNamespace(agent_name="test", base_url="https://x/v1")
    absent = NotFoundError(
        message="Cannot POST /v1/responses",
        response=MagicMock(status_code=404),
        body=None,
    )

    redirect = llm_mod.OpenAICompatibleClient._note_probe_protocol_failure(
        client, "m", "responses", absent
    )

    assert redirect == "chat"
    assert "https://x/v1" in llm_mod._NO_RESPONSES_ENDPOINT
