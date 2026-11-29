"""B8: protocol-aware probes use the real path/auth and explain their status."""
import json

import httpx
import pytest

from backend.utils.llm_client_parts.error_signals import (
    REASON_AUTHENTICATION,
    REASON_DETERMINISTIC_REQUEST,
    REASON_MODEL_NOT_FOUND,
    REASON_ROUTE_NOT_SUPPORTED,
)
from backend.utils.llm_probe import (
    _models_endpoint_url,
    probe_protocol,
    validate_llm_credentials,
)


def _recording_handler(response_factory, seen):
    def handler(request):
        seen.append(request)
        return response_factory(request)

    return handler


def test_probe_retry_delays_come_from_the_protocol_module():
    from backend.utils.llm_client_parts.protocol import (
        PROBE_RETRY_DELAYS as protocol_delays,
    )
    from backend.utils.llm_probe import PROBE_RETRY_DELAYS as probe_delays

    assert probe_delays is protocol_delays


@pytest.mark.asyncio
async def test_native_anthropic_probe_uses_version_path_and_x_api_key():
    seen = []

    def response(_request):
        return httpx.Response(
            200, json={"type": "message", "content": [{"type": "text", "text": "ok"}]}
        )

    result = await probe_protocol(
        "secret-key",
        "https://api.anthropic.com",
        "anthropic",
        "claude-x",
        transport=httpx.MockTransport(_recording_handler(response, seen)),
    )

    assert result["valid"] is True
    assert result["protocol"] == "anthropic"
    assert seen[0].method == "POST"
    assert seen[0].url.path == "/v1/messages"
    assert seen[0].headers["x-api-key"] == "secret-key"
    assert seen[0].headers["anthropic-version"] == "2023-06-01"
    # Public results keep no serialized request/headers/body diagnostics.
    assert "request" not in result
    assert "secret-key" not in json.dumps(result)


@pytest.mark.asyncio
async def test_compatible_gateway_keeps_a_custom_prefix_for_chat_and_responses():
    seen = []

    def response(_request):
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(_recording_handler(response, seen))
    await probe_protocol(
        "k", "https://gateway.example/openai/v1", "chat", "m", transport=transport
    )
    await probe_protocol(
        "k", "https://gateway.example/responses/v1", "responses", "m",
        transport=transport,
    )

    assert seen[0].url.path == "/openai/v1/chat/completions"
    assert seen[1].url.path == "/responses/v1/responses"
    assert seen[0].headers["authorization"] == "Bearer k"


@pytest.mark.asyncio
async def test_probe_path_append_preserves_a_configured_query_string():
    seen = []

    def response(_request):
        return httpx.Response(200, json={"ok": True})

    await probe_protocol(
        "k", "https://gateway.example/v1?token=query-secret", "chat", "m",
        transport=httpx.MockTransport(_recording_handler(response, seen)),
    )

    assert seen[0].url.path == "/v1/chat/completions"
    assert seen[0].url.params["token"] == "query-secret"


@pytest.mark.asyncio
async def test_bare_base_url_uses_the_declared_route_without_inventing_a_version():
    seen = []

    def response(_request):
        return httpx.Response(200, json={"ok": True})

    await probe_protocol(
        "k", "https://gateway.example", "chat", "m",
        transport=httpx.MockTransport(_recording_handler(response, seen)),
    )

    assert seen[0].url.path == "/chat/completions"


def test_models_url_preserves_custom_prefix_and_versions_native_anthropic():
    assert _models_endpoint_url(
        "https://gateway.example/openai/v1/chat/completions"
    ) == "https://gateway.example/openai/v1/models"
    assert _models_endpoint_url(
        "https://gateway.example/responses/v1/responses"
    ) == "https://gateway.example/responses/v1/models"
    assert _models_endpoint_url(
        "https://gateway.example/openai/v1/models"
    ) == "https://gateway.example/openai/v1/models"
    assert _models_endpoint_url("https://gateway.example") == (
        "https://gateway.example/models"
    )
    assert _models_endpoint_url(
        "https://api.anthropic.com", protocol="anthropic"
    ) == "https://api.anthropic.com/v1/models"
    assert _models_endpoint_url(
        "https://api.anthropic.com"
    ) == "https://api.anthropic.com/v1/models"
    assert _models_endpoint_url(
        "https://api.anthropic.com/v1/messages", protocol="anthropic"
    ) == "https://api.anthropic.com/v1/models"


@pytest.mark.asyncio
async def test_model_list_is_a_passive_get_even_on_a_bare_native_anthropic_host():
    seen = []

    def response(_request):
        return httpx.Response(200, json={"data": [{"id": "claude-x"}]})

    result = await validate_llm_credentials(
        "k", "https://api.anthropic.com",
        transport=httpx.MockTransport(_recording_handler(response, seen)),
    )

    assert result["valid"] is True
    assert len(seen) == 1
    assert seen[0].method == "GET"
    assert seen[0].url.path == "/v1/models"
    assert seen[0].headers["x-api-key"] == "k"
    assert "request" not in result


@pytest.mark.asyncio
async def test_model_list_unsupported_is_uncertain_not_an_api_key_failure():
    seen = []

    def response(_request):
        return httpx.Response(405, text="405 method not allowed")

    result = await validate_llm_credentials(
        "k", "https://gateway.example/v1",
        transport=httpx.MockTransport(_recording_handler(response, seen)),
    )

    assert result["valid"] is False
    assert result["uncertain"] is True
    assert result["reason"] == "model_list_unsupported"
    assert len(seen) == 1
    assert seen[0].method == "GET"
    assert "request" not in result


@pytest.mark.asyncio
async def test_401_is_returned_immediately_without_retry_or_switch():
    seen = []

    def response(_request):
        return httpx.Response(
            401,
            json={"error": {
                "message": "Invalid API key",
                "type": "authentication_error",
                "code": "invalid_api_key",
            }},
        )

    result = await probe_protocol(
        "bad-key", "https://gateway.example/v1", "chat", "m",
        transport=httpx.MockTransport(_recording_handler(response, seen)),
    )

    assert len(seen) == 1
    assert result["valid"] is False
    assert result["uncertain"] is False
    assert result["reason"] == REASON_AUTHENTICATION
    assert "request" not in result


@pytest.mark.asyncio
async def test_provider_error_text_is_never_echoed_into_the_result():
    seen = []
    secret = "sk-should-never-be-public"

    def response(_request):
        return httpx.Response(
            401,
            json={"error": {
                "message": (
                    f"key {secret} rejected for "
                    "https://gateway.example/v1?token=query-secret"
                ),
                "type": "authentication_error",
            }},
        )

    result = await probe_protocol(
        secret, "https://gateway.example/v1?token=query-secret", "chat", "m",
        transport=httpx.MockTransport(_recording_handler(response, seen)),
    )

    rendered = json.dumps(result)
    assert secret not in rendered
    assert "query-secret" not in rendered
    assert "gateway.example" not in rendered
    assert "request" not in result
    assert result["reason"] == REASON_AUTHENTICATION


@pytest.mark.asyncio
async def test_missing_model_and_missing_route_produce_different_reasons():
    seen = []

    def model_missing(_request):
        return httpx.Response(
            404,
            json={"error": {
                "message": "The model 'm' does not exist",
                "type": "invalid_request_error",
                "code": "model_not_found",
            }},
        )

    def route_missing(_request):
        return httpx.Response(404, text="404 page not found")

    model_result = await probe_protocol(
        "k", "https://gw/v1", "chat", "m",
        transport=httpx.MockTransport(_recording_handler(model_missing, seen)),
    )
    route_result = await probe_protocol(
        "k", "https://gw/v1", "chat", "m",
        transport=httpx.MockTransport(_recording_handler(route_missing, seen)),
    )

    assert model_result["reason"] == REASON_MODEL_NOT_FOUND
    assert route_result["reason"] == REASON_ROUTE_NOT_SUPPORTED
    # Neither a missing model nor a rejected route spends the retry budget.
    assert len(seen) == 2


@pytest.mark.asyncio
async def test_bare_400_word_soup_is_not_treated_as_a_protocol_switch():
    seen = []

    def response(_request):
        return httpx.Response(
            400,
            json={"error": {"message": "model server api unavailable"}},
        )

    result = await probe_protocol(
        "k", "https://gw/v1", "responses", "m",
        transport=httpx.MockTransport(_recording_handler(response, seen)),
    )

    assert result["valid"] is False
    assert result["uncertain"] is False
    assert result["reason"] == REASON_DETERMINISTIC_REQUEST
    assert "protocol_hint" not in result
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_rate_limit_uses_existing_delays_then_succeeds():
    seen = []
    waits = []
    responses = iter([
        httpx.Response(429, json={"error": {"message": "slow down"}}),
        httpx.Response(429, json={"error": {"message": "slow down"}}),
        httpx.Response(200, json={"ok": True}),
    ])

    def handler(request):
        seen.append(request)
        return next(responses)

    async def fake_sleep(delay):
        waits.append(delay)

    result = await probe_protocol(
        "k", "https://gw/v1", "chat", "m",
        transport=httpx.MockTransport(handler),
        sleep=fake_sleep,
    )

    assert result["valid"] is True
    assert waits == [5.0, 10.0]
    assert len(seen) == 3


@pytest.mark.asyncio
async def test_transient_5xx_uses_the_existing_probe_attempt_budget():
    seen = []
    waits = []

    def handler(request):
        seen.append(request)
        return httpx.Response(
            500, json={"error": {"message": "upstream unavailable"}}
        )

    async def fake_sleep(delay):
        waits.append(delay)

    result = await probe_protocol(
        "k", "https://gw/v1", "chat", "m",
        transport=httpx.MockTransport(handler),
        sleep=fake_sleep,
    )

    assert result["valid"] is False
    assert result["uncertain"] is True
    assert len(seen) == 3
    assert waits == [2.0, 15.0]


@pytest.mark.asyncio
async def test_explicit_route_signal_in_a_500_is_not_retried():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(
            500,
            json={"error": {
                "message": "not implemented (request id: x)",
                "code": "local:convert_request_failed",
            }},
        )

    result = await probe_protocol(
        "k", "https://gw/v1", "responses", "m",
        transport=httpx.MockTransport(handler),
    )

    assert result["valid"] is False
    assert result["reason"] == REASON_ROUTE_NOT_SUPPORTED
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_user_config_validation_strips_probe_diagnostics(monkeypatch):
    from backend.routes import user_config as routes

    async def fake_validate(*_args, **_kwargs):
        return {
            "valid": False,
            "uncertain": True,
            "reason": "rate_limited",
            "message": "Unable to verify (rate limited)",
            "status_code": 429,
            "request": {
                "url": "https://gateway.example/v1?token=query-secret",
                "headers": {"Authorization": "Bearer secret-key"},
                "body": {"model": "m"},
            },
            "upstream_message": "secret-key query-secret",
        }

    monkeypatch.setattr(routes, "validate_llm_credentials", fake_validate)
    result = await routes.validate_user_config(
        routes.ValidateUserConfigRequest(
            api_key="secret-key",
            llm_base_url="https://gateway.example/v1",
        ),
        user_id="user-1",
    )

    assert result == {
        "valid": False,
        "uncertain": True,
        "reason": "rate_limited",
        "message": "Unable to verify (rate limited)",
        "status_code": 429,
    }


@pytest.mark.asyncio
async def test_provider_error_does_not_echo_credentials_or_gateway_query():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(400, json={"error": {"message": "detail synthetic-echo-value"}})

    result = await validate_llm_credentials(
        "synthetic-echo-value", "https://gateway.example/v1?token=synthetic-query-value",
        transport=httpx.MockTransport(handler),
    )
    assert not result["valid"]
    assert result["message"]
    assert len(seen) == 1
    assert "synthetic-echo-value" not in json.dumps(result)
    assert "synthetic-query-value" not in json.dumps(result)


@pytest.mark.asyncio
async def test_local_probe_without_an_explicit_proxy_ignores_the_environment(monkeypatch):
    import backend.utils.llm_probe as probe_module

    seen_options = {}

    class _FakeClient:
        def __init__(self, **kwargs):
            seen_options.update(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def get(self, *_args, **_kwargs):
            return httpx.Response(200, json={"data": []})

    monkeypatch.setattr(probe_module.httpx, "AsyncClient", _FakeClient)
    result = await probe_module.validate_llm_credentials(
        "k", "http://localhost:8123/v1",
    )

    assert result["valid"] is True
    assert seen_options["proxy"] is None
    assert seen_options["trust_env"] is False


@pytest.mark.asyncio
async def test_ordinary_user_validation_route_accepts_socks5_not_socks5h(monkeypatch):
    from fastapi import HTTPException
    from backend.routes import user_config as routes

    calls = []

    async def fake_validate(api_key, llm_base_url, proxy_url):
        calls.append((api_key, llm_base_url, proxy_url))
        return {"valid": True, "uncertain": False, "reason": "valid"}

    monkeypatch.setattr(routes, "validate_llm_credentials", fake_validate)
    result = await routes.validate_user_config(
        routes.ValidateUserConfigRequest(
            api_key="k",
            llm_base_url="https://gateway.example/v1",
            proxy_url="socks5://proxy.example:1080",
        ),
        user_id="user-1",
    )

    assert result["valid"] is True
    assert calls[0][2] == "socks5://proxy.example:1080"

    with pytest.raises(HTTPException) as error:
        await routes.validate_user_config(
            routes.ValidateUserConfigRequest(
                api_key="k",
                llm_base_url="https://gateway.example/v1",
                proxy_url="socks5h://proxy.example:1080",
            ),
            user_id="user-1",
        )
    assert error.value.status_code == 400
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "statuses", "expected_fields"), [
    ("openai/o3-mini", [200], ["max_completion_tokens"]),
    ("legacy-chat", [400, 200], ["max_tokens", "max_completion_tokens"]),
    ("legacy-chat", [400, 400], ["max_tokens", "max_completion_tokens"]),
    ("legacy-chat", [401], ["max_tokens"]),
])
async def test_chat_probe_cap_negotiation(model, statuses, expected_fields):
    seen = []

    def respond(request):
        body = json.loads(request.content)
        field, = body.keys() & {"max_tokens", "max_completion_tokens"}
        assert body[field] == 1
        status = statuses[len(seen)]
        seen.append(field)
        if status == 400:
            return httpx.Response(status, json={"error": {
                "code": "unsupported_parameter", "param": field,
                "message": f"Unsupported parameter: {field}",
            }})
        return httpx.Response(status, json={} if status == 200 else {"error": {"code": "invalid_api_key"}})

    result = await probe_protocol("k", "https://gateway.test/v1", "chat", model,
                                  transport=httpx.MockTransport(respond))
    assert result["valid"] == (statuses[-1] == 200)
    assert seen == expected_fields


@pytest.mark.parametrize(("endpoint", "explicit", "expected"), [
    ("http://localhost:8100/v1", "", None),
    ("http://localhost:8100/v1", "socks5://proxy.test:1080", "socks5://proxy.test:1080"),
    ("https://gateway.test/v1", "", "http://install.test:8080"),
])
def test_saved_user_endpoint_selects_proxy_by_source(endpoint, explicit, expected):
    from backend.config import SystemConfig
    from backend.utils.config_resolver import _overlay_user_api

    base = SystemConfig()
    base.api.llm_base_url = "https://install.test/v1"
    base.api.proxy_url = "http://install.test:8080"
    resolved = _overlay_user_api(base, {"api_key": "fixture", "llm_base_url": endpoint,
                                       "proxy_url": explicit})
    assert resolved.api.proxy_url == expected
