"""Validate provider credentials using the configured protocol and path."""
import asyncio
from urllib.parse import urlsplit, urlunsplit

import httpx

from .llm_client_parts.error_signals import (
    RETRY_BACKOFF, SWITCH_PROTOCOL, REASON_AUTHENTICATION, REASON_PERMISSION,
    REASON_MODEL_NOT_FOUND, REASON_ROUTE_NOT_SUPPORTED, REASON_RATE_LIMITED,
    REASON_TIMEOUT, REASON_TRANSIENT_UPSTREAM, REASON_HARD_QUOTA,
    REASON_DETERMINISTIC_REQUEST, REASON_PROTOCOL_NOT_SUPPORTED, classify_error_fields,
    max_tokens_field_from_text,
)
from .llm_client_parts.model_traits import _extract_model_name, _is_o_series
from .llm_client_parts.protocol import (
    PROBE_RETRY_DELAYS, _anthropic_sdk_base_url, _openai_sdk_base_url,
    _url_path_suffix_protocol,
)
from .llm_client_parts.retry import compute_rate_limit_delay
from .agent_config_resolution import endpoint_bypasses_global_proxy


def _host_matches(url, domain):
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    return host == domain or host.endswith("." + domain)


def _models_endpoint_url(llm_base_url: str, *, protocol: str | None = None) -> str:
    parsed = urlsplit(llm_base_url)
    path = parsed.path.rstrip("/")
    for suffix in ("/chat/completions", "/responses", "/messages", "/models"):
        if path.lower().endswith(suffix):
            path = path[:-len(suffix)]
            break
    if not path and _host_matches(llm_base_url, "anthropic.com"):
        path = "/v1"
    return urlunsplit(parsed._replace(path=path + "/models"))


_CHAT_TOKEN_FIELDS = ("max_completion_tokens", "max_tokens")


def _chat_token_field(model: str) -> str:
    """Use the same o-series preference as ordinary Chat Completions calls."""
    return (
        "max_completion_tokens"
        if _is_o_series(_extract_model_name(model))
        else "max_tokens"
    )


def _current_chat_token_field(body: dict) -> str | None:
    for field in _CHAT_TOKEN_FIELDS:
        if field in body:
            return field
    return None


def _alternate_chat_token_field(response) -> str | None:
    """Return the alternate field only for an explicit unsupported-field error."""
    try:
        payload = response.json()
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    detail = payload.get("error")
    if isinstance(detail, dict):
        fields = detail
    elif isinstance(detail, str):
        fields = {"message": detail}
    else:
        fields = payload
    if not isinstance(fields, dict):
        return None
    text = " ".join(
        str(fields.get(key) or "")
        for key in ("message", "param", "code", "type", "detail")
    ).lower()
    return max_tokens_field_from_text(text)


def _message_request(base_url, protocol, model):
    if protocol == "anthropic":
        base, suffix = _anthropic_sdk_base_url(_openai_sdk_base_url(base_url)), "/v1/messages"
    else:
        base = _openai_sdk_base_url(base_url)
        suffix = "/responses" if protocol == "responses" else "/chat/completions"
    parsed = urlsplit(base)
    url = urlunsplit(parsed._replace(path=parsed.path.rstrip("/") + suffix))
    if protocol == "responses":
        return url, {"model": model, "input": "ping", "max_output_tokens": 16}
    if protocol == "chat":
        body = {
            "model": model,
            "messages": [{"role": "user", "content": "ping"}],
        }
        # The completion cap is optional on Chat Completions, but when a cap is
        # sent it must use the same field preference as the live client.
        body[_chat_token_field(model)] = 1
        return url, body
    return url, {"model": model, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}


def _response_error(response, protocol):
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    detail = payload.get("error", payload) if isinstance(payload, dict) else {}
    fields = detail if isinstance(detail, dict) else {}
    status = response.status_code
    if response.is_success:
        code = str(fields.get("code") or "").strip().lower()
        kind = str(fields.get("type") or "").strip().lower()
        if not (isinstance(payload, dict) and (
            payload.get("error") or code not in {"", "0", "200", "ok", "success"}
            or kind in {"error", "authentication_error", "permission_error", "invalid_request_error"}
        )):
            return None
        # Compatible providers sometimes wrap an error in a successful HTTP response.
        status = 400
    return classify_error_fields(
        status, error_type=str(fields.get("type") or "")[:256],
        code=str(fields.get("code") or "")[:256], param=str(fields.get("param") or "")[:256],
        message=str(fields.get("message") or response.text)[:2000], protocol=protocol,
    )


async def validate_llm_credentials(
    api_key: str, llm_base_url: str, proxy_url: str | None = None, *,
    protocol: str | None = None, model: str | None = None,
    transport=None, sleep=None, max_attempts=None,
) -> dict:
    """List models by default. An explicit protocol and model can probe its message route."""
    try:
        protocol = (protocol or _url_path_suffix_protocol(llm_base_url) or "").strip().lower()
        native_host = _host_matches(llm_base_url, "anthropic.com")
    except ValueError:
        return {"valid": False, "uncertain": True, "reason": REASON_TRANSIENT_UPSTREAM,
                "message": "Invalid endpoint configuration"}
    if protocol == "messages":
        protocol = "anthropic"
    if protocol and protocol not in {"anthropic", "chat", "responses"}:
        return {"valid": False, "uncertain": False, "reason": REASON_PROTOCOL_NOT_SUPPORTED,
                "message": "Unknown provider protocol"}
    native = protocol == "anthropic" or native_host
    if native and not _host_matches(llm_base_url, "openrouter.ai"):
        headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
    else:
        headers = {"Authorization": f"Bearer {api_key}"}
    body = None
    if model and protocol:
        url, body = _message_request(llm_base_url, protocol, model)
    else:
        url = _models_endpoint_url(llm_base_url)
    attempts = len(PROBE_RETRY_DELAYS)
    if max_attempts is not None:
        attempts = max(1, min(attempts, int(max_attempts)))
    wait = sleep or asyncio.sleep
    options = {"timeout": 10.0, "proxy": proxy_url or None}
    if not proxy_url and endpoint_bypasses_global_proxy(url):
        # A local/private probe target must not inherit an ambient HTTP(S)_PROXY.
        options["trust_env"] = False
    if transport is not None:
        options["transport"] = transport
    status = None
    reason = None
    negotiated_token_field_used = False
    try:
        async with httpx.AsyncClient(**options) as client:
            for attempt in range(attempts):
                delay = PROBE_RETRY_DELAYS[attempt]
                try:
                    if body is None:
                        response = await client.get(url, headers=headers)
                    else:
                        response = await client.post(url, headers=headers, json=body)
                    status = response.status_code
                    decision = _response_error(response, protocol)
                    if (
                        protocol == "chat"
                        and body is not None
                        and not negotiated_token_field_used
                        and decision is not None
                        and decision.reason == REASON_DETERMINISTIC_REQUEST
                        and (
                            status in {400, 422}
                            or decision.status_code in {400, 422}
                        )
                    ):
                        accepted = _alternate_chat_token_field(response)
                        current = _current_chat_token_field(body)
                        if accepted and current and accepted != current:
                            # Provider named the exact unsupported cap field.
                            # Negotiate the alternate spelling once, in the same
                            # attempt slot, so transient retry budgets do not
                            # shift and authentication is never replayed.
                            body = {
                                key: value for key, value in body.items()
                                if key not in _CHAT_TOKEN_FIELDS
                            }
                            body[accepted] = 1
                            negotiated_token_field_used = True
                            response = await client.post(
                                url, headers=headers, json=body
                            )
                            status = response.status_code
                            decision = _response_error(response, protocol)
                    if decision is None:
                        return {"valid": True, "uncertain": False, "reason": "valid",
                                "protocol": protocol, "status_code": status}
                    reason = decision.reason
                    retry = decision.action == RETRY_BACKOFF
                    if body is None and (status in {404, 405, 410, 501} or decision.action == SWITCH_PROTOCOL):
                        reason, retry = "model_list_unsupported", False
                    elif decision.action == SWITCH_PROTOCOL or status == 501:
                        reason, retry = REASON_ROUTE_NOT_SUPPORTED, False
                    elif status in {405, 410}:
                        reason, retry = REASON_ROUTE_NOT_SUPPORTED, False
                    if status == 429:
                        delay = compute_rate_limit_delay(attempt, attempts)
                except (httpx.TransportError, OSError) as exc:
                    status = None
                    reason = REASON_TIMEOUT if isinstance(exc, httpx.TimeoutException) else REASON_TRANSIENT_UPSTREAM
                    retry = True
                if not retry or attempt + 1 == attempts or delay is None:
                    break
                await wait(delay)
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, ImportError):
        reason, status = REASON_TRANSIENT_UPSTREAM, None

    # Upstream errors and URLs may contain credentials. Expose only known classes.
    messages = {
        REASON_AUTHENTICATION: "Invalid API key",
        REASON_PERMISSION: "Permission denied",
        REASON_MODEL_NOT_FOUND: "The configured model was not found",
        "model_list_unsupported": "The provider does not support this model listing endpoint",
        REASON_ROUTE_NOT_SUPPORTED: "The provider does not support this protocol endpoint",
        REASON_HARD_QUOTA: "Provider quota is exhausted",
        REASON_DETERMINISTIC_REQUEST: "The provider rejected the request",
        REASON_RATE_LIMITED: "The provider is rate limiting requests",
        REASON_TIMEOUT: "Provider request timed out",
        REASON_TRANSIENT_UPSTREAM: "The provider is temporarily unavailable",
    }
    message = messages.get(reason, f"Unable to verify credentials (HTTP {status})")
    return {"valid": False, "uncertain": reason in {REASON_TRANSIENT_UPSTREAM, REASON_RATE_LIMITED,
                                             REASON_TIMEOUT, "model_list_unsupported"},
            "reason": reason, "message": message, "status_code": status}


async def probe_protocol(api_key, llm_base_url, protocol, model, **options):
    return await validate_llm_credentials(api_key, llm_base_url, protocol=protocol, model=model, **options)
