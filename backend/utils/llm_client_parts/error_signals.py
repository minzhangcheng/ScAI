# Classification of upstream error responses into adaptation signals.
# Moved verbatim out of backend/utils/llm_client.py.
"""
LLM client utilities using OpenAI SDK for OpenAI-compatible APIs
Supports OpenRouter, OpenAI, and other compatible endpoints
"""
import base64
import html
import httpx
import inspect
import asyncio
import json
import logging
import re
import time
from uuid import uuid4
from urllib.parse import urlparse, urlunparse
from typing import List, Dict, Any, Optional, AsyncGenerator, Union, Callable, Awaitable, Tuple
from dataclasses import dataclass, field
from openai import AsyncOpenAI, APITimeoutError, APIConnectionError, RateLimitError, APIError, InternalServerError, BadRequestError, AuthenticationError, PermissionDeniedError, NotFoundError

from ..llm_logger import get_llm_logger, LLMInteraction

logger = logging.getLogger(__name__)

from .errors import (
    EmptyResponseError,
    StreamInterruptedError,
    StreamNotStartedError,
    UpstreamExhaustedError,
)
from .media import VisionPayloadError
from .model_traits import _WEB_SEARCH_TOOL_NAMES, _is_deep_research_model


# ---------------------------------------------------------------------------
# Normalized upstream error decisions
#
# The dispatcher and the API-key/protocol probe both need the same answer
# to one question: is this failure evidence that a *different wire protocol*
# should be tried, a transient failure that should be retried with the existing
# backoff budget, or a terminal failure whose real reason must be returned to
# the caller?  Only explicit protocol/route signals may select the first
# outcome.  A bare 400/404, or prose that merely contains words such as
# "model", "server" or "api", is never enough: guessing there used to mark a
# healthy endpoint as missing and send the next request somewhere it did not
# belong.
# ---------------------------------------------------------------------------

SWITCH_PROTOCOL = "switch_protocol"
RETRY_BACKOFF = "retry"
TERMINATE = "terminate"

REASON_AUTHENTICATION = "authentication_failed"
REASON_PERMISSION = "permission_denied"
REASON_MODEL_NOT_FOUND = "model_not_found"
REASON_ROUTE_NOT_SUPPORTED = "route_not_supported"
REASON_PROTOCOL_NOT_SUPPORTED = "protocol_not_supported"
REASON_RATE_LIMITED = "rate_limited"
REASON_HARD_QUOTA = "hard_quota"
REASON_TIMEOUT = "timeout"
REASON_TRANSIENT_UPSTREAM = "transient_upstream"
REASON_PARAMETER_ADAPTATION = "parameter_adaptation"
REASON_DETERMINISTIC_REQUEST = "deterministic_request_error"
REASON_STREAM_INTERRUPTED = "stream_interrupted"
REASON_UPSTREAM_EXHAUSTED = "upstream_exhausted"
REASON_UNCLASSIFIED = "unclassified_upstream_error"


_ROUTE_MARKERS = (
    "cannot post",
    "unknown request url",
    "no route",
    "no such route",
    "route not found",
    "route not supported",
    "route does not exist",
    "route not exist",
    "unsupported route",
    "404 page not found",
    "405 method not allowed",
    "method not allowed",
    "endpoint not found",
    "endpoint not supported",
    "endpoint does not exist",
    "endpoint not exist",
    "no such endpoint",
    "unsupported endpoint",
    "unknown endpoint",
    "invalid endpoint",
    "unknown path",
    "path not found",
    "invalid url",
    "invalid path",
    "unknown url",
    "url not found",
    "url was not found",
    "endpoint does not support",
    "does not support this endpoint",
    "responses endpoint absent",
    "does not implement",
)

_ROUTE_CODES = frozenset({
    "endpoint_not_found",
    "route_not_found",
    "no_route",
    "unknown_endpoint",
    "unsupported_endpoint",
    "unsupported_route",
})

_PROTOCOL_ONLY_MARKERS = (
    "only supported in v1/chat/completions",
    "only supported in v1/responses",
    "only available in v1/chat/completions",
    "only available in v1/responses",
)

_MODEL_NOT_FOUND_CODES = frozenset({
    "model_not_found",
    "model_not_exist",
    "model_does_not_exist",
    "unknown_model",
    "invalid_model",
    "model_unavailable",
})

_MODEL_NOT_FOUND_TYPES = frozenset({
    "model_not_found",
    "invalid_model",
    "unknown_model",
})

_AUTH_MARKERS = (
    "invalid api key",
    "incorrect api key",
    "invalid_api_key",
    "authentication_error",
    "authentication failed",
    "invalid token",
    "unauthorized",
    "permission denied",
    "permission_error",
)

_MODEL_MISSING_MARKERS = (
    "model not found",
    "model_not_found",
    "model_not_exist",
    "model was not found",
    "model does not exist",
    "model doesn't exist",
    "model not exist",
    "unknown model",
    "no such model",
    "model is not available",
    "model unavailable",
    "unsupported model",
    "invalid model",
)


@dataclass(frozen=True)
class UpstreamErrorClassification:
    """One normalized decision for an upstream failure.

    ``action`` is exactly one of :data:`SWITCH_PROTOCOL`, :data:`RETRY_BACKOFF`
    or :data:`TERMINATE`.  ``reason`` is a stable machine-readable label and
    ``message`` keeps the provider's structured explanation (never the whole
    request or credentials) so callers can report the real cause.
    """

    action: str
    reason: str
    status_code: Optional[int] = None
    error_type: str = ""
    code: str = ""
    message: str = ""
    protocol_hint: Optional[str] = None

    @property
    def switch_protocol(self) -> bool:
        return self.action == SWITCH_PROTOCOL

    @property
    def retry(self) -> bool:
        return self.action == RETRY_BACKOFF

    @property
    def terminate(self) -> bool:
        return self.action == TERMINATE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "reason": self.reason,
            "status_code": self.status_code,
            "error_type": self.error_type,
            "code": self.code,
            "message": self.message,
            "protocol_hint": self.protocol_hint,
        }

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


def _error_status_code(error: Any) -> Optional[int]:
    """Read the SDK exception's HTTP status without string scraping."""
    response = getattr(error, "response", None)
    value = getattr(response, "status_code", None)
    if value is None:
        value = getattr(error, "status_code", None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _structured_error_detail(error: Any) -> Dict[str, str]:
    """Read only the provider's bounded structured fields.

    SDK bodies appear both as ``{"error": {...}}`` and as the unwrapped error
    object, depending on the client version.  Never derive a protocol decision
    from ``str(error)`` here; that string repeats arbitrary model/user prose.
    """
    body = getattr(error, "body", None)
    detail: Dict[str, Any] = {}
    if isinstance(body, dict):
        candidate = body.get("error")
        detail = candidate if isinstance(candidate, dict) else body
    fields: Dict[str, str] = {}
    for key in ("type", "code", "param", "message"):
        value = detail.get(key) if isinstance(detail, dict) else None
        if value in (None, ""):
            value = getattr(error, key, None)
        if value in (None, ""):
            value = getattr(error, "message", None) if key == "message" else None
        fields[key] = "" if value is None else str(value).strip()[:4000]
    return fields


def _structured_text(
    error_type: str = "", code: str = "", message: str = "", param: str = ""
) -> str:
    return " ".join(
        str(part).lower()
        for part in (error_type, code, message, param)
        if part
    )


def _error_chain(error: BaseException):
    seen: set[int] = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = getattr(current, "__cause__", None) or getattr(
            current, "__context__", None
        )


def _looks_like_model_not_found(
    status_code: Optional[int], error_type: str, code: str, message: str
) -> bool:
    """Recognize an explicit missing/invalid model, never a bare 404.

    A 404 with no structured evidence is a route/endpoint question.  A model
    that genuinely does not exist is reported separately because retrying the
    same name on another protocol cannot help.
    """
    if status_code is not None and status_code not in {400, 404, 410, 422}:
        return False
    normalized_code = str(code or "").strip().lower().replace("-", "_")
    normalized_type = str(error_type or "").strip().lower().replace("-", "_")
    if normalized_code in _MODEL_NOT_FOUND_CODES:
        return True
    if normalized_type in _MODEL_NOT_FOUND_TYPES:
        return True
    text = str(message or "").lower()
    if "model" not in text:
        return False
    if any(marker in text for marker in _MODEL_MISSING_MARKERS):
        return True
    # "The model 'm' does not exist" / "model gpt-4 not found": allow one
    # model identifier between the noun and the explicit failure verb, but not
    # arbitrary prose ("model server api unavailable").
    return bool(re.search(
        r"\bmodel\b(?:\s+[\"'`]?[\w./:-]{1,100}[\"'`]?)?\s+"
        r"(?:does not exist|doesn't exist|not exist|not found|"
        r"was not found|is not found|is unavailable|unavailable|invalid)\b",
        text,
    ))


def _looks_like_route_code(code: str) -> bool:
    return str(code or "").strip().lower().replace("-", "_") in _ROUTE_CODES


def _route_switch_target(
    status_code: Optional[int],
    error_type: str,
    code: str,
    message: str,
    param: str,
    *,
    protocol: Optional[str],
    vision_request: bool,
) -> Optional[str]:
    """Return the protocol to switch to, or None when this is not a route signal.

    A returned empty-string-like sentinel is not used: callers that only need
    to know *whether* a route was explicitly rejected check the reason.  Here
    ``None`` means "no explicit route evidence"; a non-None value names the
    only known alternative (``"chat"``/``"responses"``).
    """
    text = _structured_text(error_type, code, message, param).replace(
        "no route to host", ""
    )

    # A structured model-not-found signal outranks generic route prose: the
    # fix is the model name, not another wire protocol.
    if _looks_like_model_not_found(
        status_code, error_type, code, message
    ):
        return None

    if vision_request and status_code == 400:
        if ("image_url" in text or "image url" in text) and any(
            marker in text
            for marker in (
                "should be a valid dictionary",
                "chatcompletioncontentpartimageparam",
                "dict_type",
                "is invalid",
                "1214",
                "invalid input",
            )
        ):
            if protocol == "responses":
                return "chat"
            if protocol == "chat":
                return "responses"

    if any(marker in text for marker in _PROTOCOL_ONLY_MARKERS):
        target = "responses" if "v1/responses" in text else "chat"
        return target if target != protocol else None

    if "not implemented" in text and (
        "responses" in text or "local:convert_request_failed" in text
    ):
        return "chat" if protocol in {None, "responses"} else None

    if _looks_like_route_rejection(error_type, code, message, param):
        # A route-level rejection tells us the current protocol is wrong when
        # this endpoint has a known alternative.  For chat/anthropic there is
        # no deterministic alternative to name here; the normal probe order
        # simply moves on.
        if protocol in {None, "responses"}:
            return "chat"
        return None

    return None


def _looks_like_route_rejection(
    error_type: str, code: str, message: str, param: str = ""
) -> bool:
    text = _structured_text(error_type, code, message, param).replace(
        "no route to host", ""
    )
    if any(marker in text for marker in _PROTOCOL_ONLY_MARKERS):
        return True
    if "not implemented" in text and (
        "responses" in text or "local:convert_request_failed" in text
    ):
        return True
    return _looks_like_route_code(code) or any(
        marker in text for marker in _ROUTE_MARKERS
    )


def is_model_not_found_error(error: Exception) -> bool:
    """True only for structured evidence naming a missing/unknown model."""
    fields = _structured_error_detail(error)
    return _looks_like_model_not_found(
        _error_status_code(error),
        fields.get("type", ""),
        fields.get("code", ""),
        fields.get("message", ""),
    )


def classify_error_fields(
    status_code: Optional[int],
    *,
    error_type: str = "",
    code: str = "",
    message: str = "",
    param: str = "",
    protocol: Optional[str] = None,
    vision_request: bool = False,
) -> UpstreamErrorClassification:
    """Classify one HTTP response using only status + bounded structured fields."""
    status = None
    if status_code is not None:
        try:
            status = int(status_code)
        except (TypeError, ValueError):
            status = None

    text = _structured_text(error_type, code, message, param)

    if status in {400, 401, 403} and any(
        marker in text for marker in _AUTH_MARKERS
    ):
        return UpstreamErrorClassification(
            TERMINATE,
            REASON_PERMISSION
            if status == 403 or "permission" in text
            else REASON_AUTHENTICATION,
            status_code=status,
            error_type=error_type,
            code=code,
            message=message,
        )

    if status in {401, 403}:
        return UpstreamErrorClassification(
            TERMINATE,
            REASON_AUTHENTICATION if status == 401 else REASON_PERMISSION,
            status_code=status,
            error_type=error_type,
            code=code,
            message=message,
        )
    model_missing = _looks_like_model_not_found(
        status, error_type, code, message
    )
    target = _route_switch_target(
        status, error_type, code, message, param,
        protocol=protocol, vision_request=vision_request,
    )
    if not model_missing and (
        target is not None
        or _looks_like_route_rejection(error_type, code, message, param)
    ):
        return UpstreamErrorClassification(
            SWITCH_PROTOCOL,
            REASON_PROTOCOL_NOT_SUPPORTED
            if any(marker in text for marker in _PROTOCOL_ONLY_MARKERS)
            else REASON_ROUTE_NOT_SUPPORTED,
            status_code=status,
            error_type=error_type,
            code=code,
            message=message,
            protocol_hint=target,
        )

    if _looks_like_model_not_found(status, error_type, code, message):
        return UpstreamErrorClassification(
            TERMINATE,
            REASON_MODEL_NOT_FOUND,
            status_code=status,
            error_type=error_type,
            code=code,
            message=message,
        )

    if status == 429:
        normalized_code = str(code or "").strip().lower()
        transient_limiter = any(
            marker in text for marker in _TRANSIENT_RATE_MARKERS
        )
        if normalized_code == "insufficient_quota" or (
            not transient_limiter
            and any(marker in text for marker in _HARD_QUOTA_KEYWORDS)
        ):
            return UpstreamErrorClassification(
                TERMINATE,
                REASON_HARD_QUOTA,
                status_code=status,
                error_type=error_type,
                code=code,
                message=message,
            )
        return UpstreamErrorClassification(
            RETRY_BACKOFF,
            REASON_RATE_LIMITED,
            status_code=status,
            error_type=error_type,
            code=code,
            message=message,
        )
    if status in {408, 425}:
        return UpstreamErrorClassification(
            RETRY_BACKOFF,
            REASON_TIMEOUT if status == 408 else REASON_TRANSIENT_UPSTREAM,
            status_code=status,
            error_type=error_type,
            code=code,
            message=message,
        )
    if status is not None and status >= 500:
        return UpstreamErrorClassification(
            RETRY_BACKOFF,
            REASON_TRANSIENT_UPSTREAM,
            status_code=status,
            error_type=error_type,
            code=code,
            message=message,
        )
    if status in {400, 404, 405, 410, 415, 422}:
        return UpstreamErrorClassification(
            TERMINATE,
            REASON_DETERMINISTIC_REQUEST,
            status_code=status,
            error_type=error_type,
            code=code,
            message=message,
        )
    return UpstreamErrorClassification(
        RETRY_BACKOFF,
        REASON_UNCLASSIFIED,
        status_code=status,
        error_type=error_type,
        code=code,
        message=message,
    )


def classify_upstream_error(
    error: Exception,
    *,
    protocol: Optional[str] = None,
    vision_request: bool = False,
) -> UpstreamErrorClassification:
    """Normalize an SDK exception into switch/retry/terminate.

    The whole cause chain is consulted because the retry layer wraps terminal
    authentication or model failures in ``UpstreamExhaustedError``.  The
    wrapper's action is still terminal, but the nested reason is preserved.
    """
    fields = _structured_error_detail(error)
    status = _error_status_code(error)
    error_type = type(error).__name__

    if isinstance(error, UpstreamExhaustedError):
        nested_decision = None
        nested = next(
            (item for item in _error_chain(error) if item is not error), None
        )
        if nested is not None:
            nested_decision = classify_upstream_error(
                nested, protocol=protocol, vision_request=vision_request
            )
        terminal_reasons = {
            REASON_AUTHENTICATION,
            REASON_PERMISSION,
            REASON_MODEL_NOT_FOUND,
            REASON_ROUTE_NOT_SUPPORTED,
            REASON_PROTOCOL_NOT_SUPPORTED,
            REASON_HARD_QUOTA,
            REASON_STREAM_INTERRUPTED,
        }
        nested_reason = nested_decision.reason if nested_decision else None
        return UpstreamErrorClassification(
            TERMINATE,
            nested_reason
            if nested_reason in terminal_reasons
            else REASON_UPSTREAM_EXHAUSTED,
            status_code=(
                status if status is not None
                else getattr(nested_decision, "status_code", None)
            ),
            error_type=error_type,
            code=fields["code"] or (
                getattr(nested_decision, "code", "") if nested_decision else ""
            ),
            message=fields["message"] or (
                getattr(nested_decision, "message", "") if nested_decision else ""
            ),
            protocol_hint=(
                getattr(nested_decision, "protocol_hint", None)
                if nested_decision else None
            ),
        )

    if isinstance(error, (AuthenticationError, PermissionDeniedError)) or status in {
        401,
        403,
    }:
        return UpstreamErrorClassification(
            TERMINATE,
            REASON_PERMISSION
            if isinstance(error, PermissionDeniedError) or status == 403
            else REASON_AUTHENTICATION,
            status_code=status,
            error_type=error_type,
            code=fields["code"],
            message=fields["message"],
        )

    if isinstance(error, StreamInterruptedError):
        return UpstreamErrorClassification(
            TERMINATE,
            REASON_STREAM_INTERRUPTED,
            status_code=status,
            error_type=error_type,
            code=fields["code"],
            message=fields["message"],
        )

    if is_vision_request_shape_error(error, vision_request=vision_request):
        if not vision_request:
            # An image-shape error on a text request is not evidence that a
            # different protocol would help; keep the failure local.
            return UpstreamErrorClassification(
                TERMINATE,
                REASON_DETERMINISTIC_REQUEST,
                status_code=status,
                error_type=error_type,
                code=fields["code"],
                message=fields["message"],
            )
        hint = (
            "chat" if protocol in {None, "responses"}
            else "responses" if protocol == "chat"
            else None
        )
        return UpstreamErrorClassification(
            SWITCH_PROTOCOL,
            REASON_ROUTE_NOT_SUPPORTED,
            status_code=status,
            error_type=error_type,
            code=fields["code"],
            message=fields["message"],
            protocol_hint=hint,
        )

    model_missing = _looks_like_model_not_found(
        status, fields["type"], fields["code"], fields["message"]
    )
    route_hint = _route_switch_target(
        status,
        fields["type"],
        fields["code"],
        fields["message"],
        fields["param"],
        protocol=protocol,
        vision_request=vision_request,
    )
    if not model_missing and route_hint is not None:
        route_text = _structured_text(
            fields["type"], fields["code"], fields["message"], fields["param"]
        )
        return UpstreamErrorClassification(
            SWITCH_PROTOCOL,
            REASON_PROTOCOL_NOT_SUPPORTED
            if any(marker in route_text for marker in _PROTOCOL_ONLY_MARKERS)
            else REASON_ROUTE_NOT_SUPPORTED,
            status_code=status,
            error_type=error_type,
            code=fields["code"],
            message=fields["message"],
            protocol_hint=route_hint,
        )

    # Preserve the existing explicit route predicates (they also see SDK
    # string renderings/body wrappers that structured extraction cannot).
    if not model_missing and is_responses_endpoint_absent(error):
        return UpstreamErrorClassification(
            SWITCH_PROTOCOL,
            REASON_ROUTE_NOT_SUPPORTED,
            status_code=status,
            error_type=error_type,
            code=fields["code"],
            message=fields["message"],
            protocol_hint="chat" if protocol in {None, "responses"} else None,
        )
    if not model_missing and is_responses_chat_only_model(error):
        return UpstreamErrorClassification(
            SWITCH_PROTOCOL,
            REASON_PROTOCOL_NOT_SUPPORTED,
            status_code=status,
            error_type=error_type,
            code=fields["code"],
            message=fields["message"],
            protocol_hint="chat" if protocol in {None, "responses"} else None,
        )
    if not model_missing and is_responses_only_model(error):
        return UpstreamErrorClassification(
            SWITCH_PROTOCOL,
            REASON_PROTOCOL_NOT_SUPPORTED,
            status_code=status,
            error_type=error_type,
            code=fields["code"],
            message=fields["message"],
            protocol_hint="responses" if protocol in {None, "chat"} else None,
        )

    if model_missing:
        return UpstreamErrorClassification(
            TERMINATE,
            REASON_MODEL_NOT_FOUND,
            status_code=status,
            error_type=error_type,
            code=fields["code"],
            message=fields["message"],
        )

    if isinstance(error, RateLimitError) or status == 429:
        if _is_hard_quota_error(error):
            return UpstreamErrorClassification(
                TERMINATE,
                REASON_HARD_QUOTA,
                status_code=status,
                error_type=error_type,
                code=fields["code"],
                message=fields["message"],
            )
        return UpstreamErrorClassification(
            RETRY_BACKOFF,
            REASON_RATE_LIMITED,
            status_code=status,
            error_type=error_type,
            code=fields["code"],
            message=fields["message"],
        )

    if isinstance(
        error,
        (APITimeoutError, APIConnectionError, asyncio.TimeoutError)
        + tuple(
            getattr(httpx, name)
            for name in (
                "TimeoutException",
                "ConnectError",
                "ConnectTimeout",
                "ReadTimeout",
                "WriteTimeout",
                "PoolTimeout",
                "NetworkError",
            )
            if hasattr(httpx, name)
        ),
    ) or status == 408:
        return UpstreamErrorClassification(
            RETRY_BACKOFF,
            REASON_TIMEOUT,
            status_code=status,
            error_type=error_type,
            code=fields["code"],
            message=fields["message"],
        )

    if isinstance(error, (StreamNotStartedError, EmptyResponseError)):
        return UpstreamErrorClassification(
            RETRY_BACKOFF,
            REASON_TRANSIENT_UPSTREAM,
            status_code=status,
            error_type=error_type,
            code=fields["code"],
            message=fields["message"],
        )

    if is_responses_input_shape_error(error):
        return UpstreamErrorClassification(
            TERMINATE,
            REASON_DETERMINISTIC_REQUEST,
            status_code=status,
            error_type=error_type,
            code=fields["code"],
            message=fields["message"],
        )

    if _is_protocol_adaptation_signal(error):
        return UpstreamErrorClassification(
            RETRY_BACKOFF,
            REASON_PARAMETER_ADAPTATION,
            status_code=status,
            error_type=error_type,
            code=fields["code"],
            message=fields["message"],
        )

    decision = classify_error_fields(
        status,
        error_type=fields["type"] or error_type,
        code=fields["code"],
        message=fields["message"],
        param=fields["param"],
        protocol=protocol,
        vision_request=vision_request,
    )
    # Keep the real Python exception type on the normalized result.
    return UpstreamErrorClassification(
        decision.action,
        decision.reason,
        status_code=decision.status_code,
        error_type=error_type,
        code=decision.code,
        message=decision.message,
        protocol_hint=decision.protocol_hint,
    )




def _inject_web_search_if_needed(model: str, tools: list) -> list:
    """Auto-inject a built-in web search tool for deep-research models that
    require one. No-op for non-DR models or when a search-tool variant is
    already present. Preserves caller-provided tools."""
    if not _is_deep_research_model(model):
        return tools
    existing = {t.get("type") for t in (tools or []) if isinstance(t, dict)}
    for name in _WEB_SEARCH_TOOL_NAMES:
        if name in existing:
            return tools
    return list(tools or []) + [{"type": _WEB_SEARCH_TOOL_NAMES[0]}]

def _is_unknown_web_search_tool_error(error: Exception) -> bool:
    """True when the error indicates an unrecognized tool type that is
    one of the _WEB_SEARCH_TOOL_NAMES variants."""
    s = str(error).lower()
    if not any(kw in s for kw in (
        "unknown tool", "unsupported tool", "not a valid tool",
        "tool not found", "unrecognized tool",
    )):
        return False
    for name in _WEB_SEARCH_TOOL_NAMES:
        if name.lower() in s:
            return True
    return False

def _swap_web_search_tool_name(tools: list, from_name: str, to_name: str) -> list:
    """Return a new list with from_name replaced by to_name in dict type fields."""
    return [
        {**t, "type": to_name} if isinstance(t, dict) and t.get("type") == from_name else t
        for t in tools
    ]

def _is_unsupported_background_error(error: Exception) -> bool:
    """True when a provider rejects the Responses `background` parameter
    (a gateway that doesn't implement background mode). String-based (like
    _is_unknown_web_search_tool_error) to stay testable without constructing
    SDK error objects: requires the word 'background' AND a rejection keyword,
    so prose that merely mentions a background does not match."""
    s = str(error).lower()
    if "background" not in s:
        return False
    return any(kw in s for kw in (
        "unknown parameter", "unsupported parameter", "unsupported",
        "not supported", "unexpected", "not allowed", "invalid parameter",
    ))


def is_stream_unsupported_error(error: Exception) -> bool:
    """True only for a deterministic HTTP 400 rejection of streaming."""
    response = getattr(error, "response", None)
    if not isinstance(error, BadRequestError) and getattr(response, "status_code", None) != 400:
        return False
    s = str(error).lower()
    body = getattr(error, "body", None)
    param = ""
    if isinstance(body, dict):
        detail = body.get("error") or body
        if isinstance(detail, dict):
            param = str(detail.get("param", "")).lower().strip()
            s = " ".join((
                s,
                str(detail.get("message", "")).lower(),
                str(detail.get("code", "")).lower(),
                param,
            ))
    rejection_markers = (
        "unknown parameter",
        "unsupported parameter",
        "unrecognized parameter",
        "unexpected parameter",
        "not supported",
        "unsupported",
        "not allowed",
        "not enabled",
        "must be false",
        "disabled",
    )
    if param:
        normalized_param = param.strip("`'\"")
        if (
            normalized_param not in {"stream", "streaming", "stream_options"}
            and not normalized_param.startswith("stream_options.")
        ):
            return False
        return any(marker in s for marker in rejection_markers)
    if "stream" not in s:
        return False
    parameter_match = re.search(
        r"(?:unknown|unsupported|unrecognized|unexpected)\s+"
        r"(?:request\s+)?parameter\s*[:=]?\s*[`'\"]?"
        r"([a-z_][a-z0-9_.-]*)",
        s,
    )
    if parameter_match:
        mentioned_param = parameter_match.group(1)
        return (
            mentioned_param in {"stream", "streaming", "stream_options"}
            or mentioned_param.startswith("stream_options.")
        )
    return bool(
        re.search(
            r"\bstream(?:ing)?\b[^.\n]{0,40}"
            r"(?:not supported|unsupported|not allowed|not enabled|must be false|disabled)",
            s,
        )
        or re.search(r"(?:does not|doesn't) support[^.\n]{0,30}\bstream(?:ing)?\b", s)
    )


def is_stream_options_unsupported_error(error: Exception) -> bool:
    """True only when a 400 specifically rejects ``stream_options``.

    Such an endpoint may still support streaming, so callers should retry the
    stream once without usage options instead of disabling streaming entirely.
    """
    if not is_stream_unsupported_error(error):
        return False
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        detail = body.get("error") or body
        if isinstance(detail, dict):
            param = str(detail.get("param", "")).lower().strip("`'\" ")
            if param:
                return param == "stream_options" or param.startswith(
                    "stream_options."
                )
    return "stream_options" in str(error).lower()


# Compatibility name retained for the first Responses-vision consumer.
is_responses_stream_unsupported_error = is_stream_unsupported_error

def is_temperature_error(error: Exception) -> bool:
    """Check if a BadRequestError is related to the temperature parameter."""
    if not isinstance(error, BadRequestError):
        return False

    error_str = str(error).lower()
    temperature_keywords = [
        "temperature",
        "only 1 is allowed",
        "invalid temperature",
    ]
    return any(kw in error_str for kw in temperature_keywords)

def is_tool_choice_error(error: Exception) -> bool:
    """Check if a BadRequestError is related to the tool_choice parameter.

    Some OpenAI-compatible providers reject `tool_choice="required"` (or
    a specific-function dict) with a BadRequestError mentioning the
    parameter by name. Match conservatively: only the explicit
    `tool_choice` / `tool choice` token, not the unrelated legacy
    `function_call` surface.
    """
    if not isinstance(error, BadRequestError):
        return False
    error_str = str(error).lower()
    return "tool_choice" in error_str or "tool choice" in error_str

def _route_signal_text(error: Exception) -> str:
    """Message/body text used by the legacy explicit-route predicates.

    ``str(error)`` is retained for backward compatibility with SDKs whose
    message carries the route line.  It is only ever combined with explicit
    route markers below; a bare status code or the words "model", "server" or
    "api" are not route evidence.
    """
    text = str(error)[:8000].lower()
    fields = _structured_error_detail(error)
    return " ".join(
        part
        for part in (
            text,
            fields.get("message", "").lower(),
            fields.get("code", "").lower(),
            fields.get("type", "").lower(),
            fields.get("param", "").lower(),
        )
        if part
    )


def is_responses_endpoint_absent(error: Exception) -> bool:
    """True only when the response explicitly says the route is absent.

    This is a base_url-level property. A True result may populate
    _NO_RESPONSES_ENDPOINT because every model on this base URL would fail the
    Responses route.  A generic 404 (for example a missing model) is *not*
    enough: that used to mark healthy endpoints as missing Responses and send a
    model-not-found failure to the next protocol.
    """
    if is_model_not_found_error(error):
        return False
    s = _route_signal_text(error).replace("no route to host", "")
    if "not implemented" in s and ("responses" in s or "local:convert_request_failed" in s):
        return True
    return _looks_like_route_code(
        _structured_error_detail(error).get("code", "")
    ) or any(kw in s for kw in _ROUTE_MARKERS)

def is_responses_chat_only_model(error: Exception) -> bool:
    """True when Responses rejects this specific model and tells us to use
    chat/completions. This is model-level and must not mark the whole base_url
    as missing the Responses endpoint."""
    return "only supported in v1/chat/completions" in _route_signal_text(error)

def is_endpoint_absent(error: Exception) -> bool:
    """Compatibility wrapper for callers/tests that only need to know whether
    Responses should fall back to chat for this request."""
    return is_responses_endpoint_absent(error) or is_responses_chat_only_model(error)

def is_responses_only_model(error: Exception) -> bool:
    """True when a chat/completions error indicates the model is only served
    via the Responses API (reactive chat -> responses fallback)."""
    return "only supported in v1/responses" in _route_signal_text(error)


_VISION_SHAPE_MARKERS = (
    "should be a valid dictionary",
    "chatcompletioncontentpartimageparam",
    "dict_type",
    "is invalid",
)


def is_responses_vision_shape_error(
    error: Exception, *, vision_request: bool = False
) -> bool:
    """Recognize the one deterministic Responses image-shape incompatibility.

    A provider may expose a Responses endpoint while rejecting the image item
    shape that this client sends.  That is a protocol-local vision fallback,
    not evidence that the model or endpoint is unavailable.  Match only HTTP
    400 errors whose structured message names ``image_url``/``image url`` and
    one of the known schema markers; unrelated 400s must not be rerouted.
    """
    return is_vision_request_shape_error(error, vision_request=vision_request)


def is_vision_request_shape_error(
    error: Exception, *, vision_request: bool = False
) -> bool:
    """Recognize a local payload failure or structured image-shape rejection.

    Cause chains are inspected because protocol probing may wrap the provider's
    400 in ``UpstreamExhaustedError``. Only structured HTTP 400 image fields and
    the provider's explicit 1214 code qualify; unrelated bad requests remain
    ordinary upstream failures.
    """
    current: Optional[BaseException] = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, VisionPayloadError):
            return True
        if _one_vision_request_shape_error(
            current, vision_request=vision_request
        ):
            return True
        current = getattr(current, "__cause__", None) or getattr(
            current, "__context__", None
        )
    return False


def _one_vision_request_shape_error(
    error: BaseException, *, vision_request: bool = False
) -> bool:
    response = getattr(error, "response", None)
    status_code = getattr(response, "status_code", None)
    # This is deliberately a protocol signal, not a prose heuristic.  A
    # missing status (as on many locally-created SDK exceptions) must not
    # reroute a request or alter the session's vision capability.
    if status_code != 400:
        return False

    body = getattr(error, "body", None)
    if not isinstance(body, dict):
        return False
    # OpenAI's status-error factory unwraps a top-level ``error`` member before
    # storing it on ``BadRequestError.body``.  Keep accepting the wrapped form
    # used by older test doubles and compatible SDKs as well.
    err = body.get("error")
    if not isinstance(err, dict):
        err = body
    if not isinstance(err, dict):
        return False
    # Read only structured fields from the provider response.  The SDK's
    # string rendering may repeat arbitrary user/model prose and is not a
    # stable indication of the rejected schema.
    message = " ".join(
        str(err.get(key, "")).lower()
        for key in ("message", "param", "code", "type")
    )
    has_image_shape_marker = (
        "image_url" in message or "image url" in message
    ) and (
        str(err.get("code") or "").strip() == "1214"
        or any(marker in message for marker in _VISION_SHAPE_MARKERS)
    )
    if has_image_shape_marker:
        return True

    if not vision_request:
        return False

    # The gateway's generic 400 identifies the image-bearing user message
    # rather than mentioning an image field.  It is meaningful only when the
    # caller has already established that this is a visual request; the same
    # response on a text request must remain an ordinary upstream failure.
    normalized_message = re.sub(
        r"\s+", " ", str(err.get("message") or "").strip()
    ).casefold()
    return (
        normalized_message == "invalid input"
        and str(err.get("type") or "").strip() == "invalid_request_error"
        and str(err.get("param") or "").strip()
        in {"messages.1.content", "messages[1].content"}
        and not str(err.get("code") or "").strip()
    )


def is_vision_capability_mismatch(error: Exception) -> bool:
    """Return true only for an explicit lack of image-input capability."""
    response = getattr(error, "response", None)
    status_code = getattr(response, "status_code", None)
    text = str(error).lower()
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        err = body.get("error") or {}
        if isinstance(err, dict):
            text = " ".join(
                [text]
                + [str(err.get(key, "")).lower() for key in ("message", "code", "type")]
            )
    if "1210" in text:
        return True
    if status_code != 404 and type(error).__name__ != "NotFoundError":
        return False
    return any(marker in text for marker in ("vision", "image", "multimodal"))


_MAX_TOKEN_FIELDS = ("max_completion_tokens", "max_tokens")
_MAX_TOKEN_REJECTION_MARKERS = (
    "unsupported parameter",
    "unsupported_parameter",
    "not supported",
    "unknown parameter",
    "unrecognized parameter",
    "unrecognized request argument",
    "unexpected parameter",
    "invalid parameter",
    "extra inputs are not permitted",
)
_MAX_TOKEN_REPLACEMENT_RE = re.compile(
    r"use\s+\W{0,2}(max_completion_tokens|max_tokens)\W{0,2}\s*instead"
)
_MAX_TOKEN_USE_RE = re.compile(
    r"\buse\s+\W{0,2}(max_completion_tokens|max_tokens)\b"
)


def max_tokens_field_from_text(text: str) -> Optional[str]:
    """Return the alternate cap field named by a provider rejection message.

    This is the single pure parser shared by SDK error handling and the HTTP
    probe.  It only answers when the text explicitly identifies the completion
    cap field (or names the one replacement field), never for unrelated prose
    that merely mentions a max-token parameter.
    """
    normalized = str(text or "").lower()
    if not any(marker in normalized for marker in _MAX_TOKEN_REJECTION_MARKERS):
        return None
    replacement = _MAX_TOKEN_REPLACEMENT_RE.search(normalized)
    if replacement is None:
        replacement = _MAX_TOKEN_USE_RE.search(normalized)
    if replacement:
        return replacement.group(1)
    mentioned = [field for field in _MAX_TOKEN_FIELDS if field in normalized]
    if len(mentioned) != 1:
        return None
    return (
        "max_tokens"
        if mentioned[0] == "max_completion_tokens"
        else "max_completion_tokens"
    )


def max_tokens_field_from_error(error: Exception) -> Optional[str]:
    """Return the field a provider explicitly says this route accepts."""
    if not isinstance(error, BadRequestError):
        return None
    response = getattr(error, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code is not None and status_code != 400:
        return None
    text = str(error).lower()
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        err = body.get("error") or {}
        if isinstance(err, dict):
            text = " ".join(
                [text]
                + [str(err.get(key, "")).lower() for key in ("message", "param", "code", "type")]
            )
    return max_tokens_field_from_text(text)


def is_max_tokens_field_error(error: Exception) -> bool:
    """Match only an explicit unsupported-field/replacement signal."""
    return max_tokens_field_from_error(error) is not None

def _is_protocol_adaptation_signal(error: Exception) -> bool:
    """Errors that the protocol dispatcher adapts to (switch protocol / drop a
    parameter) rather than retrying — they must always propagate to their
    dedicated handlers and never be caught by generic retry logic."""
    return (is_responses_endpoint_absent(error)
            or is_responses_chat_only_model(error)
            or is_responses_only_model(error)
            or is_vision_request_shape_error(error)
            or is_stream_unsupported_error(error)
            or is_max_tokens_field_error(error)
            or is_temperature_error(error)
            or is_tool_choice_error(error))

_RESPONSES_INPUT_PARAMETER_RE = re.compile(r"\binput\[\d+\]\.")

def is_responses_input_shape_error(error: Exception) -> bool:
    """Return True for deterministic Responses ``input[]`` schema errors.

    These errors identify a concrete invalid field path such as
    ``input[19].tool_calls``. Repeating the same serialized request cannot
    recover, but the caller should still receive ``UpstreamExhaustedError`` so
    the workflow enters its normal Retry/Skip/Terminate HITL gate.
    """
    response = getattr(error, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code is not None and status_code != 400:
        return False
    message = str(error).lower()
    if not _RESPONSES_INPUT_PARAMETER_RE.search(message):
        return False
    return any(marker in message for marker in (
        "unknown parameter",
        "unsupported parameter",
        "unrecognized parameter",
        "unexpected parameter",
        "extra inputs are not permitted",
    ))

def is_transient_probe_error(
    error: Exception, *, vision_request: bool = False
) -> bool:
    """True when an error is a transient upstream blip (retry the SAME protocol),
    as opposed to a deterministic protocol/parameter adaptation signal (switch
    protocol immediately or fall back to a different parameter set).

    Uses a blacklist model: only protocol/parameter adaptation signals return
    False (non-retryable). EVERYTHING else — including unknown/unexpected error
    types and error codes — is treated as potentially transient and retried.
    This is a deliberate design choice: upstream LLM providers return error codes
    inconsistently, so we cannot maintain a reliable whitelist. Retry exhaustion
    always produces UpstreamExhaustedError, which the workflow layer turns into
    a user-facing HITL gate (retry/skip/stop).
    """
    if isinstance(error, UpstreamExhaustedError):
        return False
    if is_vision_request_shape_error(error, vision_request=vision_request):
        return False
    if _is_protocol_adaptation_signal(error):
        return False
    if is_responses_input_shape_error(error):
        return False
    # Authentication, an explicitly missing model, an explicit route rejection
    # and deterministic client errors are terminal.  Everything else keeps the
    # historical blacklist behaviour: retry the SAME protocol within the
    # existing budget.
    return classify_upstream_error(
        error, vision_request=vision_request
    ).action == RETRY_BACKOFF

# Hard-quota markers: a 429 carrying any of these never recovers by waiting
# (monthly budget / billing exhausted), so we surface it immediately.
_HARD_QUOTA_KEYWORDS = (
    "monthly max",
    "auto reload",
    "insufficient_quota",
    "exceeded your current quota",
    "billing hard limit",
)

# Transient-limiter markers: per-window rate limits DO recover by waiting, so a
# message carrying any of these is never treated as a hard quota even if it also
# contains the word "quota" (Google's wording does).
_TRANSIENT_RATE_MARKERS = (
    "per minute",
    "per second",
    "per day",
    "per region",
    "requests per",
    "tokens per",
)

def _is_hard_quota_error(error: Exception) -> bool:
    """True when a 429 is a non-recoverable quota exhaustion (not transient TPM).

    Prefers the SDK error code (OpenAI sets ``insufficient_quota`` for hard
    caps); falls back to narrowed keyword matching that explicitly excludes
    per-window limiter text such as Google's "per minute per region".
    """
    if getattr(error, "code", None) == "insufficient_quota":
        return True
    s = str(error).lower()
    if any(m in s for m in _TRANSIENT_RATE_MARKERS):
        return False
    return any(k in s for k in _HARD_QUOTA_KEYWORDS)
