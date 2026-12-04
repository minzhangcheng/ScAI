"""Shared credential checks for model-provider keys.

ScAI issues its own API keys with the ``scai_`` prefix.  Those are not
model-provider credentials; pasting one into a model field produced opaque
401s or empty agent output, so every save path rejects it up front and the
LLM clients repeat the check for configs saved before that validation existed.
"""
from __future__ import annotations

from typing import Optional

SCAI_API_KEY_MISUSE = (
    "这是 ScAI API key，请填写模型服务的 key"
    " / This is a ScAI API key; enter the model provider's key instead"
)


def reject_scai_api_key(value: Optional[str]) -> Optional[str]:
    """Return ``value`` unchanged unless it is a ScAI API key.

    Kept in a tiny module so model schemas and LLM clients can share the check
    without importing the FastAPI auth layer (and its database dependencies).
    """
    text = str(value or "")
    if text.startswith("scai_"):
        raise ValueError(SCAI_API_KEY_MISUSE)
    return value
