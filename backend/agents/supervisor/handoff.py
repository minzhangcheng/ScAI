"""Supervisor-generated bounded run handoff."""
from __future__ import annotations

import logging
from typing import Any, Dict

from ...constants import NO_OUTPUT_TOKEN_CAP
from ...services.working_memory.handoff import render_handoff_request_prompt

logger = logging.getLogger(__name__)


class HandoffMixin:
    async def generate_run_handoff(self, request: Dict[str, Any]) -> str:
        """One bounded model call; the host validates and stores the result."""
        prompt = render_handoff_request_prompt(request)
        self.refresh_runtime_config_if_needed()
        self._set_llm_context()
        response = await self._budgeted_text_call(
            self.llm_client.chat,
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You write concise run handoffs for a bioinformatics "
                        "executor. Return strict JSON only. Handoffs are "
                        "summaries, never evidence."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=NO_OUTPUT_TOKEN_CAP,
            prefer_stream=True,
        )
        return response.content or ""
