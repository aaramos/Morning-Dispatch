"""Structured repair engine for invalid LLM planner outputs."""

from __future__ import annotations

import json
import logging
from typing import Any, Awaitable, Callable, Dict, Optional

from backend.agents.research.prompts import REPAIR_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


async def attempt_structured_repair(
    raw_response: str,
    validation_error: str,
    repair_llm_call: Callable[[str, str], Awaitable[str]],
    *,
    contract: str = "",
) -> Optional[Dict[str, Any]]:
    """Attempt one structured repair turn on an invalid planner response."""
    user_prompt = (
        f"The following JSON response failed validation:\n"
        f"Validation Error: {validation_error}\n\n"
        f"Original Response:\n{raw_response}\n\n"
        f"{contract}\n\n"
        f"Please repair the JSON and return only valid JSON adhering to the schema."
    )

    try:
        repaired_text = await repair_llm_call(REPAIR_SYSTEM_PROMPT, user_prompt)
        # Extract JSON substring if wrapped in markdown block
        cleaned = repaired_text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        data = json.loads(cleaned)
        if isinstance(data, dict) and "action" in data:
            return data
    except Exception as exc:
        logger.warning("Structured repair failed: %s", exc)

    return None
