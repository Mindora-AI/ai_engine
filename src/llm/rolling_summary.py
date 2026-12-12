"""Rolling conversation summarization when context budget requires folding older turns."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

from src.memory.prompts import ROLLING_SUMMARY_SYSTEM

DEFAULT_ROLLING_SUMMARY_MAX_CHARS = int(
    os.environ.get("MWIZERWA_ROLLING_SUMMARY_MAX_CHARS", "6000")
)


def rolling_summary_within_bound(text: str) -> bool:
    limit = DEFAULT_ROLLING_SUMMARY_MAX_CHARS
    return limit <= 0 or len(text.strip()) <= limit

ROLLING_SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {"summary_text": {"type": "string"}},
    "required": ["summary_text"],
}


def _validate_summary_text_field(text: str) -> Optional[str]:
    if not isinstance(text, str):
        return None
    cleaned = text.strip()
    if not cleaned:
        return None
    if not rolling_summary_within_bound(cleaned):
        return None
    return cleaned


def _unescape_partial_json_string(fragment: str) -> str:
    try:
        return json.loads(f'"{fragment}"')
    except json.JSONDecodeError:
        return (
            fragment.replace("\\n", "\n")
            .replace('\\"', '"')
            .replace("\\\\", "\\")
            .strip()
        )


def parse_rolling_summary_auxiliary_object(
    content: str,
    finish_reason: Optional[str],
) -> Optional[Dict[str, Any]]:
    """
  Parse rolling-summary auxiliary JSON. Strict parse first; on generation limit only,
  salvage a truncated summary_text when the payload structure is identifiable.
  Returns None when output cannot be validated safely.
  """
    raw = (content or "").strip()
    if not raw:
        return None

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        if finish_reason != "length":
            return None
        if '"summary_text"' not in raw:
            return None
        match = re.search(r'"summary_text"\s*:\s*"(.*)', raw, re.DOTALL)
        if not match:
            return None
        partial_value = match.group(1)
        summary = _validate_summary_text_field(_unescape_partial_json_string(partial_value))
        if summary is None:
            return None
        return {"summary_text": summary}

    if not isinstance(data, dict):
        return None
    summary = _validate_summary_text_field(data.get("summary_text"))
    if summary is None:
        return None
    return {"summary_text": summary}


def _format_turn_pairs(pairs: List[Dict[str, str]]) -> str:
    lines = []
    for msg in pairs:
        role = msg.get("role", "user")
        content = (msg.get("content") or "").strip()
        if content:
            lines.append(f"{role.upper()}: {content}")
    return "\n".join(lines)


def merge_turns_into_summary(
    llm,
    existing_summary: str,
    pairs_to_fold: List[Dict[str, str]],
) -> Optional[str]:
    """
    Returns updated summary_text or None on failure (caller should fall back to trim-only).
    """
    if not pairs_to_fold:
        return existing_summary or None

    payload = {
        "existing_summary": existing_summary.strip(),
        "new_turns": _format_turn_pairs(pairs_to_fold),
    }
    messages = [
        {"role": "system", "content": ROLLING_SUMMARY_SYSTEM},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    try:
        if not hasattr(llm, "generate_auxiliary_json"):
            return None
        data = llm.generate_auxiliary_json(
            messages,
            schema=ROLLING_SUMMARY_SCHEMA,
            max_tokens=384,
            purpose="rolling_summary",
        )
        text = _validate_summary_text_field(data.get("summary_text"))
        return text
    except Exception:
        return None


def rolling_summary_appendix_for_system(summary: str) -> str:
    """Text merged into the leading per-turn system message (not a second system role)."""
    text = summary.strip()
    if not text:
        return ""
    return (
        "[Conversation Summary — older turns compressed; do not treat as new user input]\n"
        f"{text}"
    )


def merge_rolling_summary_into_system_content(
    system_content: str, rolling_summary: str
) -> str:
    appendix = rolling_summary_appendix_for_system(rolling_summary)
    if not appendix:
        return system_content
    return f"{system_content}\n\n{appendix}"


def summary_context_message(summary: str) -> Dict[str, str]:
    """Separate system message shape (legacy); inference uses merge into leading system."""
    appendix = rolling_summary_appendix_for_system(summary)
    return {"role": "system", "content": appendix}