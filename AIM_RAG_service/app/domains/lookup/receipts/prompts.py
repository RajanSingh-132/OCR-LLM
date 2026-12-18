"""
Backward-compatible re-exports — canonical prompts live in app.System_prompt.receipt_prompt.
"""
from app.System_prompt.receipt_prompt import (
    RECEIPT_ASK_PROMPT,
    RECEIPT_CONVERSATION_PROMPT,
    RECEIPT_GREETING_PROMPT,
    RECEIPT_LOOKUP_PROMPT,
    RECEIPT_SYSTEM_PROMPT,
)

__all__ = [
    "RECEIPT_ASK_PROMPT",
    "RECEIPT_CONVERSATION_PROMPT",
    "RECEIPT_GREETING_PROMPT",
    "RECEIPT_LOOKUP_PROMPT",
    "RECEIPT_SYSTEM_PROMPT",
]
