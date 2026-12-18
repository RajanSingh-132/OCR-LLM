"""Receipt lookup — receiptid / receiptnumber (flexible formats)."""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

from app.domains.lookup.base import GENERIC_LOOKUP_STOPWORDS

INTENT_NAME = "receipt_lookup"
DOMAIN = "receipts"

LOOKUP_VERB_RE = re.compile(
    r"\b(give|get|show|find|lookup|look\s*up|detail|details|info|information|fetch|pull)\b",
    re.I,
)
LIST_RE = re.compile(
    r"\b(list|show|display|find|search|filter|which|all|some|any|give|get)\b.*\breceipts?\b",
    re.I,
)


def _valid_token(raw: str) -> bool:
    if not raw:
        return False
    tok = raw.strip().lower()
    if tok in GENERIC_LOOKUP_STOPWORDS:
        return False
    if tok in {
        "company", "details", "method", "receipt", "customer", "amount",
        "detail", "receipts", "payment", "type",
    }:
        return False
    # Must look like an ID (digits required) — never bare words like "receipt".
    if re.search(r"\d", tok) and len(tok) >= 2:
        return True
    return False


def extract_token(question: str) -> Optional[str]:
    q = question or ""

    m = re.search(
        r"\breceiptnumber\s*[:=]?\s*([A-Za-z0-9][A-Za-z0-9-]{1,30})\b",
        q,
        re.I,
    )
    if m and _valid_token(m.group(1)):
        return m.group(1).strip()

    m = re.search(r"\breceiptid\s*[:=]?\s*(\d+)\b", q, re.I)
    if m:
        return m.group(1).strip()

    m = re.search(
        r"\breceipt\s*(?:no|number|num|#)\s*[:#]?\s*([A-Za-z0-9][A-Za-z0-9-]{1,30})\b",
        q,
        re.I,
    )
    if m and _valid_token(m.group(1)):
        return m.group(1).strip()

    # AFM receipt number shape: R-00000334
    m = re.search(r"\b(R-\d{3,})\b", q, re.I)
    if m:
        return m.group(1).strip()

    return None


def is_list_or_status_question(question: str) -> bool:
    q = question or ""
    if LIST_RE.search(q):
        return True
    if re.search(r"\b(recent|recently|latest|top|some|any)\b.*\breceipts?\b", q, re.I):
        return True
    if re.search(
        r"\breceipts?\b.*\b(customer|company|payment\s*method|currency|type)\b", q, re.I
    ):
        return True
    if re.search(
        r"\b(customer|company|payment\s*method|currency|type)\b.*\breceipts?\b", q, re.I
    ):
        return True
    return False


def try_lookup_intent(
    question: str,
    *,
    history_hint: str = "",
) -> Optional[Dict[str, Any]]:
    q = (question or "").strip()
    if not q:
        return None

    token = extract_token(q)
    fieldish = bool(
        token
        and re.search(
            r"\b(detail|details|amount|outstanding|discount|customer|company|"
            r"payment|method|currency|invoice|order|date|type)\b",
            q,
            re.I,
        )
    )
    if token and (
        LOOKUP_VERB_RE.search(q)
        or len(q.split()) <= 12
        or fieldish
    ):
        return {
            "intent": INTENT_NAME,
            "needs_rag": False,
            "needs_calculation": False,
            "needs_exact_order": True,
            "response_style": "detailed",
            "max_tokens_hint": 900,
            "retrieve_k": 0,
            "record_token": token,
            "order_token": token,
            "reason": "receipt_lookup",
        }

    if is_list_or_status_question(q):
        return None

    return None
