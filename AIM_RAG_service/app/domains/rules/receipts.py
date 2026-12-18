"""Receipt domain rules — Avaal_receipt fields + analytics."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from app.domains.rules.base import (
    DomainRules,
    extract_limit,
    merge_session_entities,
    _text_filter,
)
from app.domains.lookup.receipts.lookup import (
    INTENT_NAME as RECEIPT_LOOKUP_INTENT,
    extract_token as extract_receipt_token,
    is_list_or_status_question,
    try_lookup_intent,
)
from app.domains.lookup.base import is_ask_for_record_id_question
from app.Ai_Assistant.calculation_engine import is_calculation_question
from app.Ai_Assistant.Receipts.receipt_analytics import (
    detect_period_days,
    is_best_receipt_customer_question,
    is_best_receipt_question,
    is_period_receipts_question,
    is_receipt_analytics_question,
    is_worst_receipt_question,
)

DOMAIN = "receipts"

FIELD_ID = "receiptid"
FIELD_NUMBER = "receiptnumber"
FIELD_CUSTOMER = "customername"
FIELD_COMPANY = "companyname"
FIELD_AMOUNT = "totalamount"
FIELD_OUTSTANDING = "outstandingamount"
FIELD_DISCOUNT = "discountamount"
FIELD_CURRENCY = "currencycode"
FIELD_DATE = "receiptdate"
FIELD_PAYMENT_METHOD = "paymentmethodname"
FIELD_TYPE = "receipttypename"
FIELD_INVOICE_NUMBERS = "invoicenumbers"
FIELD_ORDER_NUMBERS = "ordernumbers"

LIST_RE = re.compile(
    r"\b(list|show|display|find|search|filter|which|all|some|any|give|get)\b.*\breceipts?\b",
    re.I,
)
RECENT_RE = re.compile(
    r"\b(recent|recently|latest|last\s+\d+|top\s+\d+|some|any)\b.*\breceipts?\b|"
    r"\breceipts?\b.*\b(recent|recently|latest|top)\b",
    re.I,
)
SUM_AMOUNT_RE = re.compile(
    r"\b(total|sum|amount)\b.*\breceipts?\b|\breceipts?\b.*\b(total|sum|amount)\b",
    re.I,
)

STICKY_KEYS = (
    "record_token",
    FIELD_CUSTOMER,
    FIELD_CURRENCY,
    FIELD_COMPANY,
    FIELD_PAYMENT_METHOD,
    "analytics",
    "period_days",
    "sort_by",
    "ascending",
    "limit",
    "focus_fields",
)


def extract_record_token(question: str) -> Optional[str]:
    return extract_receipt_token(question)


def _detect_focus_fields(ql: str) -> List[str]:
    focus: List[str] = []
    checks = [
        (r"\breceipt\s*id\b|\breceiptid\b", [FIELD_ID]),
        (r"\boutstand", [FIELD_OUTSTANDING]),
        (r"\bdiscount", [FIELD_DISCOUNT]),
        (r"\bpayment\s*method\b|\bpaymentmethod\b", [FIELD_PAYMENT_METHOD]),
        (r"\breceipt\s*type\b|\breceipttype\b", [FIELD_TYPE]),
        (r"\breceipt\s*date\b|\breceiptdate\b", [FIELD_DATE]),
        (r"\bcustomer\b", [FIELD_CUSTOMER]),
        (r"\btotal\s*amount\b|\btotalamount\b|\breceiptamount\b", [FIELD_AMOUNT]),
        (r"\binvoice\s*number", [FIELD_INVOICE_NUMBERS]),
        (r"\border\s*number", [FIELD_ORDER_NUMBERS]),
        (r"\bcompany\b", [FIELD_COMPANY]),
        (r"\bcurrency\b", [FIELD_CURRENCY]),
    ]
    for pattern, fields in checks:
        if re.search(pattern, ql, re.I):
            for f in fields:
                if f not in focus:
                    focus.append(f)
    return focus


def extract_entities(
    question: str,
    *,
    session_order_token: Optional[str] = None,
    session_entities: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    q = question or ""
    ql = q.lower()
    entities: Dict[str, Any] = {}

    token = extract_record_token(q)
    if token:
        entities["record_token"] = token

    m = re.search(r"\bcurrency\s*[:=]\s*([A-Za-z]{3})\b", q, re.I)
    if m:
        entities[FIELD_CURRENCY] = m.group(1).upper()
    else:
        m = re.search(r"\b(CAD|USD)\b", q, re.I)
        if m:
            entities[FIELD_CURRENCY] = m.group(1).upper()

    m = re.search(
        r"\b(?:for\s+customer|customer\s*name|customer)\s*(?:is|=|:|#)\s*['\"]?"
        r"([A-Za-z0-9][A-Za-z0-9 &\-./,@]{1,60})",
        q,
        re.I,
    )
    if m:
        name = m.group(1).strip(" .,")
        if name.lower() not in {
            "name", "the", "who", "names", "receipts", "receipt",
        }:
            entities[FIELD_CUSTOMER] = name

    m = re.search(
        r"\b(?:company|company\s*name)\s*(?:is|=|:|#)?\s*['\"]?"
        r"([A-Za-z0-9][A-Za-z0-9 &\-./,]{1,60})",
        q,
        re.I,
    )
    if m:
        company = m.group(1).strip(" .,")
        if company.lower() not in {"for", "wise", "name", "the"}:
            entities[FIELD_COMPANY] = company

    m = re.search(
        r"\bpayment\s*method\s*(?:is|=|:|#)?\s*['\"]?"
        r"([A-Za-z][A-Za-z0-9 &\-./]{1,30})",
        q,
        re.I,
    )
    if m:
        method = m.group(1).strip(" .,")
        if method.lower() not in {"is", "name", "the"}:
            entities[FIELD_PAYMENT_METHOD] = method

    period_days = detect_period_days(q)
    if period_days:
        entities["period_days"] = period_days

    # Analytics markers
    if is_worst_receipt_question(q):
        entities["analytics"] = "worst_receipt"
    elif is_best_receipt_question(q):
        entities["analytics"] = "best_receipt"
    elif is_best_receipt_customer_question(q):
        if re.search(r"\b(worst|least|lowest|fewest|kam|km|minimum|min)\b", ql):
            entities["analytics"] = "worst_receipt_customer"
        else:
            entities["analytics"] = "best_receipt_customer"
    elif is_period_receipts_question(q):
        entities["analytics"] = "receipts_in_period"

    focus = _detect_focus_fields(ql)
    if focus:
        entities["focus_fields"] = focus

    if re.search(r"\b(highest|top|largest|max|most)\b.*\b(amount|total)\b", ql):
        entities["sort_by"] = FIELD_AMOUNT
        entities["ascending"] = False
        entities["limit"] = entities.get("limit") or 5
    elif re.search(r"\b(lowest|smallest|min|least)\b.*\b(amount|total)\b", ql):
        entities["sort_by"] = FIELD_AMOUNT
        entities["ascending"] = True
        entities["limit"] = entities.get("limit") or 5

    if re.search(r"\b(recent|recently|latest|newest)\b", ql):
        entities["sort_by"] = FIELD_ID
        entities["ascending"] = False

    limit = extract_limit(q, default_all=25, some_default=10)
    if limit:
        entities["limit"] = limit
    elif re.search(r"\b(some|any|few)\b", ql):
        entities["limit"] = entities.get("limit") or 10

    if SUM_AMOUNT_RE.search(q) and not entities.get("analytics"):
        entities["needs_sum"] = FIELD_AMOUNT

    merge_session_entities(
        entities,
        question=q,
        session_token=session_order_token,
        session_entities=session_entities,
        sticky_keys=STICKY_KEYS,
        token_key="record_token",
        follow_up_token_triggers=(
            "detail",
            "details",
            "amount",
            "customer",
            "company",
            "payment",
            "method",
            "currency",
            "invoice",
            "order",
        ),
    )
    return entities


def entities_to_mongo_filters(entities: Dict[str, Any]) -> Dict[str, Any]:
    filters: Dict[str, Any] = {}
    if entities.get(FIELD_CUSTOMER):
        filters.update(_text_filter(FIELD_CUSTOMER, str(entities[FIELD_CUSTOMER])))
    if entities.get(FIELD_CURRENCY):
        filters[FIELD_CURRENCY] = str(entities[FIELD_CURRENCY]).upper()
    if entities.get(FIELD_COMPANY):
        filters.update(_text_filter(FIELD_COMPANY, str(entities[FIELD_COMPANY])))
    if entities.get(FIELD_PAYMENT_METHOD):
        filters.update(_text_filter(FIELD_PAYMENT_METHOD, str(entities[FIELD_PAYMENT_METHOD])))
    return filters


def has_list_filters(entities: Dict[str, Any]) -> bool:
    return bool(entities_to_mongo_filters(entities))


def classify_intent_local(
    question: str,
    *,
    history_hint: str = "",
) -> Optional[Dict[str, Any]]:
    q = (question or "").strip()
    if not q:
        return None

    if is_ask_for_record_id_question(
        q, domain_noun="receipts?", has_token=bool(extract_receipt_token(q))
    ):
        return {
            "intent": "ask_for_record_id",
            "needs_rag": False,
            "needs_calculation": False,
            "needs_exact_order": False,
            "response_style": "short",
            "max_tokens_hint": 80,
            "retrieve_k": 0,
            "reason": "receipt_details_without_token",
        }

    if is_receipt_analytics_question(q):
        return {
            "intent": "analytics",
            "needs_rag": False,
            "needs_calculation": False,
            "needs_analytics": True,
            "needs_exact_order": False,
            "response_style": "medium",
            "max_tokens_hint": 450,
            "retrieve_k": 0,
            "reason": "receipt_analytics",
        }

    lookup_hit = try_lookup_intent(q, history_hint=history_hint)
    if lookup_hit:
        return lookup_hit

    peek = extract_entities(q)
    if peek.get("record_token") and peek.get("focus_fields"):
        return {
            "intent": RECEIPT_LOOKUP_INTENT,
            "needs_rag": False,
            "needs_calculation": False,
            "needs_exact_order": True,
            "response_style": "detailed",
            "max_tokens_hint": 900,
            "retrieve_k": 0,
            "record_token": peek["record_token"],
            "order_token": peek["record_token"],
            "reason": "receipt_field_lookup",
        }

    wants_recent = bool(
        RECENT_RE.search(q) or re.search(r"\b(recent|recently|latest|newest|some|any)\b", q, re.I)
    )
    has_filters = bool(entities_to_mongo_filters(peek))

    if is_list_or_status_question(q) and not is_calculation_question(q):
        if wants_recent and not has_filters:
            return {
                "intent": "list_recent",
                "needs_rag": False,
                "needs_calculation": False,
                "needs_exact_order": False,
                "response_style": "medium",
                "max_tokens_hint": 400,
                "retrieve_k": 0,
                "reason": "recent_receipts",
            }
        return {
            "intent": "list_filter",
            "needs_rag": False,
            "needs_calculation": False,
            "needs_exact_order": False,
            "response_style": "medium",
            "max_tokens_hint": 450,
            "retrieve_k": 0,
            "reason": "receipt_status_or_list",
        }

    if wants_recent and not is_calculation_question(q):
        return {
            "intent": "list_recent",
            "needs_rag": False,
            "needs_calculation": False,
            "needs_exact_order": False,
            "response_style": "medium",
            "max_tokens_hint": 400,
            "retrieve_k": 0,
            "reason": "recent_receipts",
        }

    if (
        LIST_RE.search(q)
        or re.search(r"\breceipts?\b.*\b(customer|company|payment\s*method)\b", q, re.I)
        or re.search(r"\b(customer|company|payment\s*method)\b.*\breceipts?\b", q, re.I)
    ) and not re.search(r"\b(how many|count|total|sum|kitne|kitna)\b", q, re.I):
        return {
            "intent": "list_filter",
            "needs_rag": False,
            "needs_calculation": False,
            "needs_exact_order": False,
            "response_style": "medium",
            "max_tokens_hint": 450,
            "retrieve_k": 0,
            "reason": "receipt_filtered_list",
        }

    if is_calculation_question(q) or SUM_AMOUNT_RE.search(q):
        return {
            "intent": "calculation",
            "needs_rag": False,
            "needs_calculation": True,
            "needs_exact_order": False,
            "response_style": "medium",
            "max_tokens_hint": 250,
            "retrieve_k": 0,
            "reason": "receipt_calculation",
        }

    return None


def plan_tools(
    intent: str,
    entities: Dict[str, Any],
    intent_info: Dict[str, Any],
) -> List[str]:
    from app.Ai_Assistant.tools import (
        TOOL_COUNT,
        TOOL_GET_RECORD,
        TOOL_LIST_RECENT,
        TOOL_RUN_ANALYTICS,
        TOOL_SEARCH,
        TOOL_SEMANTIC_RAG,
    )

    tools: List[str] = []
    intent = (intent or "").lower()

    if intent == "ask_for_record_id":
        return []

    if intent == "analytics" or intent_info.get("needs_analytics") or entities.get("analytics"):
        tools.append(TOOL_RUN_ANALYTICS)
        return tools

    if intent == "calculation" or intent_info.get("needs_calculation"):
        tools.append(TOOL_COUNT)

    token = entities.get("record_token") or intent_info.get("record_token")
    if (
        intent in (RECEIPT_LOOKUP_INTENT, "record_lookup", "order_lookup")
        or intent_info.get("needs_exact_order")
    ):
        if token:
            entities["record_token"] = token
            tools.append(TOOL_GET_RECORD)

    if intent in ("list_filter", "filter") or (
        has_list_filters(entities) and TOOL_GET_RECORD not in tools
    ):
        tools.append(TOOL_SEARCH)

    if intent == "list_recent":
        tools.append(TOOL_LIST_RECENT)

    if intent_info.get("needs_rag") or intent == "open_qa":
        if (
            TOOL_SEARCH not in tools
            and TOOL_GET_RECORD not in tools
            and TOOL_COUNT not in tools
            and TOOL_RUN_ANALYTICS not in tools
        ):
            tools.append(TOOL_SEMANTIC_RAG)

    seen: set[str] = set()
    ordered: List[str] = []
    for t in tools:
        if t not in seen:
            seen.add(t)
            ordered.append(t)
    return ordered


RULES = DomainRules(
    name=DOMAIN,
    extract_entities=extract_entities,
    classify_intent_local=classify_intent_local,
    entities_to_mongo_filters=entities_to_mongo_filters,
    has_list_filters=has_list_filters,
    plan_tools=plan_tools,
    extract_record_token=extract_record_token,
    sticky_entity_keys=STICKY_KEYS,
)
