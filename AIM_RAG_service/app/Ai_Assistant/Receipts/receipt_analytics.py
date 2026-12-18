"""
Fleet-wide analytics for Avaal_receipt collection — regex-engine fallback.
The LLM query planner (receipt_query_planner.py) is the primary path; this
module only runs when that planner is disabled or fails.

Receipts have no status lifecycle (unlike invoices) and no location/geo
fields, so this engine is intentionally smaller than invoice_analytics.py:
best/worst receipt by amount, best/worst customer, and a plain period count.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from app.Ai_Assistant.config import checkpoint
from app.tenants.router import (
    get_domain_collection,
    get_domain_metadata_type,
    get_domain_namespace,
)

AMOUNT_FIELDS = ("totalamount", "receiptamount")
OUTSTANDING_FIELDS = ("outstandingamount", "outstandingamt", "outstanding")


def _base_match() -> Dict[str, Any]:
    return {
        "namespace": get_domain_namespace("receipts"),
        "metadata.type": get_domain_metadata_type("receipts"),
    }


def _to_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def _amount_of(doc: Dict[str, Any]) -> Optional[float]:
    for field in AMOUNT_FIELDS:
        amt = _to_float(doc.get(field))
        if amt is not None:
            return amt
    return None


def _outstanding_of(doc: Dict[str, Any]) -> Optional[float]:
    for field in OUTSTANDING_FIELDS:
        amt = _to_float(doc.get(field))
        if amt is not None:
            return amt
    return None


def _parse_iso_datetime(raw: Any) -> Optional[datetime]:
    """Every receipt date field is a proper ISO-8601 string (unlike invoice's
    US-format InvoiceDate/DueDate) — plain fromisoformat, no US-date path."""
    if raw is None or raw == "":
        return None
    text = str(raw).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        try:
            dt = datetime.fromisoformat(text[:19])
        except ValueError:
            return None
    return dt.replace(tzinfo=None)


def detect_period_days(question: str) -> Optional[int]:
    q = (question or "").lower()
    m = re.search(r"\b(?:last|past|previous)\s+(\d+)\s*(day|days|week|weeks|month|months)\b", q)
    if m:
        n = int(m.group(1))
        unit = m.group(2)
        if unit.startswith("day"):
            return max(1, n)
        if unit.startswith("week"):
            return max(1, n * 7)
        return max(1, n * 30)
    if re.search(r"\b(?:last|past|previous)\s+(one\s+)?month\b", q):
        return 30
    if re.search(r"\b(?:last|past|previous)\s+(one\s+)?week\b", q):
        return 7
    return None


def is_best_receipt_question(question: str) -> bool:
    q = (question or "").lower()
    if re.search(r"\bcustomers?\b", q):
        return False
    return bool(
        re.search(
            r"\bbest\s+receipts?\b|"
            r"\b(best|top|highest|maximum|max|largest)\b.*\breceipts?\b|"
            r"\breceipts?\b.*\b(best|highest|maximum|max)\b",
            q,
        )
    )


def is_worst_receipt_question(question: str) -> bool:
    q = (question or "").lower()
    if re.search(r"\bcustomers?\b", q):
        return False
    return bool(
        re.search(
            r"\bworst\s+receipts?\b|"
            r"\b(worst|lowest|minimum|min|smallest)\b.*\breceipts?\b|"
            r"\breceipts?\b.*\b(worst|lowest|minimum|min)\b",
            q,
        )
    )


def is_best_receipt_customer_question(question: str) -> bool:
    q = (question or "").lower()
    if not re.search(r"\bcustomers?\b", q):
        return False
    if not re.search(r"\breceipts?\b", q):
        return False
    return bool(
        re.search(
            r"\b(best|top|most|highest|maximum|max|jyada|sabse\s+jyada)\b|"
            r"\b(worst|least|lowest|minimum|min|fewest|sabse\s+kam|km)\b",
            q,
        )
    )


def is_period_receipts_question(question: str) -> bool:
    q = (question or "").lower()
    if detect_period_days(q) is None:
        return False
    return bool(re.search(r"\b(how many|count|kitne|kitna|receipts?|created)\b", q))


def is_receipt_analytics_question(question: str) -> bool:
    return (
        is_best_receipt_question(question)
        or is_worst_receipt_question(question)
        or is_best_receipt_customer_question(question)
        or is_period_receipts_question(question)
    )


FIELDS = (
    "receiptid", "receiptnumber", "customername", "totalamount",
    "outstandingamount", "currencycode", "companyname",
)


def rank_receipts_by_amount(
    *,
    direction: str = "best",
    limit: int = 5,
) -> Dict[str, Any]:
    """best = highest totalamount. worst = lowest totalamount."""
    limit = max(1, min(int(limit or 5), 25))
    direction = "worst" if str(direction).lower() == "worst" else "best"
    collection = get_domain_collection("receipts")
    projection = {f: 1 for f in FIELDS}
    projection["_id"] = 0

    scored = []
    for doc in collection.find(_base_match(), projection):
        amt = _amount_of(doc)
        if amt is None:
            continue
        row = {f: doc.get(f) for f in FIELDS}
        row["totalamount"] = amt
        row["outstandingamount"] = _outstanding_of(doc)
        scored.append(row)

    scored.sort(key=lambda r: r["totalamount"], reverse=(direction == "best"))

    rows = scored[:limit]
    top = rows[0] if rows else None
    checkpoint("ANALYTICS", f"receipts_by_amount_{direction}", rows=len(rows))
    return {
        "analytics_type": "best_receipt" if direction == "best" else "worst_receipt",
        "direction": direction,
        "definition": "Best receipt = highest totalamount. Worst receipt = lowest totalamount.",
        "response_format": "receiptnumber, amount, customer, outstanding",
        "total_scored": len(scored),
        "rows": rows,
        "top": top,
    }


def rank_customers_by_receipts(
    *,
    direction: str = "best",
    limit: int = 5,
) -> Dict[str, Any]:
    limit = max(1, min(int(limit or 5), 20))
    direction = "worst" if str(direction).lower() == "worst" else "best"
    order = 1 if direction == "worst" else -1
    collection = get_domain_collection("receipts")
    rows = list(
        collection.aggregate(
            [
                {"$match": _base_match()},
                {
                    "$group": {
                        "_id": "$customername",
                        "receipt_count": {"$sum": 1},
                        "total_amount": {
                            "$sum": {
                                "$convert": {
                                    "input": "$totalamount",
                                    "to": "double",
                                    "onError": 0,
                                    "onNull": 0,
                                }
                            }
                        },
                    }
                },
                {"$match": {"_id": {"$nin": [None, ""]}}},
                {"$sort": {"receipt_count": order, "total_amount": order}},
                {"$limit": limit},
            ]
        )
    )
    customers = [
        {
            "customername": r["_id"],
            "receipt_count": int(r["receipt_count"]),
            "total_amount": float(r.get("total_amount") or 0),
        }
        for r in rows
    ]
    top = customers[0] if customers else None
    checkpoint("ANALYTICS", f"receipt_customers_{direction}", rows=len(customers))
    return {
        "analytics_type": (
            "best_receipt_customer" if direction == "best" else "worst_receipt_customer"
        ),
        "direction": direction,
        "definition": f"{'Most' if direction == 'best' else 'Fewest'} receipts per customer.",
        "response_format": "customer -> receipt_count (+ total_amount)",
        "customers": customers,
        "top": top,
    }


def receipts_in_period(
    *,
    days: int = 30,
    date_field: str = "receiptdate",
) -> Dict[str, Any]:
    """Count receipts whose date field falls in the last N days (parsed client-side)."""
    days = max(1, int(days))
    start = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)
    collection = get_domain_collection("receipts")
    projection = {
        "receiptdate": 1,
        "createdon": 1,
        "receiptnumber": 1,
        "customername": 1,
        "totalamount": 1,
        "_id": 0,
    }
    matched = []
    for doc in collection.find(_base_match(), projection):
        raw = doc.get(date_field) if date_field in doc else doc.get("createdon")
        dt = _parse_iso_datetime(raw)
        if not dt or dt < start:
            continue
        matched.append(
            {
                "receiptnumber": doc.get("receiptnumber"),
                "customername": doc.get("customername"),
                "totalamount": doc.get("totalamount"),
                "receiptdate": doc.get("receiptdate"),
            }
        )

    checkpoint("ANALYTICS", "receipts_in_period", days=days, total=len(matched))
    return {
        "analytics_type": "receipts_in_period",
        "days": days,
        "period_start": start.strftime("%Y-%m-%d"),
        "date_field": date_field,
        "matching_receipts": len(matched),
        "sample": matched[:15],
        "definition": f"Receipts with {date_field} in last ~{days} days",
        "response_format": "matching_receipts count + sample rows",
    }


def run_receipt_analytics(
    question: str,
    entities: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    entities = entities or {}
    q = question or ""
    limit = int(entities.get("limit") or 10)
    atype = entities.get("analytics")

    if atype == "worst_receipt" or is_worst_receipt_question(q):
        return rank_receipts_by_amount(direction="worst", limit=limit)

    if atype == "best_receipt" or is_best_receipt_question(q):
        return rank_receipts_by_amount(direction="best", limit=limit)

    if atype in ("best_receipt_customer", "worst_receipt_customer") or is_best_receipt_customer_question(q):
        direction = "worst" if (
            atype == "worst_receipt_customer"
            or re.search(r"\b(worst|least|lowest|fewest|kam|km|minimum|min)\b", q, re.I)
        ) else "best"
        return rank_customers_by_receipts(direction=direction, limit=limit)

    period_days = entities.get("period_days") or detect_period_days(q)
    if atype == "receipts_in_period" or period_days:
        return receipts_in_period(days=int(period_days or 30))

    return receipts_in_period(days=30)


def format_receipt_analytics_for_context(payload: Dict[str, Any]) -> str:
    atype = payload.get("analytics_type")
    lines = [
        "RECEIPT ANALYTICS RESULT (use these exact numbers/rows only):",
        f"analytics_type={atype}",
    ]
    if payload.get("definition"):
        lines.append(f"definition={payload['definition']}")
    if payload.get("response_format"):
        lines.append(f"response_format={payload['response_format']}")

    if atype in ("best_receipt", "worst_receipt"):
        lines.append(f"total_scored={payload.get('total_scored')}")
        top = payload.get("top") or {}
        if top:
            lines.append(
                "top_receipt: "
                f"receiptnumber={top.get('receiptnumber')} "
                f"amount={top.get('totalamount')} "
                f"customer={top.get('customername')}"
            )
        lines.append("ranked_receipts:")
        for i, row in enumerate(payload.get("rows") or [], start=1):
            lines.append(
                f"[{i}] receiptnumber={row.get('receiptnumber')} "
                f"amount={row.get('totalamount')} "
                f"customer={row.get('customername')}"
            )

    elif atype in ("best_receipt_customer", "worst_receipt_customer"):
        lines.append(f"direction={payload.get('direction')}")
        top = payload.get("top") or {}
        if top:
            lines.append(
                f"top_customer={top.get('customername')} "
                f"receipt_count={top.get('receipt_count')} "
                f"total_amount={top.get('total_amount')}"
            )
        lines.append("customers:")
        for i, row in enumerate(payload.get("customers") or [], start=1):
            lines.append(
                f"[{i}] {row.get('customername')} | "
                f"receipts={row.get('receipt_count')} | "
                f"amount={row.get('total_amount')}"
            )

    elif atype == "receipts_in_period":
        lines.append(f"days={payload.get('days')}")
        lines.append(f"period_start={payload.get('period_start')}")
        lines.append(f"matching_receipts={payload.get('matching_receipts')}")

    else:
        lines.append(str(payload))

    if not payload.get("rows") and not payload.get("customers"):
        if payload.get("matching_receipts") in (0, None):
            lines.append("(no receipt analytics rows)")
    return "\n".join(lines)
