"""
Catch-up after downtime, shared by the order / trip / invoice sync modules.

Problem: after the initial load, a regular cycle reads only the newest 15
records. If the API, network, Mongo or Bedrock was down for a while and more
than 15 records changed meanwhile, the older ones would never be read again.

Fix: a watermark per tenant + domain in <tenant DB>.sync_state
    _id = "<domain>_watermark", synced_until = newest "last changed" time
"Last changed" = modifiedon, or createdon when modifiedon is empty (new
invoices have modifiedon = null). The search APIs sort newest first on
exactly that value (checked on the live API for order, trip and invoice).

Regular cycle:
  1. Read page 1 (15 records).
  2. A record OLDER than the watermark is on that page -> no gap, done.
  3. Otherwise -> catch-up: read CATCH_UP_PAGE_SIZE-record pages until a
     record older than the watermark shows up, or the data ends, at most
     CATCH_UP_MAX_PAGES pages.
  4. The watermark moves forward ONLY when the cycle finished without an
     error AND the fetch was complete. A failed or partial catch-up keeps the
     old watermark, so the next cycle pages back to the same point; records
     saved before the failure are skipped by the id + createdon + modifiedon
     match (no duplicates, no second embedding).
  5. Cap reached without reaching the watermark -> reload_needed: the caller
     clears the initial-load flag so the full 3-month load runs again.
  6. Nothing stored yet (no watermark) but the initial load got 0 records
     and the API now reports more records than page 1 holds -> the API
     wrongly answered "no records" during the initial load (e.g. while it was
     broken) -> reload_needed as well, so the 3 months are loaded after all.

The initial load always reads everything (no watermark) and sets the
watermark when it succeeds.
"""
from __future__ import annotations

import datetime
import logging
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from app.mongo_client import get_mongo_collection

logger = logging.getLogger("app.sync.catch_up")

CATCH_UP_PAGE_SIZE = 100
CATCH_UP_MAX_PAGES = 10          # at most 1000 records per catch-up cycle

MODIFIED_KEYS = ("modifiedon", "ModifiedOn")
CREATED_KEYS = ("createdon", "CreatedOn")

ParseFn = Callable[[Any], Optional[datetime.datetime]]


def watermark_doc_id(mod) -> str:
    return f"{mod.DOMAIN}_watermark"


def _first(record: Dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return value
    return None


def _aware(dt: Optional[datetime.datetime]) -> Optional[datetime.datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(datetime.timezone.utc)


def last_changed(record: Dict[str, Any], parse: ParseFn) -> Optional[datetime.datetime]:
    """modifiedon, else createdon, as an aware UTC datetime (None if neither)."""
    value = _first(record, MODIFIED_KEYS)
    if value is None:
        value = _first(record, CREATED_KEYS)
    return _aware(parse(value)) if value is not None else None


def newest(records: List[Dict[str, Any]], parse: ParseFn) -> Optional[datetime.datetime]:
    stamps = [t for t in (last_changed(r, parse) for r in records) if t is not None]
    return max(stamps) if stamps else None


def page_reaches(records: List[Dict[str, Any]], watermark: datetime.datetime,
                 parse: ParseFn) -> bool:
    """True when the page holds a record changed strictly BEFORE the watermark,
    i.e. everything newer has now been read. Strict '<' so records sharing the
    watermark's exact timestamp are read again (they are skipped as unchanged)."""
    return any(t is not None and t < watermark
               for t in (last_changed(r, parse) for r in records))


# ------------------------------------------------------------ watermark ---
def _state(mod, corporate_id: str):
    return get_mongo_collection(
        mod.SYNC_STATE_COLLECTION, mod._db_name(corporate_id), ensure_indexes=False
    )


def _newest_in_mongo(mod, corporate_id: str) -> Optional[datetime.datetime]:
    """Newest last-changed time already stored for this tenant + domain. Used
    once for tenants loaded before watermarks existed."""
    collection = get_mongo_collection(
        mod.COLLECTION_NAME, mod._db_name(corporate_id), ensure_indexes=False
    )
    projection = {k: 1 for k in MODIFIED_KEYS + CREATED_KEYS}
    best: Optional[datetime.datetime] = None
    for doc in collection.find({"namespace": mod.NAMESPACE}, projection):
        t = last_changed(doc, mod._parse_datetime)
        if t is not None and (best is None or t > best):
            best = t
    return best


def load_watermark(mod, corporate_id: str) -> Optional[datetime.datetime]:
    doc = _state(mod, corporate_id).find_one({"_id": watermark_doc_id(mod)})
    if doc and doc.get("synced_until"):
        return _aware(doc["synced_until"])
    # No watermark yet (tenant loaded before this feature): start from the
    # newest record already in Mongo, so a gap since then is still caught up.
    start = _newest_in_mongo(mod, corporate_id)
    if start is not None:
        save_watermark(mod, corporate_id, start, source="initialized_from_mongo")
        logger.info("[%s] %s watermark initialized from Mongo: %s",
                    corporate_id, mod.DOMAIN, start.isoformat())
    return start


def save_watermark(mod, corporate_id: str, when: Optional[datetime.datetime],
                   *, source: str) -> Optional[datetime.datetime]:
    """Move the watermark forward to `when` (never backwards). Returns the
    watermark now stored."""
    state = _state(mod, corporate_id)
    doc_id = watermark_doc_id(mod)
    current_doc = state.find_one({"_id": doc_id}) or {}
    current = _aware(current_doc.get("synced_until"))
    now = datetime.datetime.now(datetime.timezone.utc)
    if when is None or (current is not None and when <= current):
        if current_doc:
            state.update_one({"_id": doc_id}, {"$set": {"checked_at": now}})
        return current
    state.update_one(
        {"_id": doc_id},
        {"$set": {"synced_until": when, "updated_at": now, "checked_at": now,
                  "source": source}},
        upsert=True,
    )
    return when


def delete_watermark(mod, corporate_id: str) -> bool:
    result = _state(mod, corporate_id).delete_one({"_id": watermark_doc_id(mod)})
    return result.deleted_count > 0


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _missed_by_empty_initial_load(mod, corporate_id: str, records: List[Dict[str, Any]],
                                  stats: Dict[str, Any]) -> bool:
    """True when the initial load was marked done with 0 records from the API,
    yet the API now reports more records than this page returned, so older
    records were never loaded. Only an EMPTY initial load counts, so a reload
    that receives records (even if all are filtered out) never repeats."""
    reported = _as_int(stats.get("reported_total_count"))
    if reported <= len(records):
        return False
    flag = _state(mod, corporate_id).find_one(
        {"_id": getattr(mod, "INITIAL_LOAD_STATE_DOC_ID", None)}, {"records_received": 1}
    )
    if flag is None or _as_int(flag.get("records_received")) > 0:
        return False
    logger.warning("[%s] %s: initial load got 0 records but the API now reports %d "
                   "-> full 3-month reload next cycle", corporate_id, mod.DOMAIN, reported)
    return True


# ---------------------------------------------------------------- fetch ---
def fetch(mod, fetch_fn, corporate_id: str, from_date: Optional[str],
          to_date: Optional[str], *, page_size: int, max_pages: int, timeout: int,
          initial: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """Fetch for one cycle. Returns (records, fetch_stats, plan); pass `plan`
    to finish() after the records were stored without an error."""
    if initial:
        records, stats = fetch_fn(corporate_id, from_date, to_date, page_size=page_size,
                                  max_pages=max_pages, timeout=timeout, stop_at=None)
        return records, stats, {"mode": "initial", "watermark_before": None,
                                "save": True, "reload_needed": False}

    watermark = load_watermark(mod, corporate_id)
    records, stats = fetch_fn(corporate_id, from_date, to_date, page_size=page_size,
                              max_pages=max_pages, timeout=timeout, stop_at=watermark)
    if watermark is None:
        # Nothing stored yet: this page sets the first watermark.
        reload_needed = _missed_by_empty_initial_load(mod, corporate_id, records, stats)
        return records, stats, {"mode": "first_watermark", "watermark_before": None,
                                "save": True, "reload_needed": reload_needed}
    if stats.get("complete"):
        return records, stats, {"mode": "regular", "watermark_before": watermark,
                                "save": True, "reload_needed": False}

    # Page 1 is all newer than the watermark -> there may be a gap.
    logger.info("[%s] %s: %d newest records all changed after %s -> catch-up "
                "(pages of %d, max %d pages)", corporate_id, mod.DOMAIN, len(records),
                watermark.isoformat(), CATCH_UP_PAGE_SIZE, CATCH_UP_MAX_PAGES)
    records, stats = fetch_fn(corporate_id, from_date, to_date,
                              page_size=CATCH_UP_PAGE_SIZE, max_pages=CATCH_UP_MAX_PAGES,
                              timeout=timeout, stop_at=watermark)
    complete = bool(stats.get("complete"))
    if not complete:
        logger.warning("[%s] %s: catch-up read %d records without reaching %s -> "
                       "full 3-month reload next cycle", corporate_id, mod.DOMAIN,
                       len(records), watermark.isoformat())
    return records, stats, {"mode": "catch_up", "watermark_before": watermark,
                            "save": complete, "reload_needed": not complete}


def finish(mod, corporate_id: str, records: List[Dict[str, Any]],
           plan: Dict[str, Any]) -> Dict[str, Any]:
    """Call ONLY after the cycle stored its records without an error."""
    after = plan["watermark_before"]
    if plan["save"]:
        after = save_watermark(mod, corporate_id, newest(records, mod._parse_datetime),
                               source=plan["mode"])
    before = plan["watermark_before"]
    return {
        "mode": plan["mode"],
        "watermark_before": before.isoformat() if before else None,
        "watermark_after": after.isoformat() if after else None,
        "reload_needed": plan["reload_needed"],
    }
