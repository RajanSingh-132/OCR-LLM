"""
Initial load (first sync of a tenant), shared by the domain sync modules.

A domain module (order_live_api, trip_live_api, invoice_live_api) supports it
by defining:
  DOMAIN                         "order" / "trip" / "invoice"
  run_one_cycle(corporate_id, page_size=, max_pages=, timeout=, initial=)
  INITIAL_LOAD_PAGE_SIZE, INITIAL_LOAD_MAX_PAGES, INITIAL_LOAD_REQUEST_TIMEOUT
  INITIAL_LOAD_STATE_DOC_ID      flag doc id in the tenant's sync_state collection
  SYNC_STATE_COLLECTION, _db_name(corporate_id)

"Done" flag: doc INITIAL_LOAD_STATE_DOC_ID in <tenant DB>.sync_state. It is set ONLY when
the load finished without an error, and NOT when the API reported records but
returned none. No flag -> the next cycle runs the initial load again.

The flag is read from Mongo every time (no in-process cache), so
reset() / scripts/reset_initial_load.py take effect on the running service's
next cycle. A tenant whose FIRST attempt failed is remembered (in memory) so
the per-domain main() loops can retry it without pausing everyone again.
"""
from __future__ import annotations

import datetime
import logging
import threading
from typing import Any, Dict, List, Set, Tuple

from app.mongo_client import get_mongo_collection
from app.sync import catch_up

logger = logging.getLogger("app.sync.initial_load")

_failed: Set[Tuple[str, str]] = set()
_lock = threading.Lock()


def supports(mod) -> bool:
    return hasattr(mod, "INITIAL_LOAD_STATE_DOC_ID")


def data_ready_doc_id(mod) -> str:
    """Must match app/tenants/mapping.py is_domain_data_ready()."""
    return f"{mod.DOMAIN}_data_ready"


def _key(mod, corporate_id: str) -> Tuple[str, str]:
    return (mod.DOMAIN, corporate_id)


def _state_collection(mod, corporate_id: str):
    return get_mongo_collection(
        mod.SYNC_STATE_COLLECTION, mod._db_name(corporate_id), ensure_indexes=False
    )


def is_done(mod, corporate_id: str) -> bool:
    """True once this domain's initial load finished for the tenant. Read from
    Mongo each time (one small indexed lookup) so a reset is seen at once."""
    doc = _state_collection(mod, corporate_id).find_one(
        {"_id": mod.INITIAL_LOAD_STATE_DOC_ID}, {"_id": 1}
    )
    return doc is not None


def has_failed(mod, corporate_id: str) -> bool:
    return _key(mod, corporate_id) in _failed


def needs_first_attempt(mod, corporate_id: str, log: logging.Logger) -> bool:
    """Initial load not done and not tried-and-failed yet. Never raises."""
    if not supports(mod) or has_failed(mod, corporate_id):
        return False
    try:
        return not is_done(mod, corporate_id)
    except Exception:  # noqa: BLE001 - Mongo hiccup: treat as regular this cycle
        log.exception("[%s] could not read %s initial-load flag", corporate_id, mod.DOMAIN)
        return False


def pending_first_loads(mod, corporate_ids: List[str], log: logging.Logger) -> List[str]:
    return [c for c in corporate_ids if needs_first_attempt(mod, c, log)]


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _mark_done(mod, corporate_id: str, status: Dict[str, Any]) -> None:
    received = _as_int(status.get("records_received"))
    reported = _as_int(status.get("reported_total_count"))
    summary = {
        "done_at": datetime.datetime.now(datetime.timezone.utc),
        "page_size": mod.INITIAL_LOAD_PAGE_SIZE,
        "records_received": received,
        "reported_total_count": status.get("reported_total_count"),
        "documents_inserted": status.get("documents_inserted", 0),
        # More records than INITIAL_LOAD_MAX_PAGES x page size: the newest ones
        # were loaded, the oldest were not.
        "truncated": bool(reported and received < reported),
    }
    state = _state_collection(mod, corporate_id)
    state.update_one(
        {"_id": mod.INITIAL_LOAD_STATE_DOC_ID}, {"$set": summary}, upsert=True
    )
    # Permanent marker read by the AI API (app/tenants/mapping.py): the first
    # load finished, so questions are answered. reset() does NOT remove it -
    # during a reload the old data is still there to answer from.
    state.update_one(
        {"_id": data_ready_doc_id(mod)},
        {"$setOnInsert": {"first_ready_at": summary["done_at"]}},
        upsert=True,
    )
    with _lock:
        _failed.discard(_key(mod, corporate_id))


def run(mod, corporate_id: str) -> Dict[str, Any]:
    """Pull the last RECENT_MONTHS months in INITIAL_LOAD_PAGE_SIZE pages,
    embed + insert, then set the done flag. Raises on failure (and remembers
    the failure so the next attempt doesn't pause the regular sync)."""
    try:
        status = mod.run_one_cycle(
            corporate_id,
            page_size=mod.INITIAL_LOAD_PAGE_SIZE,
            max_pages=mod.INITIAL_LOAD_MAX_PAGES,
            timeout=mod.INITIAL_LOAD_REQUEST_TIMEOUT,
            initial=True,
        )
        reported = _as_int(status.get("reported_total_count"))
        if reported > 0 and _as_int(status.get("records_received")) == 0:
            # API glitch: it says records exist but sent none. Marking this
            # done would skip the 3-month load forever.
            raise RuntimeError(
                f"{mod.DOMAIN} API reported {reported} records but returned none; "
                "initial load NOT marked done, will retry"
            )
    except Exception:
        with _lock:
            _failed.add(_key(mod, corporate_id))
        raise
    _mark_done(mod, corporate_id, status)
    return status


def reset(mod, corporate_id: str, *, watermark: bool = False) -> Dict[str, bool]:
    """Remove the done flag so the next cycle runs the full 3-month initial
    load again (already stored records are skipped, not re-embedded).
    watermark=True also drops the catch-up watermark."""
    flag = _state_collection(mod, corporate_id).delete_one(
        {"_id": mod.INITIAL_LOAD_STATE_DOC_ID}
    ).deleted_count > 0
    wm = catch_up.delete_watermark(mod, corporate_id) if watermark else False
    with _lock:
        _failed.discard(_key(mod, corporate_id))
    return {"flag_removed": flag, "watermark_removed": wm}
