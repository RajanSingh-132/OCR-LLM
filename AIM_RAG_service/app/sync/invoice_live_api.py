"""
Live invoice sync daemon — polls the Avaal Web API every SLEEP_SECONDS and
keeps MongoDB in sync with the latest PAGE_SIZE invoice records.

  python -m app.sync.invoice_live_api
  (or)  python app/sync/invoice_live_api.py

Runs forever until Ctrl+C. Tenants: every company database on the Mongo
server, re-read each cycle; a new corporate_id in an AI API payload creates
its database (app/tenants/provisioning.py; a non-empty CORPORATE_IDS overrides
this for manual testing). Each is sent as the `corporateid` header; all
tenants go on one queue drained by MAX_PARALLEL_TENANTS worker threads
(app/sync/tenant_source.py). Each tenant's records go to the Mongo database
named after its corporate_id.
Same design as app/sync/order_live_api.py — see that file's docstring for
the full rationale (crash-safety, 30s cadence, daily purge, parallel
embedding).

Normally run through app/sync/live_sync.py, which syncs each tenant
order -> trip -> invoice in that order; this file's own main() syncs invoices only.

API contract (confirmed against a live browser request, NOT guessed):
  POST https://beta.afmsuite.ai/api/Invoice/search
  header: corporateid: <tenant>
  body:   SEARCH_BODY (same as the AFM web UI sends)
  response: {success, errorMessage, totalCount, page, pageSize, totalPages,
             results: [ ...invoice records... ]}
  Record fields are lowercase (invoiceid, invoicenumber, createdon,
  modifiedon); `_first_present()` also accepts the PascalCase spellings the
  old getinvoicelistdata API used, so documents stored earlier still match.
  fromDate/toDate are applied by this endpoint even with dateType "".

Initial load: the first time a tenant is seen (no initial-load flag in its
sync_state collection), its invoices are pulled in pages of
INITIAL_LOAD_PAGE_SIZE (200) instead of PAGE_SIZE (15); see
app/sync/initial_load.py. After that, the regular flow below is used.

Each regular cycle, PER TENANT:
  1. POST /api/Invoice/search (header corporateid: <tenant>, page=1,
     pageSize=PAGE_SIZE, sorted modifiedon DESC, last RECENT_MONTHS months)
     -> the PAGE_SIZE most recently modified records.
  2. Keep only records whose date field (DATE_FIELDS, first present wins) is
     within the last RECENT_MONTHS months — checked client-side.
  3. For each record, look it up by InvoiceNumber (DUPLICATE_FIELDS, first
     present wins) in that tenant's collection and compare `createdon` +
     `modifiedon`:
       - InvoiceNumber not stored yet     -> new: embed + insert.
       - stored, both dates equal         -> unchanged: skip (no embedding).
       - stored, createdon or modifiedon
         differs                          -> changed: delete the old doc,
                                             embed + insert the fresh one.
     Records without an InvoiceNumber are skipped (they can't be matched).
  4. Embeddings for the whole cycle's records are computed CONCURRENTLY
     (a second, inner ThreadPoolExecutor) since Bedrock's Titan endpoint only
     takes one text per call — see `_embed_texts`. So a full cycle has two
     levels of parallelism: MAX_PARALLEL_TENANTS tenants at once, and within each tenant's
     thread, one thread per record being embedded.

Safety / operational notes (read before leaving this running unattended):
  - This process must stay running for the sync to keep happening — closing
    the terminal / sleeping the PC / a crash stops it. For a real always-on
    deployment, wrap it as a Windows Service (e.g. via NSSM) or a scheduled
    task that restarts it, rather than relying on a terminal staying open.
  - One tenant's cycle failing (network blip, Mongo hiccup, API error) is
    caught and logged per-tenant; it does NOT kill the daemon or block the
    other tenants — the next cycle just retries that tenant after
    SLEEP_SECONDS.
  - The next cycle starts SLEEP_SECONDS after ALL tenants in the PREVIOUS
    cycle finish, not on a fixed clock tick — so a slow cycle can never
    overlap with the next.
  - Logs go to both the console and ROTATING file `invoice_live_api.log`
    next to this script (so a long-running process doesn't grow the log
    forever). Every log line names its corporate_id, since one file now
    covers every tenant.
"""
from __future__ import annotations

import datetime
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from logging.handlers import RotatingFileHandler
from typing import Any, Dict, List, Set

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.embedding_client import embed_with_throttle_retry, get_embeddings
from app.mongo_client import _to_python_types, get_mongo_collection
from app.sync import catch_up, initial_load
from app.sync.tenant_source import resolve_corporate_ids, run_tenant_queue

logger = logging.getLogger("app.sync.invoice_live_api")
_THIS = sys.modules[__name__]
DOMAIN = "invoice"

# ===================== CONFIG — edit these =====================
# Base URL comes from AFM_API_BASE_URL in .env (loaded by the app.* imports above).
API_BASE = os.getenv("AFM_API_BASE_URL")
SEARCH_INVOICE_PATH = "/api/Invoice/search"
# Tenants to sync, each sent as the `corporateid` header.
# Empty = every company database on the Mongo server, re-read each cycle. A
# new corporate_id in an AI API payload (/api/v1/orders/ask) creates its
# database automatically - no code change needed.
# Put IDs here only to test a few tenants by hand, e.g. ["AFMQA", "AFMDEMO"].
CORPORATE_IDS: List[str] = []
# Tenants go on a queue; this many are synced at the same time.
MAX_PARALLEL_TENANTS = 10
EXTRA_HEADERS: Dict[str, str] = {}

# POST /api/Invoice/search body (same as the AFM web UI sends). page, pageSize,
# fromDate and toDate are filled in per request (_build_search_body).
SEARCH_BODY: Dict[str, Any] = {
    "searchValue": None,
    "invoiceNumber": None,
    "orderNumber": None,
    "customerOrderNumber": None,
    "customerCode": None,
    "factoringCompanyCode": None,
    "currencyCode": None,
    "invoiceStatus": None,
    "emailStatus": None,
    "accounting": None,
    "shipmentType": None,
    "paymentMethod": None,
    "depositToAccount": None,
    "driverName": None,
    "carrierName": None,
    "vendorCode": None,
    "dateType": "",
    "dateCriteria": "",
    "dateFilter": "",
    "amountMin": None,
    "amountMax": None,
    "companyCode": None,
    "tripNumber": None,
    "vinNumber": None,
    "truckCode": None,
    "trailerCode": None,
    "driverCode": None,
    "carrierCode": None,
    "pickupRefNum": None,
    "fromDate": None,
    "toDate": None,
    "page": 1,
    "pageSize": 15,
    "sortColumn": "modifiedon",
    "sortOrder": "DESC",
    "forceRefresh": True,
    "forceRefreshFacets": True,
}

# Regular cycle: only the latest PAGE_SIZE records (sorted modifiedon DESC).
PAGE_SIZE = 15
MAX_PAGES = 1
REQUEST_TIMEOUT = 60      # seconds — must stay well under SLEEP_SECONDS

# Initial load (first sync of a tenant) — see app/sync/initial_load.py.
INITIAL_LOAD_PAGE_SIZE = 200
INITIAL_LOAD_MAX_PAGES = 100          # safety cap: 100 x 200 = 20,000 records per tenant
INITIAL_LOAD_REQUEST_TIMEOUT = 120    # seconds — larger pages are slower than 15-record ones
INITIAL_LOAD_STATE_DOC_ID = "invoice_live_api_initial_load"

# Send fromDate/toDate (last RECENT_MONTHS months); this endpoint applies them.
USE_API_DATE_FILTER = True

# Mongo database each tenant's records are stored in — no overrides, so
# every corporate_id uses the database of the same name.
# DB_NAME_OVERRIDES: Dict[str, str] = {"AFMQA": "AFMQA"}
DB_NAME_OVERRIDES: Dict[str, str] = {}
COLLECTION_NAME = "Avaal_invoice"
NAMESPACE = "avaal_invoices"
METADATA_TYPE = "avaal_invoice"
# Source field casing is inconsistent — try each in order, first present wins.
DUPLICATE_FIELDS = ("InvoiceNumber", "invoicenumber")
ID_FIELDS = ("InvoiceID", "invoiceid", "id")

WITH_EMBEDDINGS = True

# Only keep records whose `createdon` is within the last RECENT_MONTHS months;
# the daily purge deletes anything older.
FILTER_RECENT_ONLY = True
DATE_FIELDS = ("createdon", "CreatedOn", "InvoiceDate")
RECENT_MONTHS = 3

# Save to Mongo after every embedded chunk, so a failure later in the run does
# not lose what is already embedded (next run skips those records).
EMBED_BATCH_SIZE = 25
INSERT_BATCH_SIZE = EMBED_BATCH_SIZE

# Titan embedding guard rails.
MAX_EMBED_TOKENS = 8192
EST_CHARS_PER_TOKEN = 1.4
MAX_EMBED_CHARS = int(MAX_EMBED_TOKENS * EST_CHARS_PER_TOKEN * 0.85)
# Bedrock's Titan endpoint takes ONE text per call — no batch API. We fan
# calls out across threads (I/O-bound) instead of looping sequentially.
EMBED_MAX_WORKERS = 10

# Gap AFTER each cycle finishes, before the next one starts.
SLEEP_SECONDS = 30

# --- Purge: delete anything older than RECENT_MONTHS, every 6 hours --------
# Runs independently of the 30-second ingest cycle. "Independent" here means:
# a separate function, checked once per cycle but only ACTUALLY executing
# when >= CLEANUP_INTERVAL_HOURS have passed since it last ran (4 times a
# day). The cutoff is computed fresh from datetime.now() every time it runs,
# so it rolls forward on its own — no hardcoded date anywhere.
CLEANUP_INTERVAL_HOURS = 6
# Last-run timestamp is persisted in Mongo (not just kept in memory) so a
# restart of this process doesn't forget it and purge more often than that.
SYNC_STATE_COLLECTION = "sync_state"
SYNC_STATE_DOC_ID = "invoice_live_api_cleanup"

LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "invoice_live_api.log")
# ===============================================================


def _setup_logging() -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)

    file_handler = RotatingFileHandler(
        LOG_PATH, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)


def _first_present(record: Dict[str, Any], keys) -> Any:
    for key in keys:
        if key in record and record[key] not in (None, ""):
            return record[key]
    return None


def _db_name(corporate_id: str) -> str:
    return DB_NAME_OVERRIDES.get(corporate_id.upper(), corporate_id)


def _api_url() -> str:
    return f"{API_BASE.rstrip('/')}{SEARCH_INVOICE_PATH}"


def _parse_search_payload(payload: Any) -> List[Dict[str, Any]]:
    """Pull the list of invoice dicts out of one /api/Invoice/search response."""
    if not isinstance(payload, dict):
        return []
    if payload.get("success") is False:
        raise RuntimeError(f"Invoice search failed: {payload.get('errorMessage')}")
    results = payload.get("results")
    if isinstance(results, str):
        results = json.loads(results) if results.strip() else []
    if isinstance(results, dict):
        results = [results]
    if not isinstance(results, list):
        return []
    return [r for r in results if isinstance(r, dict)]


def _build_search_body(
    page: int, page_size: int, from_date: str | None, to_date: str | None
) -> Dict[str, Any]:
    body = {**SEARCH_BODY, "page": page, "pageSize": page_size}
    if USE_API_DATE_FILTER and from_date and to_date:
        body["fromDate"] = from_date
        body["toDate"] = to_date
    return body


def fetch_latest_invoices(
    corporate_id: str,
    from_date: str | None = None,
    to_date: str | None = None,
    *,
    page_size: int = PAGE_SIZE,
    max_pages: int = MAX_PAGES,
    timeout: int = REQUEST_TIMEOUT,
    stop_at: datetime.datetime | None = None,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Fetch up to max_pages pages (page_size records each) from
    /api/Invoice/search for one tenant. Takes corporate_id as a parameter
    (not a module global) so this is safe to call concurrently from tenant
    threads. stop_at: stop after the page that holds a record changed before
    this time (catch-up watermark). stats["complete"] is False only when
    max_pages ran out before the data ended or the watermark was reached."""
    session = requests.Session()
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "corporateid": corporate_id,
        **EXTRA_HEADERS,
    }
    url = _api_url()

    all_records: List[Dict[str, Any]] = []
    reported_total = None
    total_pages = None
    pages = 0
    complete = False
    reached_watermark = False

    for page in range(1, max_pages + 1):
        body = _build_search_body(page, page_size, from_date, to_date)
        resp = session.post(url, headers=headers, json=body, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()

        if reported_total is None and isinstance(data, dict):
            reported_total = data.get("totalCount")
            total_pages = data.get("totalPages")

        page_records = _parse_search_payload(data)
        pages = page
        if not page_records:
            complete = True
            break
        all_records.extend(page_records)

        if stop_at is not None and catch_up.page_reaches(page_records, stop_at, _parse_datetime):
            complete = reached_watermark = True
            break
        if reported_total and len(all_records) >= int(reported_total):
            complete = True
            break
        if total_pages and page >= int(total_pages):
            complete = True
            break
        if len(page_records) < page_size:
            complete = True
            break

    if not complete and max_pages > 1:
        logger.warning(
            "[%s] fetched %d of %s invoices (max_pages=%d cap reached)",
            corporate_id, len(all_records), reported_total, max_pages,
        )

    stats = {
        "page_size": page_size,
        "pages_fetched": pages,
        "reported_total_count": reported_total,
        "records_received": len(all_records),
        "complete": complete,
        "reached_watermark": reached_watermark,
    }
    return all_records, stats


def _subtract_months(moment: datetime.datetime, months: int) -> datetime.datetime:
    month_index = (moment.year * 12 + (moment.month - 1)) - months
    year, month = divmod(month_index, 12)
    month += 1
    if month == 12:
        next_month_first = datetime.datetime(year + 1, 1, 1)
    else:
        next_month_first = datetime.datetime(year, month + 1, 1)
    last_day = (next_month_first - datetime.timedelta(days=1)).day
    day = min(moment.day, last_day)
    return moment.replace(year=year, month=month, day=day)


def _parse_datetime(value: Any) -> datetime.datetime | None:
    if isinstance(value, datetime.datetime):
        dt = value
    elif isinstance(value, str) and value.strip():
        raw = value.strip().replace("Z", "+00:00")
        try:
            dt = datetime.datetime.fromisoformat(raw)
        except ValueError:
            dt = None
            for fmt in (
                "%m/%d/%Y %I:%M:%S %p",
                "%m/%d/%Y %H:%M:%S",
                "%m/%d/%Y",
                "%Y-%m-%dT%H:%M:%S",
            ):
                try:
                    dt = datetime.datetime.strptime(raw, fmt)
                    break
                except ValueError:
                    continue
            if dt is None:
                try:
                    dt = datetime.datetime.fromisoformat(raw[:19])
                except ValueError:
                    return None
    else:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(datetime.timezone.utc)


def is_recent_record(invoice: Dict[str, Any], cutoff: datetime.datetime) -> bool:
    created = _parse_datetime(_first_present(invoice, DATE_FIELDS))
    if created is None:
        return False
    return created >= cutoff


def build_page_content(invoice: Dict[str, Any]) -> str:
    lines = []
    for key in sorted(invoice.keys()):
        value = invoice[key]
        if value not in (None, "", [], {}):
            lines.append(f"{key}: {value}")
    return "\n".join(lines)


def _truncate_for_embedding(text: str) -> str:
    if len(text) <= MAX_EMBED_CHARS:
        return text
    logger.warning(
        "Embedding text is %s chars; truncating to %s", len(text), MAX_EMBED_CHARS
    )
    return text[:MAX_EMBED_CHARS]


def _is_token_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "input token" in msg or "too many input tokens" in msg


def _embed_one_with_retry(embeddings, text: str) -> List[float]:
    attempt = text
    for _ in range(8):
        try:
            # process-wide cap on parallel calls + wait/retry when throttled
            return embed_with_throttle_retry(embeddings, attempt)
        except Exception as exc:  # noqa: BLE001
            if not _is_token_limit_error(exc):
                raise
            new_len = max(400, int(len(attempt) * 0.6))
            if new_len >= len(attempt):
                raise
            attempt = attempt[:new_len]
    raise RuntimeError("Could not shrink text below the Titan token limit")


def _embed_texts(embeddings, texts: List[str]) -> List[List[float]]:
    """Embed every text concurrently — see order_live_api.py's _embed_texts
    for the full rationale (Bedrock's Titan endpoint is one-text-per-call)."""
    if not texts:
        return []

    results: List[List[float] | None] = [None] * len(texts)
    max_workers = max(1, min(EMBED_MAX_WORKERS, len(texts)))

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_index = {
            pool.submit(_embed_one_with_retry, embeddings, text): i
            for i, text in enumerate(texts)
        }
        for future in as_completed(future_to_index):
            i = future_to_index[future]
            results[i] = future.result()

    return results  # type: ignore[return-value]


def build_document(
    invoice: Dict[str, Any],
    embedding: List[float],
    ingested_at: str,
    source_document: str,
    database: str,
    corporate_id: str,
) -> Dict[str, Any]:
    doc: Dict[str, Any] = {}
    for key, value in invoice.items():
        doc[key] = _to_python_types(value)

    doc["namespace"] = NAMESPACE
    doc["page_content"] = build_page_content(invoice)
    doc["embedding"] = [float(x) for x in embedding]
    doc["metadata"] = {
        "type": METADATA_TYPE,
        "source_document": source_document,
        "collection": COLLECTION_NAME,
        "database": database,
        "corporate_id": corporate_id,
        "invoiceid": _first_present(invoice, ID_FIELDS),
        "invoicenumber": _first_present(invoice, DUPLICATE_FIELDS),
        "ingested_at": ingested_at,
        "embedding_dimensions": len(embedding),
        "structured": True,
    }
    return doc


# A stored invoice counts as unchanged only when InvoiceID, createdon AND
# modifiedon all match the API record. Source casing is inconsistent, so each
# date is read from the first present spelling.
MATCH_DATE_FIELDS = {
    "createdon": ("createdon", "CreatedOn"),
    "modifiedon": ("modifiedon", "ModifiedOn"),
}
# Stored docs keep the raw InvoiceID/invoiceid AND metadata.invoiceid. The
# generic "id" fallback in ID_FIELDS is left out of the query on purpose — it
# could collide with an unrelated field on another invoice.
_ID_QUERY_FIELDS = ("metadata.invoiceid", "InvoiceID", "invoiceid")


def _invoice_id(invoice: Dict[str, Any]) -> str:
    return str(_first_present(invoice, ID_FIELDS) or "").strip()


def _id_query_values(ids: List[str]) -> List[Any]:
    """The API sends InvoiceID as an int (stored as-is in Mongo), but ids are
    keyed as strings here — query both forms so either storage type matches."""
    values: List[Any] = list(ids)
    values.extend(int(i) for i in ids if i.lstrip("-").isdigit())
    return values


def _same_timestamp(a: Any, b: Any) -> bool:
    """Compare two timestamps as moments in time (so "...Z" and "...+00:00"
    match); fall back to plain string comparison when either can't be parsed."""
    if a in (None, "") and b in (None, ""):
        return True
    da, db = _parse_datetime(a), _parse_datetime(b)
    if da is not None and db is not None:
        return da == db
    return str(a).strip() == str(b).strip()


def _id_filter(ids: List[str]) -> Dict[str, Any]:
    values = _id_query_values(ids)
    return {
        "namespace": NAMESPACE,
        "$or": [{field: {"$in": values}} for field in _ID_QUERY_FIELDS],
    }


def load_existing_by_id(collection, ids: List[str]) -> Dict[str, Dict[str, Any]]:
    """{InvoiceID: {createdon, modifiedon}} for the stored invoices among
    `ids` only (the current API page), not the whole collection."""
    existing: Dict[str, Dict[str, Any]] = {}
    if not ids:
        return existing
    projection: Dict[str, int] = {"metadata.invoiceid": 1}
    for field in ID_FIELDS:
        projection[field] = 1
    for spellings in MATCH_DATE_FIELDS.values():
        for field in spellings:
            projection[field] = 1
    for doc in collection.find(_id_filter(ids), projection):
        record_id = _invoice_id(doc) or str(
            (doc.get("metadata") or {}).get("invoiceid") or ""
        ).strip()
        if record_id:
            existing[record_id] = {
                name: _first_present(doc, spellings)
                for name, spellings in MATCH_DATE_FIELDS.items()
            }
    return existing


def run_one_cycle(
    corporate_id: str,
    *,
    page_size: int = PAGE_SIZE,
    max_pages: int = MAX_PAGES,
    timeout: int = REQUEST_TIMEOUT,
    initial: bool = False,
) -> Dict[str, Any]:
    """Fetch the latest invoices (max_pages x page_size) for ONE tenant and
    sync them into that tenant's own Mongo database. Regular cycles use the
    defaults (15 records) plus catch-up after downtime (see catch_up.py); the
    initial load passes INITIAL_LOAD_* values and initial=True.
    Raises on unrecoverable errors (network, Mongo) — the caller decides how
    to handle a failed cycle."""
    database = _db_name(corporate_id)
    source_document = f"api:{_api_url()}?corporateid={corporate_id}"

    now = datetime.datetime.now(datetime.timezone.utc)
    ingested_at = now.isoformat()
    recent_cutoff = (
        _subtract_months(now, RECENT_MONTHS).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        if FILTER_RECENT_ONLY
        else None
    )
    from_date = to_date = None
    if recent_cutoff is not None:
        from_date = recent_cutoff.strftime("%Y-%m-%d")
        to_date = (now + datetime.timedelta(days=1)).strftime("%Y-%m-%d")

    t0 = time.perf_counter()
    records, fetch_stats, plan = catch_up.fetch(
        _THIS, fetch_latest_invoices, corporate_id, from_date, to_date,
        page_size=page_size, max_pages=max_pages, timeout=timeout, initial=initial,
    )
    t_fetch = time.perf_counter() - t0

    if not records:
        return {
            "ok": True,
            "corporate_id": corporate_id,
            "database": database,
            "note": "invoice search returned no records this cycle",
            **fetch_stats,
            "catch_up": catch_up.finish(_THIS, corporate_id, records, plan),
            "timing_seconds": {"fetch": round(t_fetch, 2), "total": round(t_fetch, 2)},
        }

    # --- transform / filter: match on InvoiceID + createdon + modifiedon ---
    #   not in Mongo                       -> new: embed + insert
    #   in Mongo, createdon & modifiedon
    #   both equal                         -> unchanged: skip (no embedding)
    #   in Mongo, either date differs      -> changed: delete old doc, embed + insert
    t1 = time.perf_counter()
    collection = get_mongo_collection(COLLECTION_NAME, database, ensure_indexes=True)

    recent: List[Dict[str, Any]] = []
    skipped_old = 0
    skipped_no_id = 0
    seen_ids: Set[str] = set()
    for invoice in records:
        if recent_cutoff is not None and not is_recent_record(invoice, recent_cutoff):
            skipped_old += 1
            continue
        record_id = _invoice_id(invoice)
        if not record_id:
            skipped_no_id += 1  # can't be matched, would duplicate every cycle
            continue
        if record_id in seen_ids:
            continue  # same invoice twice in one API page — keep the first
        seen_ids.add(record_id)
        recent.append(invoice)

    existing = load_existing_by_id(collection, sorted(seen_ids))

    pending: List[Dict[str, Any]] = []
    ids_to_update: List[str] = []
    new_count = 0
    updated_count = 0
    unchanged_count = 0
    for invoice in recent:
        record_id = _invoice_id(invoice)
        stored_doc = existing.get(record_id)
        if stored_doc is None:
            new_count += 1
        elif all(
            _same_timestamp(_first_present(invoice, spellings), stored_doc.get(name))
            for name, spellings in MATCH_DATE_FIELDS.items()
        ):
            unchanged_count += 1
            continue
        else:
            ids_to_update.append(record_id)
            updated_count += 1
        pending.append(invoice)
    t_transform = time.perf_counter() - t1

    embeddings = get_embeddings() if (WITH_EMBEDDINGS and pending) else None

    # --- delete changed docs, then embed (optional) + insert new/changed --
    t2 = time.perf_counter()
    deleted = 0
    if ids_to_update:
        del_result = collection.delete_many(_id_filter(ids_to_update))
        deleted = del_result.deleted_count

    inserted = 0
    batch: List[Dict[str, Any]] = []

    def flush() -> None:
        nonlocal inserted, batch
        if not batch:
            return
        collection.insert_many(batch, ordered=False)
        inserted += len(batch)
        batch = []

    for start in range(0, len(pending), EMBED_BATCH_SIZE):
        chunk = pending[start : start + EMBED_BATCH_SIZE]
        if embeddings is not None:
            texts = [_truncate_for_embedding(build_page_content(o)) for o in chunk]
            vectors = _embed_texts(embeddings, texts)
        else:
            vectors = [[] for _ in chunk]
        for invoice, vector in zip(chunk, vectors):
            batch.append(
                build_document(
                    invoice, vector, ingested_at, source_document, database, corporate_id
                )
            )
        if len(batch) >= INSERT_BATCH_SIZE:
            flush()
    flush()
    t_insert = time.perf_counter() - t2

    collection.create_index([("namespace", 1), ("metadata.invoiceid", 1)])
    collection.create_index([("namespace", 1), ("metadata.invoicenumber", 1)])

    stored = collection.count_documents(
        {"namespace": NAMESPACE, "metadata.type": METADATA_TYPE}
    )
    # Everything fetched is stored -> the watermark may move forward now.
    catch_up_status = catch_up.finish(_THIS, corporate_id, records, plan)

    total = time.perf_counter() - t0
    return {
        "ok": True,
        "corporate_id": corporate_id,
        "database": database,
        "collection": COLLECTION_NAME,
        "with_embeddings": WITH_EMBEDDINGS,
        **fetch_stats,
        "catch_up": catch_up_status,
        "documents_skipped_old": skipped_old,
        "documents_skipped_no_invoiceid": skipped_no_id,
        "documents_unchanged_skipped": unchanged_count,
        "documents_new": new_count,
        "documents_updated": updated_count,
        "documents_deleted_before_update": deleted,
        "documents_inserted": inserted,
        "documents_in_namespace": stored,
        "timing_seconds": {
            "fetch": round(t_fetch, 2),
            "transform_filter": round(t_transform, 2),
            "delete_embed_insert": round(t_insert, 2),
            "total": round(total, 2),
        },
    }


def purge_old_records(corporate_id: str) -> Dict[str, Any]:
    """Delete every document older than RECENT_MONTHS for ONE tenant. `now`
    (and therefore the cutoff) is computed fresh at the moment this actually
    runs, so the cutoff rolls forward on its own each day this executes —
    nothing here is a hardcoded date."""
    database = _db_name(corporate_id)
    collection = get_mongo_collection(COLLECTION_NAME, database, ensure_indexes=False)

    now = datetime.datetime.now(datetime.timezone.utc)
    cutoff = _subtract_months(now, RECENT_MONTHS).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    # createdon here has no timezone suffix in the source data (naive local
    # string, e.g. "2026-09-03T12:43:44.677377") — stored verbatim as-is, so
    # compare against the same naive-looking cutoff string (UTC clock, no
    # offset) to match how it's actually stored.
    cutoff_str = cutoff.strftime("%Y-%m-%dT%H:%M:%S.%f")
    result = collection.delete_many(
        {
            "namespace": NAMESPACE,
            "metadata.type": METADATA_TYPE,
            "$or": [
                {"createdon": {"$lt": cutoff.isoformat()}},
                {"createdon": {"$lt": cutoff_str}},
            ],
        }
    )
    return {
        "ran_at": now.isoformat(),
        "cutoff": cutoff.isoformat(),
        "deleted_count": result.deleted_count,
    }


def _load_last_cleanup_at(state_collection) -> datetime.datetime | None:
    doc = state_collection.find_one({"_id": SYNC_STATE_DOC_ID})
    if not doc:
        return None
    return _parse_datetime(doc.get("last_run_at"))


def _save_last_cleanup_at(state_collection, when: datetime.datetime) -> None:
    state_collection.update_one(
        {"_id": SYNC_STATE_DOC_ID},
        {"$set": {"last_run_at": when.isoformat()}},
        upsert=True,
    )


def maybe_run_daily_cleanup(corporate_id: str) -> Dict[str, Any] | None:
    """Run purge_old_records() for ONE tenant, only if CLEANUP_INTERVAL_HOURS
    have passed since it last ran for that tenant. The "last ran" timestamp
    is persisted in that tenant's own Mongo database (a dedicated sync_state
    doc), not just kept in memory, so restarting this process never causes
    it to purge more than once a day, and one tenant's schedule never
    affects another's."""
    database = _db_name(corporate_id)
    state_collection = get_mongo_collection(
        SYNC_STATE_COLLECTION, database, ensure_indexes=False
    )

    now = datetime.datetime.now(datetime.timezone.utc)
    last_run = _load_last_cleanup_at(state_collection)
    if last_run is not None and (now - last_run) < datetime.timedelta(
        hours=CLEANUP_INTERVAL_HOURS
    ):
        return None

    result = purge_old_records(corporate_id)
    _save_last_cleanup_at(state_collection, now)
    return result


def _run_initial_load(corporate_id: str, cycle_no: int) -> None:
    """Initial load for ONE tenant (INITIAL_LOAD_PAGE_SIZE per page). Never raises."""
    try:
        logger.info("[%s] invoice initial load started (pageSize=%s)",
                    corporate_id, INITIAL_LOAD_PAGE_SIZE)
        status = initial_load.run(_THIS, corporate_id)
        logger.info("[%s] cycle %s invoice initial load done: %s", corporate_id, cycle_no, status)
    except Exception:  # noqa: BLE001 — one bad tenant must not kill the daemon
        logger.exception("[%s] cycle %s invoice initial load failed; will retry next cycle",
                         corporate_id, cycle_no)


def _process_one_tenant(corporate_id: str, cycle_no: int) -> None:
    """Runs in its own thread — one tenant's sync + daily-cleanup check.
    Every exception is caught and logged here (never re-raised) so one
    tenant's failure can never affect the other tenants running concurrently
    in this same cycle, nor kill the daemon."""
    if initial_load.has_failed(_THIS, corporate_id):
        # Earlier initial load failed: retry it instead of the 15-record sync.
        _run_initial_load(corporate_id, cycle_no)
        return
    try:
        status = run_one_cycle(corporate_id)
        logger.info("[%s] cycle %s: %s", corporate_id, cycle_no, status)
    except Exception:  # noqa: BLE001 — one bad tenant must not kill the daemon
        logger.exception(
            "[%s] cycle %s failed; will retry after %ss",
            corporate_id, cycle_no, SLEEP_SECONDS,
        )

    try:
        cleanup_result = maybe_run_daily_cleanup(corporate_id)
        if cleanup_result is not None:
            logger.info("[%s] daily cleanup ran: %s", corporate_id, cleanup_result)
    except Exception:  # noqa: BLE001 — same rule: never kill the daemon
        logger.exception(
            "[%s] daily cleanup check failed on cycle %s (will retry next cycle)",
            corporate_id, cycle_no,
        )


def main() -> int:
    _setup_logging()
    corporate_ids: List[str] = []

    logger.info(
        "Starting live invoice sync (%s): tenants=%s every %ss (%s records/cycle "
        "per tenant, initial load %s/page, queue with %s parallel workers), "
        "purge of records older than %s month(s) every %sh",
        SEARCH_INVOICE_PATH,
        CORPORATE_IDS or "every company database on the Mongo server",
        SLEEP_SECONDS,
        PAGE_SIZE,
        INITIAL_LOAD_PAGE_SIZE,
        MAX_PARALLEL_TENANTS,
        RECENT_MONTHS,
        CLEANUP_INTERVAL_HOURS,
    )

    cycle_no = 0
    try:
        while True:
            cycle_no += 1
            cycle_start = time.perf_counter()

            # Re-read the tenant list every cycle so newly provisioned
            # companies are picked up without a restart.
            corporate_ids = resolve_corporate_ids(CORPORATE_IDS, corporate_ids, logger)

            # New tenants get their initial load first; regular sync paused.
            first_loads = initial_load.pending_first_loads(_THIS, corporate_ids, logger)
            if first_loads:
                logger.info(
                    "cycle %s: INITIAL LOAD for %d tenant(s) (pageSize=%s); "
                    "regular sync paused until it finishes",
                    cycle_no, len(first_loads), INITIAL_LOAD_PAGE_SIZE,
                )
                run_tenant_queue(first_loads, _run_initial_load, cycle_no, MAX_PARALLEL_TENANTS)
            else:
                # Every tenant goes on one queue drained by MAX_PARALLEL_TENANTS
                # workers; returns only when ALL are done, so cycles never overlap.
                run_tenant_queue(corporate_ids, _process_one_tenant, cycle_no, MAX_PARALLEL_TENANTS)

            elapsed = time.perf_counter() - cycle_start
            logger.info(
                "cycle %s finished in %.2fs (%d tenants); sleeping %ss before next cycle",
                cycle_no,
                elapsed,
                len(corporate_ids),
                SLEEP_SECONDS,
            )
            time.sleep(SLEEP_SECONDS)
    except KeyboardInterrupt:
        logger.info("Stopped by user (Ctrl+C) after %s cycles", cycle_no)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
