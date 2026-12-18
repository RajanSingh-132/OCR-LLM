"""
Live sync coordinator — ONE daemon that syncs every tenant step by step:

    for each tenant (corporate_id = Mongo database name):
        1. order   -> <corporate_id>.Avaal_order
        2. trip    -> <corporate_id>.Avaal_trip
        3. invoice -> <corporate_id>.Avaal_invoice
        4. receipt -> <corporate_id>.Avaal_receipt

A tenant's steps always run in that order, and a tenant is finished before
its worker takes the next tenant from the queue. It never syncs every
tenant's orders first and then every tenant's trips.

  python -m app.sync.live_sync

Run this INSTEAD of order_live_api / trip_live_api / invoice_live_api /
receipt_live_api (those remain for syncing one domain by hand). Running both
would sync twice.

Each cycle:
  1. Tenant list = every company database on the Mongo server (a new
     corporate_id in an AI API payload creates one; app/tenants/provisioning.py),
     or CORPORATE_IDS if set.
  2. Every tenant goes on one queue, PARALLEL_TENANTS at the same time.
     Bedrock calls across all of them are capped by BEDROCK_MAX_CONCURRENT.
     Per tenant, per step (order -> trip -> invoice -> receipt):
       - initial load not done yet (new DB, or a tenant that never had this
         domain before - e.g. every existing tenant the first time the
         receipt step is deployed) -> pageSize 200, all pages, last 3 months
       - otherwise                          -> pageSize 15 (+ 6-hourly purge)
  3. Sleep SLEEP_SECONDS after ALL tenants finish, then repeat.

A failed step is logged and retried next cycle; it never stops the daemon or
the tenant's next step. Logs: console + rotating live_sync.log next to this file.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from logging.handlers import RotatingFileHandler
from typing import List

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.sync import (
    initial_load,
    invoice_live_api,
    order_live_api,
    receipt_live_api,
    trip_live_api,
)
from app.sync.tenant_source import resolve_corporate_ids, run_tenant_queue

logger = logging.getLogger("app.sync.live_sync")

# ===================== CONFIG — edit these =====================
# Steps per tenant, in this exact order.
STEPS = (order_live_api, trip_live_api, invoice_live_api, receipt_live_api)
# Empty = every active company; put IDs here to test a few by hand.
CORPORATE_IDS: List[str] = []
# How many tenants run at the same time (each one still order -> trip -> invoice).
# API fetch + compare with Mongo run in parallel; Bedrock embedding calls are
# capped process-wide by BEDROCK_MAX_CONCURRENT (app/embedding_client.py, default 2),
# so raising this does not raise the load on the Bedrock quota.
PARALLEL_TENANTS = 10
SLEEP_SECONDS = 30
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_sync.log")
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


def _run_step(mod, corporate_id: str, cycle_no: int) -> None:
    """One domain for one tenant: initial load if still needed, else regular.
    Never raises."""
    domain = mod.DOMAIN
    try:
        if initial_load.supports(mod) and not initial_load.is_done(mod, corporate_id):
            logger.info("[%s] %s: initial load started (pageSize=%s) -> %s.%s",
                        corporate_id, domain, mod.INITIAL_LOAD_PAGE_SIZE,
                        mod._db_name(corporate_id), mod.COLLECTION_NAME)
            status = initial_load.run(mod, corporate_id)
            logger.info("[%s] %s: initial load done: %s", corporate_id, domain, status)
            return
        status = mod.run_one_cycle(corporate_id)
        logger.info("[%s] cycle %s %s: %s", corporate_id, cycle_no, domain, status)
        if (status.get("catch_up") or {}).get("reload_needed"):
            # Records were missed (gap larger than the catch-up limit, or an
            # initial load that wrongly got 0 records): run the full 3-month
            # initial load next cycle (stored records are skipped).
            initial_load.reset(mod, corporate_id)
            logger.warning("[%s] %s: missing records -> full 3-month reload "
                           "scheduled for next cycle", corporate_id, domain)
    except Exception:  # noqa: BLE001 — one bad step must not stop the others
        logger.exception("[%s] cycle %s %s failed; will retry next cycle",
                         corporate_id, cycle_no, domain)
        return

    try:
        cleanup = mod.maybe_run_daily_cleanup(corporate_id)
        if cleanup is not None:
            logger.info("[%s] %s daily cleanup ran: %s", corporate_id, domain, cleanup)
    except Exception:  # noqa: BLE001
        logger.exception("[%s] %s daily cleanup check failed (will retry next cycle)",
                         corporate_id, domain)


def sync_tenant(corporate_id: str, cycle_no: int) -> None:
    """order -> trip -> invoice for ONE tenant, strictly in that order."""
    start = time.perf_counter()
    for mod in STEPS:
        _run_step(mod, corporate_id, cycle_no)
    logger.info("[%s] cycle %s tenant done in %.1fs", corporate_id, cycle_no,
                time.perf_counter() - start)


def main() -> int:
    _setup_logging()
    logger.info(
        "Starting live sync: steps per tenant = %s; tenants=%s; %s tenant(s) at a "
        "time (new DBs: pageSize 200 initial load, others: pageSize 15); "
        "sleep %ss between cycles",
        " -> ".join(m.DOMAIN for m in STEPS),
        CORPORATE_IDS or "every company database on the Mongo server",
        PARALLEL_TENANTS, SLEEP_SECONDS,
    )

    corporate_ids: List[str] = []
    cycle_no = 0
    try:
        while True:
            cycle_no += 1
            cycle_start = time.perf_counter()
            corporate_ids = resolve_corporate_ids(CORPORATE_IDS, corporate_ids, logger)

            # One queue for everyone: each tenant's steps pick initial load
            # (new DB) or the regular 15-record sync on their own.
            run_tenant_queue(corporate_ids, sync_tenant, cycle_no, PARALLEL_TENANTS)

            logger.info("cycle %s finished in %.2fs (%d tenants); sleeping %ss",
                        cycle_no, time.perf_counter() - cycle_start,
                        len(corporate_ids), SLEEP_SECONDS)
            time.sleep(SLEEP_SECONDS)
    except KeyboardInterrupt:
        logger.info("Stopped by user (Ctrl+C) after %s cycles", cycle_no)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
