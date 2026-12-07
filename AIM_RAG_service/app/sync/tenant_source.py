"""
Shared tenant list + work queue for the sync daemons (live_sync.py and the
single-domain order/trip/invoice_live_api.py).

resolve_corporate_ids(): which tenants to sync this cycle
  - a daemon's CORPORATE_IDS list, if it is not empty (manual testing), else
  - every company database on the Mongo server (has an Avaal_* collection;
    app/tenants/provisioning.py list_tenant_databases). A new corporate_id
    in an AI API payload creates its database, so it shows up here.

run_tenant_queue(): puts every tenant on a queue that max_parallel worker
threads drain; returns only when every tenant is done, so the next cycle
never overlaps the current one.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Sequence

from app.tenants.provisioning import list_tenant_databases


def resolve_corporate_ids(
    static_ids: Sequence[str], last_known: List[str], logger: logging.Logger
) -> List[str]:
    if static_ids:
        return list(static_ids)
    try:
        ids = list_tenant_databases()
    except Exception as exc:  # noqa: BLE001 - keep syncing with the last good list
        if last_known:
            logger.warning("Could not list Mongo databases (%s); reusing last list "
                           "of %d tenants", exc, len(last_known))
            return last_known
        logger.warning("Could not list Mongo databases (%s); no tenants to sync "
                       "this cycle", exc)
        return []
    if not ids:
        logger.warning("No company databases on the Mongo server yet - one is "
                       "created on the first AI API call with a new corporate_id")
    elif ids != last_known:
        added = sorted(set(ids) - set(last_known))
        removed = sorted(set(last_known) - set(ids))
        logger.info("Tenant list: %d company databases%s%s", len(ids),
                    f"; new: {added}" if last_known and added else "",
                    f"; gone: {removed}" if removed else "")
    return ids


def run_tenant_queue(
    corporate_ids: Sequence[str],
    worker: Callable[[str, int], None],
    cycle_no: int,
    max_parallel: int,
) -> None:
    """Run worker(corporate_id, cycle_no) for every tenant, max_parallel at a time.

    worker must catch its own exceptions (the daemons' functions do).
    """
    if not corporate_ids:
        return
    workers = max(1, min(max_parallel, len(corporate_ids)))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tenant") as pool:
        for _ in pool.map(lambda cid: worker(cid, cycle_no), corporate_ids):
            pass
