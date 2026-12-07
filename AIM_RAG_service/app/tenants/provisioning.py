"""
Tenant databases — the Mongo server itself is the company list (no AAI DB,
no Postgres).

  - Company list for the live sync = every database on the Mongo server that
    has an Avaal_order / Avaal_trip / Avaal_invoice collection
    (list_tenant_databases(), re-read every cycle). Delete a database and the
    company drops out of the sync; create one and it is synced next cycle.
  - A new corporate_id in an AI API payload (/api/v1/orders/ask) gets a
    database of the same name with Avaal_order, Avaal_trip, Avaal_invoice
    (+ the indexes the sync uses) via ensure_tenant(). The live sync then
    runs its 3-month initial load (pageSize 200, all pages) and the regular
    pageSize 15 sync after that.

Per-company sync state (initial-load flag, watermark, data-ready marker) lives
in <company DB>.sync_state.
"""
from __future__ import annotations

import logging
import re
import threading
from typing import Dict, List, Optional, Tuple

from app.mongo_client import get_mongo_client

logger = logging.getLogger("tenants.provisioning")

# collection -> (namespace, id field, duplicate field), matching the sync daemons.
TENANT_COLLECTIONS: Dict[str, Tuple[str, str, str]] = {
    "Avaal_order": ("avaal_orders", "orderid", "ordernumber"),
    "Avaal_trip": ("avaal_trips", "tripid", "tripnumber"),
    "Avaal_invoice": ("avaal_invoices", "metadata.invoiceid", "metadata.invoicenumber"),
}

# Same rule as app/tenants/mapping.py: letters, digits, underscore, hyphen; max 63.
_DB_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,63}$")
# Mongo system databases (and the old control DB) that are never a company.
_RESERVED = {"admin", "local", "config", "aai"}

_lock = threading.Lock()


def _index_specs(id_field: str, duplicate_field: str) -> List[List[Tuple[str, int]]]:
    return [
        [("namespace", 1)],
        [("namespace", 1), ("metadata.source_document", 1)],
        [("namespace", 1), (id_field, 1)],
        [("namespace", 1), (duplicate_field, 1)],
    ]


def create_tenant_db(client, db_name: str) -> Dict[str, str]:
    """Create db_name with the 3 Avaal collections + indexes.

    Safe to re-run: existing collections / indexes are left as they are.
    """
    db = client[db_name]
    existing = set(db.list_collection_names())
    status: Dict[str, str] = {}

    for name, (_namespace, id_field, duplicate_field) in TENANT_COLLECTIONS.items():
        if name in existing:
            status[name] = "already exists"
        else:
            db.create_collection(name)
            status[name] = "created"

        collection = db[name]
        for keys in _index_specs(id_field, duplicate_field):
            collection.create_index(keys)

    return status


def is_valid_corporate_id(corporate_id: str) -> bool:
    code = (corporate_id or "").strip()
    return bool(_DB_NAME_RE.fullmatch(code)) and code.lower() not in _RESERVED


def list_tenant_databases() -> List[str]:
    """Every company database on the Mongo server (has an Avaal_* collection)."""
    client = get_mongo_client()
    tenants = []
    for name in client.list_database_names():
        if not is_valid_corporate_id(name):
            continue
        if set(client[name].list_collection_names()) & set(TENANT_COLLECTIONS):
            tenants.append(name)
    return sorted(tenants)


def ensure_tenant(corporate_id: str) -> Optional[str]:
    """Make sure the company database exists. Called by the AI API for every
    payload (one listDatabases call).

    Returns "created" (new database), "completed" (database existed but missing
    Avaal collections were added), "exists" (nothing to do) or None (invalid
    name / case clash). Raises only on Mongo errors.
    """
    code = (corporate_id or "").strip()
    if not is_valid_corporate_id(code):
        logger.warning("corporate_id %r is not a valid database name; not provisioned", code)
        return None

    client = get_mongo_client()
    with _lock:
        # Mongo DB names clash case-insensitively ("afmqa" blocks "AFMQA").
        existing = {n.lower(): n for n in client.list_database_names()}
        existing_name = existing.get(code.lower())
        if existing_name and existing_name != code:
            logger.warning("corporate_id %s clashes with existing database %s "
                           "(different case); not provisioned", code, existing_name)
            return None
        if existing_name and set(TENANT_COLLECTIONS) <= set(client[code].list_collection_names()):
            return "exists"

        collections = create_tenant_db(client, code)
        result = "completed" if existing_name else "created"
        logger.info("Tenant %s %s: %s - live sync starts its 3-month initial load "
                    "next cycle", code, result, collections)
        return result
