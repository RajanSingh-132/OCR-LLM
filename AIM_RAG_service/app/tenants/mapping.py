from __future__ import annotations

import logging
import os
import re
from typing import Dict

from dotenv import load_dotenv

from app.tenants.models import TenantConfig

logger = logging.getLogger("tenants.mapping")

_SERVICE_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
)
load_dotenv(os.path.join(_SERVICE_ROOT, ".env"))

DEFAULT_NAMESPACES = {
    "orders": "avaal_orders",
    "invoices": "avaal_invoices",
    "trips": "avaal_trips",
    "receipts": "avaal_receipts",
}
DEFAULT_METADATA_TYPES = {
    "orders": "avaal_order",
    "invoices": "avaal_invoice",
    "trips": "avaal_trip",
    "receipts": "avaal_receipt",
}
DEFAULT_COLLECTIONS = {
    "orders": os.environ.get("AVAAL_COLLECTION_NAME", "Avaal_order"),
    "invoices": os.environ.get("AVAAL_INVOICE_COLLECTION_NAME", "Avaal_invoice"),
    "trips": os.environ.get("AVAAL_TRIPS_COLLECTION_NAME", "Avaal_trip"),
    "receipts": os.environ.get("AVAAL_RECEIPT_COLLECTION_NAME", "Avaal_receipt"),
}

# Optional prefix if all tenant DBs share one, e.g. "corp_" -> corp_ABC123
TENANT_DB_PREFIX = os.environ.get("TENANT_DB_PREFIX", "")

# MongoDB DB names: letters, digits, underscore, hyphen; max 63 bytes
_CORPORATE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,63}$")


def new_tenant_user_message() -> str:
    """User-facing copy the first time a corporate_id is seen (DB just created)."""
    return (
        "Welcome! 😊 I'm getting your order, trip and invoice data ready for the "
        "very first time. This happens only once and takes just a few minutes. "
        "Please ask me again shortly, and I'll be all set to help you!"
    )


def pending_tenant_user_message(corporate_id: str) -> str:
    """User-facing copy while the company's first 3-month load is running."""
    cid = (corporate_id or "").strip() or "this company"
    return (
        f"I'm analyzing your data and preparing the response. Please wait a moment! "
        "I'll be with you shortly! 😊"
    )


# Written by the live sync (app/sync/initial_load.py) in <tenant DB>.sync_state.
_SYNC_STATE_COLLECTION = "sync_state"
# Payload domain ("orders") -> sync domain ("order").
_SYNC_DOMAIN = {"orders": "order", "trips": "trip", "invoices": "invoice", "receipts": "receipt"}
# (database, domain) pairs whose first load finished; once ready, always ready.
_ready: set = set()


def is_domain_data_ready(database: str, domain: str) -> bool:
    """True once the live sync finished this domain's first 3-month load for
    the tenant. A later reload (catch-up limit / reset script) does not make
    it "not ready" again, because the old data is still there."""
    sync_domain = _SYNC_DOMAIN.get(domain)
    if sync_domain is None or (database, domain) in _ready:
        return True
    from app.mongo_client import get_mongo_client

    doc = get_mongo_client()[database][_SYNC_STATE_COLLECTION].find_one(
        {"_id": {"$in": [f"{sync_domain}_data_ready",
                         f"{sync_domain}_live_api_initial_load"]}},
        {"_id": 1},
    )
    if doc is not None:
        _ready.add((database, domain))
    return doc is not None


class InvalidCorporateIdError(ValueError):
    def __init__(
        self,
        corporate_id: str,
        reason: str = "",
        *,
        user_message: str | None = None,
    ):
        self.corporate_id = corporate_id
        self.reason = reason
        # Prefer friendly user_message (never expose Mongo DB names to the client)
        if user_message:
            message = user_message
        else:
            message = f"Invalid corporate_id: {corporate_id!r}"
            if reason:
                message += f" ({reason})"
        super().__init__(message)


# Backward-compatible alias for callers that still catch UnknownTenantError
class UnknownTenantError(InvalidCorporateIdError):
    pass


def validate_corporate_id(raw: str) -> str:
    corporate_id = (raw or "").strip()
    if not corporate_id:
        raise InvalidCorporateIdError(raw, "corporate_id is required")
    if not _CORPORATE_ID_RE.fullmatch(corporate_id):
        raise InvalidCorporateIdError(
            corporate_id,
            "use letters, numbers, underscore, hyphen only (max 63 chars)",
        )
    return corporate_id


# Every corporate_id reads from the Mongo database of the same name, except
# the overrides below — must match DB_NAME_OVERRIDES in app/sync/*_live_api.py
# (currently none).
# _CORPORATE_DB_OVERRIDES: Dict[str, str] = {"AFMQA": "AFMQA"}
_CORPORATE_DB_OVERRIDES: Dict[str, str] = {}


def _database_name(corporate_id: str) -> str:
    override = _CORPORATE_DB_OVERRIDES.get(corporate_id.upper())
    if override:
        return override
    return f"{TENANT_DB_PREFIX}{corporate_id}"


def verify_tenant_database_exists(corporate_id: str, database: str) -> None:
    """
    Ensure the mapped Mongo database exists.

    A corporate_id seen for the first time gets its database created now
    (same name, with Avaal_order / Avaal_trip / Avaal_invoice); the live sync
    picks every such database up on its next cycle and loads the last 3
    months. That first call gets the welcome message.
    """
    from app.mongo_client import get_mongo_client, list_mongo_database_names
    from app.tenants.provisioning import ensure_tenant

    get_mongo_client().admin.command("ping")
    if not TENANT_DB_PREFIX and database == corporate_id:
        try:
            if ensure_tenant(corporate_id) == "created":
                # The DB may have been deleted and created again: forget any
                # cached "ready" state of the old one.
                for key in [k for k in _ready if k[0] == database]:
                    _ready.discard(key)
                raise InvalidCorporateIdError(
                    corporate_id,
                    reason="tenant_database_created",
                    user_message=new_tenant_user_message(),
                )
        except InvalidCorporateIdError:
            raise
        except Exception:  # noqa: BLE001 - fall back to the plain existence check
            logger.exception("Could not provision tenant %s", corporate_id)

    existing = set(list_mongo_database_names())
    if database not in existing:
        logger.warning(
            "Tenant DB not ready: corporate_id=%s database=%s",
            corporate_id,
            database,
        )
        raise InvalidCorporateIdError(
            corporate_id,
            reason="tenant_database_missing",
            user_message=pending_tenant_user_message(corporate_id),
        )


def get_tenant_config(
    corporate_id: str, *, verify_exists: bool = True, domain: str | None = None
) -> TenantConfig:
    """
    Map corporate_id -> Mongo database (same name, optional prefix/override).

    If verify_exists=True (default):
      - new corporate_id -> database created, welcome message raised
      - domain given ("orders" / "trips" / "invoices") and its first 3-month
        load is still running -> "working on the data" message raised
    """
    corporate_id = validate_corporate_id(corporate_id)
    database = _database_name(corporate_id)

    if verify_exists:
        verify_tenant_database_exists(corporate_id, database)
        if domain and not is_domain_data_ready(database, domain):
            logger.info("Tenant data still loading: corporate_id=%s domain=%s",
                        corporate_id, domain)
            raise InvalidCorporateIdError(
                corporate_id,
                reason="tenant_data_loading",
                user_message=pending_tenant_user_message(corporate_id),
            )

    logger.info(
        "Tenant matched: corporate_id=%s database=%s collections=%s",
        corporate_id,
        database,
        DEFAULT_COLLECTIONS,
    )

    return TenantConfig(
        corporate_id=corporate_id,
        company_name=corporate_id,
        database=database,
        collections=dict(DEFAULT_COLLECTIONS),
        namespaces=dict(DEFAULT_NAMESPACES),
        metadata_types=dict(DEFAULT_METADATA_TYPES),
    )


def list_tenant_ids() -> list[str]:
    """Dynamic mode — tenants are not pre-registered."""
    return []
