"""
Show or reset the initial-load state of companies, so the running sync service
loads the last 3 months again (pageSize 1000) on its next cycle.

Records already in Mongo are NOT re-embedded: the reload matches on
id + createdon + modifiedon and only embeds what is missing or changed.

  python scripts/reset_initial_load.py AFN01680                  # show state only
  python scripts/reset_initial_load.py AFN01680 --yes            # reset order + trip + invoice + receipt
  python scripts/reset_initial_load.py AFN01680 --domain order --yes
  python scripts/reset_initial_load.py --all                     # show every active company
  python scripts/reset_initial_load.py --all --yes               # reset every active company

Without --yes nothing is changed. The service does not need a restart.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.mongo_client import get_mongo_client  # noqa: E402
from app.sync import catch_up, initial_load  # noqa: E402
from app.sync import invoice_live_api, order_live_api, receipt_live_api, trip_live_api  # noqa: E402
from app.tenants.provisioning import list_tenant_databases  # noqa: E402

MODULES = {
    "order": order_live_api,
    "trip": trip_live_api,
    "invoice": invoice_live_api,
    "receipt": receipt_live_api,
}


def _fmt(value) -> str:
    return value.isoformat(timespec="seconds") if hasattr(value, "isoformat") else str(value)


def show(mod, cid: str) -> str:
    state = get_mongo_client()[mod._db_name(cid)][mod.SYNC_STATE_COLLECTION]
    flag = state.find_one({"_id": mod.INITIAL_LOAD_STATE_DOC_ID}) or {}
    wm = state.find_one({"_id": catch_up.watermark_doc_id(mod)}) or {}
    if flag:
        load = (f"done {_fmt(flag.get('done_at'))} inserted={flag.get('documents_inserted')}"
                f"{' TRUNCATED' if flag.get('truncated') else ''}")
    else:
        load = "NOT done (initial load runs next cycle)"
    mark = _fmt(wm["synced_until"]) if wm.get("synced_until") else "-"
    return f"{load} | watermark={mark}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Show / reset the 3-month initial load")
    parser.add_argument("codes", nargs="*", help="company codes (= Mongo DB names)")
    parser.add_argument("--all", action="store_true", help="every company database on the Mongo server")
    parser.add_argument("--domain", choices=["order", "trip", "invoice", "receipt", "all"], default="all")
    parser.add_argument("--yes", action="store_true", help="really reset (otherwise only show)")
    args = parser.parse_args()

    codes = [c.strip() for c in args.codes if c.strip()]
    if args.all:
        codes = list_tenant_databases()
    if not codes:
        parser.error("give company codes or --all")

    existing = set(get_mongo_client().list_database_names())
    domains = list(MODULES) if args.domain == "all" else [args.domain]
    reset_count = 0
    for cid in codes:
        if cid not in existing:
            print(f"{cid:12} - no Mongo DB with this name, skipped")
            continue
        for name in domains:
            mod = MODULES[name]
            before = show(mod, cid)
            if args.yes:
                initial_load.reset(mod, cid, watermark=True)
                reset_count += 1
                print(f"{cid:12} {name:8} RESET   (was: {before})")
            else:
                print(f"{cid:12} {name:8} {before}")

    if args.yes:
        print(f"\nReset {reset_count} company/domain pair(s). The running afm-live-sync "
              "service reloads the last 3 months for them on its next cycle.")
    else:
        print("\nNothing changed. Add --yes to reset.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
