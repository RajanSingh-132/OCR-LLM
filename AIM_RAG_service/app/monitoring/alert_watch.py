"""
AFM alert watcher - emails problems with the AFM services.

Reads the systemd journal of the watched services live and sends an email when:
  - a service STARTS, STOPS or CRASHES
  - an ERROR or WARNING is logged, grouped by kind:
      MongoDB connection, Embedding (Bedrock), Order API, Trip API, Invoice API,
      Order / Trip / Invoice sync, other errors
  - the live sync makes no progress for ALERT_STALL_MINUTES ("sync stalled")
  - a NEW company database is picked up by the live sync (info email)
and a RESOLVED email when a problem kind recovers (Mongo back, API OK again,
embedding saving records again, sync progressing again).

Repeats: the same error (same kind + same message, ignoring company codes and
numbers) is emailed the 1st time, then again every ALERT_REPEAT_EVERY times
(default 25: at 25, 50, 75 ...) with the count. If it does not happen for
ALERT_RESET_HOURS (default 6), the next one counts as new again.

  python -m app.monitoring.alert_watch                  # run (the afm-alert service)
  python -m app.monitoring.alert_watch --test           # send one test email
  python -m app.monitoring.alert_watch --replay FILE --print
        # feed log lines from FILE ("<unit>\\t<message>" or
        # "<unit>\\tSYSTEMD\\t<message>") and print the emails instead of sending

.env:
  ALERT_SMTP_HOST, ALERT_SMTP_PORT (587 = STARTTLS, 465 = SSL),
  ALERT_SMTP_USER, ALERT_SMTP_PASSWORD, ALERT_EMAIL_FROM,
  ALERT_EMAIL_TO (comma separated)
  optional: ALERT_UNITS (default afm-live-sync,aim-rag),
            ALERT_REPEAT_EVERY (25), ALERT_RESET_HOURS (6), ALERT_STALL_MINUTES (90)
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import smtplib
import socket
import subprocess
import sys
import threading
import time
from email.message import EmailMessage
from typing import Dict, Iterator, List, Optional, Tuple

from dotenv import load_dotenv

_SERVICE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
load_dotenv(os.path.join(_SERVICE_ROOT, ".env"))


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


UNITS = [u.strip() for u in _env("ALERT_UNITS", "afm-live-sync,aim-rag").split(",") if u.strip()]
REPEAT_EVERY = max(1, int(_env("ALERT_REPEAT_EVERY", "25")))
RESET_SECONDS = float(_env("ALERT_RESET_HOURS", "6")) * 3600
STALL_SECONDS = float(_env("ALERT_STALL_MINUTES", "90")) * 60
STALL_UNIT = "afm-live-sync"
STATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alert_state.json")
HOSTNAME = socket.gethostname()
PRINT_ONLY = False  # --print: show emails on the console instead of sending

# ---------------------------------------------------------------- patterns ---
# Start of one log record: "2026-11-24 16:50:34,420 ERROR app.sync.live_sync: msg"
# or uvicorn / basicConfig style "ERROR:    msg" / "ERROR:api:msg".
_HEADER = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+ (?P<l1>DEBUG|INFO|WARNING|ERROR|CRITICAL) (?P<logger>[\w.]+): ?"
    r"|(?P<l2>DEBUG|INFO|WARNING|ERROR|CRITICAL):[\w.]*:? *)(?P<msg>.*)$"
)
_EXC_LINE = re.compile(r"^([\w.]+(?:Error|Exception|Reconnect|Timeout|Failure|Exit)): ?(.*)$")

# Normal, already handled -> never emailed.
_IGNORE = [
    re.compile(r"Bedrock throttled; retry"),   # wait-and-retry in progress
    re.compile(r"^langchain_aws"),             # logged before our own handling
]

_DOMAINS = ("order", "trip", "invoice")

# Lines proving a problem kind is fixed again.
_RECOVERY = {
    "MongoDB connection": re.compile(r"\{'ok': True|initial load done"),
    "Embedding (Bedrock)": re.compile(r"initial load done|'documents_inserted': [1-9]"),
    **{f"{d.capitalize()} API": re.compile(rf"(?:cycle \d+ )?{d}: (?:initial load done|\{{'ok': True)")
       for d in _DOMAINS},
}

# Live-sync line when new company databases appear (app/sync/tenant_source.py):
# "Tenant list: 70 company databases; new: ['AFN01825']"
_NEW_COMPANIES = re.compile(r"Tenant list: (\d+) company databases; new: \[([^\]]*)\]")

# Live-sync lines that mean "making progress" (for the stall check).
_ACTIVITY = re.compile(r"tenant done|initial load done|cycle \d+ \w+: \{|cycle \d+ finished")

_SYSTEMD_START = re.compile(r"^Started ")
_SYSTEMD_STOP = re.compile(r"^Stopped ")
_SYSTEMD_CRASH = re.compile(r"Failed with result")


def _now() -> float:
    return time.time()


def _fmt(ts: float) -> str:
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def normalize(text: str) -> str:
    """Same error for different companies / numbers -> same key."""
    s = re.sub(r"\[[A-Za-z0-9_-]+\]", "[ID]", text)
    s = re.sub(r"\b[A-Z]{2,}\d{2,}[A-Z]?\b", "<ID>", s)
    s = re.sub(r"https?://\S+", "<url>", s)
    s = re.sub(r"0x[0-9a-fA-F]+", "#", s)
    s = re.sub(r"\d+", "#", s)
    return re.sub(r"\s+", " ", s).strip()[:200]


# ------------------------------------------------------------------- email ---
def send_email(subject: str, body: str) -> bool:
    if PRINT_ONLY:
        print(f"\n===== EMAIL =====\nSubject: {subject}\n{body}\n=================", flush=True)
        return True

    host = _env("ALERT_SMTP_HOST")
    port = int(_env("ALERT_SMTP_PORT", "587"))
    user = _env("ALERT_SMTP_USER")
    password = os.environ.get("ALERT_SMTP_PASSWORD", "")
    sender = _env("ALERT_EMAIL_FROM", user)
    to = [a.strip() for a in _env("ALERT_EMAIL_TO").split(",") if a.strip()]
    if not host or not to:
        print("alert email NOT sent: set ALERT_SMTP_HOST and ALERT_EMAIL_TO in .env", file=sys.stderr, flush=True)
        return False

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = ", ".join(to)
    msg.set_content(body)

    for attempt in (1, 2, 3):
        try:
            server = (smtplib.SMTP_SSL(host, port, timeout=30) if port == 465
                      else smtplib.SMTP(host, port, timeout=30))
            with server:
                if port != 465:
                    server.starttls()
                if user:
                    server.login(user, password)
                server.send_message(msg)
            print(f"alert email sent: {subject}", flush=True)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"alert email failed (attempt {attempt}/3): {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            time.sleep(10)
    return False


# ------------------------------------------------------------------- state ---
class Watcher:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.state = self._load()
        self.state.setdefault("fingerprints", {})
        self.state.setdefault("open", {})
        self.last_activity = _now()
        self.buffers: Dict[str, dict] = {}

    # --- persistence ---
    @staticmethod
    def _load() -> dict:
        try:
            with open(STATE_PATH, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def _save(self) -> None:
        tmp = STATE_PATH + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=1)
            os.replace(tmp, STATE_PATH)
        except OSError as exc:
            print(f"could not save alert state: {exc}", file=sys.stderr, flush=True)

    # --- core rule: 1st time, then every REPEAT_EVERY ---
    def _count(self, key: str, kind: str) -> Tuple[int, float]:
        now = _now()
        entry = self.state["fingerprints"].get(key)
        if entry is None or now - entry["last"] > RESET_SECONDS:
            entry = {"count": 0, "first": now, "kind": kind}
        entry["count"] += 1
        entry["last"] = now
        self.state["fingerprints"][key] = entry
        return entry["count"], entry["first"]

    @staticmethod
    def _should_send(count: int) -> bool:
        return count == 1 or count % REPEAT_EVERY == 0

    def _body(self, unit: str, kind: str, count: int, first: float, message: str, details: str) -> str:
        lines = [
            f"Service : {unit}",
            f"Server  : {HOSTNAME}",
            f"Time    : {_fmt(_now())}",
            f"Kind    : {kind}",
        ]
        if count > 1:
            lines.append(f"Count   : {count} times since {_fmt(first)} (same error)")
        lines += ["", "Message:", message]
        if details:
            lines += ["", "Details:", details]
        lines += ["", f"(Same error is emailed again every {REPEAT_EVERY} times.)"]
        return "\n".join(lines)

    # --- problems ---
    def problem(self, unit: str, level: str, kind: str, key_text: str, message: str, details: str) -> None:
        with self.lock:
            key = f"{kind}|{normalize(key_text)}"
            count, first = self._count(key, kind)
            if self._should_send(count):
                tag = "ALERT" if level in ("ERROR", "CRITICAL") else "WARNING"
                subject = f"[AFM {tag}] {kind} - {unit}"
                if count > 1:
                    subject += f" (repeated {count}x)"
                send_email(subject, self._body(unit, kind, count, first, message, details))
                if kind in _RECOVERY or kind == "Sync stalled":
                    self.state["open"].setdefault(kind, {"since": first, "unit": unit})
            self._save()

    def resolved(self, kind: str, line: str) -> None:
        with self.lock:
            info = self.state["open"].pop(kind, None)
            if info is None:
                return
            for key in [k for k, v in self.state["fingerprints"].items() if v.get("kind") == kind]:
                del self.state["fingerprints"][key]
            send_email(
                f"[AFM RESOLVED] {kind} - {info.get('unit', '?')}",
                "\n".join([
                    f"Service : {info.get('unit', '?')}",
                    f"Server  : {HOSTNAME}",
                    f"Problem since : {_fmt(info['since'])}",
                    f"Resolved at   : {_fmt(_now())}",
                    "", "Seen working again:", line[:500],
                ]),
            )
            self._save()

    # --- systemd service events ---
    def service_event(self, unit: str, message: str) -> None:
        if _SYSTEMD_START.search(message):
            event, kind = "STARTED", "Service started"
        elif _SYSTEMD_STOP.search(message):
            event, kind = "STOPPED", "Service stopped"
        elif _SYSTEMD_CRASH.search(message):
            event, kind = "CRASHED", "Service crashed"
        else:
            return
        with self.lock:
            count, first = self._count(f"{kind}|{unit}", kind)
            if self._should_send(count):
                tag = "ALERT" if event == "CRASHED" else "INFO"
                subject = f"[AFM {tag}] {unit} {event}"
                if count > 1:
                    subject += f" ({count}x)"
                send_email(subject, self._body(unit, kind, count, first, message, ""))
            self._save()

    # --- new company databases picked up by the live sync ---
    def new_companies(self, unit: str, line: str) -> None:
        m = _NEW_COMPANIES.search(line)
        if not m:
            return
        codes = [c.strip().strip("'\"") for c in m.group(2).split(",") if c.strip()]
        if not codes:
            return
        send_email(
            f"[AFM INFO] New company: {', '.join(codes)} - {unit}",
            "\n".join([
                f"Service : {unit}",
                f"Server  : {HOSTNAME}",
                f"Time    : {_fmt(_now())}",
                f"New     : {', '.join(codes)}",
                f"Total companies now: {m.group(1)}",
                "",
                "The Mongo database (Avaal_order, Avaal_trip, Avaal_invoice) exists and",
                "the live sync has started the 3-month initial load (pageSize 200).",
                "Until it finishes, users of this company get the \"We are working on",
                "the data\" reply; after that the AI answers normally.",
            ]),
        )

    # --- one complete log record (header + continuation lines) ---
    def record(self, unit: str, level: str, logger: str, msg: str, extra: List[str]) -> None:
        line = msg
        if unit == STALL_UNIT and level == "INFO":
            self.new_companies(unit, line)
        # progress / recovery signals
        if unit == STALL_UNIT and _ACTIVITY.search(line):
            self.last_activity = _now()
            if "Sync stalled" in self.state["open"]:
                self.resolved("Sync stalled", line)
        if level == "INFO":
            for kind, pattern in _RECOVERY.items():
                if kind in self.state["open"] and pattern.search(line):
                    self.resolved(kind, line)
            return
        if level not in ("WARNING", "ERROR", "CRITICAL"):
            return

        header = f"{logger}: {msg}" if logger else msg
        if any(p.search(header) for p in _IGNORE):
            return

        exc_lines = [m.group(0) for m in (_EXC_LINE.match(x.strip()) for x in extra) if m]
        main_exc = exc_lines[-1] if exc_lines else ""
        kind = classify(msg, " ".join(exc_lines), level)
        details = "\n".join(extra[-40:])
        self.problem(unit, level, kind, main_exc or msg, msg, details)

    # --- line feed with buffering of multi-line records ---
    def feed(self, unit: str, message: str, is_systemd: bool) -> None:
        if is_systemd:
            self.flush(unit)
            self.service_event(unit, message)
            return
        m = _HEADER.match(message)
        if m:
            self.flush(unit)
            self.buffers[unit] = {
                "level": m.group("l1") or m.group("l2"),
                "logger": m.group("logger") or "",
                "msg": m.group("msg"),
                "extra": [],
                "ts": _now(),
            }
        elif unit in self.buffers:
            buf = self.buffers[unit]
            if len(buf["extra"]) < 400:
                buf["extra"].append(message)
            buf["ts"] = _now()

    def flush(self, unit: str, older_than: float = 0.0) -> None:
        buf = self.buffers.get(unit)
        if buf is None or _now() - buf["ts"] < older_than:
            return
        del self.buffers[unit]
        try:
            self.record(unit, buf["level"], buf["logger"], buf["msg"], buf["extra"])
        except Exception as exc:  # noqa: BLE001 - the watcher must keep running
            print(f"alert watcher error: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    def flush_all(self, older_than: float = 0.0) -> None:
        with self.lock:
            for unit in list(self.buffers):
                self.flush(unit, older_than)

    def check_stall(self) -> None:
        if STALL_UNIT not in UNITS:
            return
        idle = _now() - self.last_activity
        if idle > STALL_SECONDS and "Sync stalled" not in self.state["open"]:
            self.problem(
                STALL_UNIT, "ERROR", "Sync stalled", "no progress",
                f"No sync progress for {int(idle // 60)} minutes (no company finished, "
                "no records saved). Embedding / API / Mongo may be stuck, or the service is stopped.",
                "",
            )


def classify(msg: str, exc_text: str, level: str) -> str:
    text = f"{msg} {exc_text}"
    if re.search(r"pymongo|AutoReconnect|ServerSelectionTimeout|NetworkTimeout|ConnectionFailure", exc_text):
        return "MongoDB connection"
    if re.search(r"Throttling|InvokeModel|bedrock|botocore|AccessDenied|UnrecognizedClient|ExpiredToken|token limit",
                 exc_text, re.I):
        return "Embedding (Bedrock)"
    domain = next((d for d in _DOMAINS if re.search(rf"\b{d}\b", msg)), None)
    if domain and re.search(r"requests\.|HTTPError|ConnectionError|ReadTimeout|ConnectTimeout|"
                            r"search failed|JSONDecodeError", text):
        return f"{domain.capitalize()} API"
    if domain:
        return f"{domain.capitalize()} sync"
    return "Error" if level in ("ERROR", "CRITICAL") else "Warning"


# ----------------------------------------------------------------- sources ---
def journal_entries() -> Iterator[Tuple[str, str, bool]]:
    cmd = ["journalctl", "-f", "-n", "0", "-o", "json"]
    for unit in UNITS:
        cmd += ["-u", f"{unit}.service"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1)
    assert proc.stdout is not None
    for raw in proc.stdout:
        try:
            entry = json.loads(raw)
        except ValueError:
            continue
        message = entry.get("MESSAGE")
        if isinstance(message, list):
            message = bytes(message).decode("utf-8", "replace")
        if not isinstance(message, str):
            continue
        is_systemd = entry.get("SYSLOG_IDENTIFIER") == "systemd" or entry.get("_PID") == "1"
        unit = entry.get("UNIT") or entry.get("_SYSTEMD_UNIT") or "?"
        if unit.endswith(".service"):
            unit = unit[: -len(".service")]
        yield unit, message, is_systemd
    raise RuntimeError(f"journalctl exited with code {proc.wait()}")


def replay_entries(path: str) -> Iterator[Tuple[str, str, bool]]:
    with open(path, encoding="utf-8") as f:
        for raw in f:
            raw = raw.rstrip("\n")
            if not raw:
                continue
            parts = raw.split("\t")
            if len(parts) >= 3 and parts[1] == "SYSTEMD":
                yield parts[0], "\t".join(parts[2:]), True
            elif len(parts) >= 2:
                yield parts[0], "\t".join(parts[1:]), False
            else:
                yield STALL_UNIT, raw, False


# -------------------------------------------------------------------- main ---
def main() -> int:
    global PRINT_ONLY
    parser = argparse.ArgumentParser(description="Email alerts for the AFM services")
    parser.add_argument("--test", action="store_true", help="send one test email and exit")
    parser.add_argument("--replay", metavar="FILE", help="read log lines from FILE instead of the journal")
    parser.add_argument("--print", dest="print_only", action="store_true", help="print emails instead of sending")
    args = parser.parse_args()
    PRINT_ONLY = args.print_only

    if args.test:
        ok = send_email(f"[AFM TEST] Alert email from {HOSTNAME}",
                        f"If you can read this, AFM alert emails work.\nServer: {HOSTNAME}\n"
                        f"Watching: {', '.join(UNITS)}")
        return 0 if ok else 1

    watcher = Watcher()

    if args.replay:
        for unit, message, is_systemd in replay_entries(args.replay):
            with watcher.lock:
                watcher.feed(unit, message, is_systemd)
        watcher.flush_all()
        return 0

    def ticker() -> None:
        while True:
            time.sleep(15)
            watcher.flush_all(older_than=2.0)
            try:
                watcher.check_stall()
            except Exception as exc:  # noqa: BLE001
                print(f"stall check error: {exc}", file=sys.stderr, flush=True)

    threading.Thread(target=ticker, daemon=True).start()
    send_email(f"[AFM INFO] Alert watcher started on {HOSTNAME}",
               f"Watching: {', '.join(UNITS)}\nSame error is emailed again every {REPEAT_EVERY} times.")
    while True:
        try:
            for unit, message, is_systemd in journal_entries():
                with watcher.lock:
                    watcher.feed(unit, message, is_systemd)
        except Exception as exc:  # noqa: BLE001 - restart journalctl after a pause
            print(f"journal reader stopped ({exc}); restarting in 10s", file=sys.stderr, flush=True)
            time.sleep(10)


if __name__ == "__main__":
    raise SystemExit(main())
