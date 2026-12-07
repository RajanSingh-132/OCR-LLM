#!/usr/bin/env bash
# Install the AFM services as systemd units on Linux.
#
#   sudo bash deploy/linux/install.sh                 # alert + live sync
#   sudo INSTALL_API=1 bash deploy/linux/install.sh   # also the API service
#   sudo APP_DIR=/opt/AIM_RAG_service RUN_USER=ubuntu bash deploy/linux/install.sh
#
# Services:
#   afm-alert        emails start/stop/crash, errors (same error again every 25x), recoveries
#   afm-live-sync    per company: order -> trip -> invoice (200 x all pages first load, then 15)
#                    (a new company DB is created by the API on its first corporate_id)
#   afm-api          FastAPI on API_PORT - only with INSTALL_API=1 (skip it when the
#                    API already runs under another service: same port 8090)
#
# Safe to run again: it rewrites the unit files and restarts the services.
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo "Run with sudo: sudo bash $0" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${APP_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
RUN_USER="${RUN_USER:-${SUDO_USER:-$(whoami)}}"
API_PORT="${API_PORT:-8090}"
INSTALL_API="${INSTALL_API:-0}"
# afm-alert first, so it sees the other services start.
SERVICES=(afm-alert afm-live-sync)
[[ "$INSTALL_API" == "1" ]] && SERVICES+=(afm-api)

echo "App dir : $APP_DIR"
echo "Run as  : $RUN_USER"
echo "Services: ${SERVICES[*]}"
[[ "$INSTALL_API" == "1" ]] && echo "API port: $API_PORT"

# 1. Checks
[[ -f "$APP_DIR/.env" ]] || { echo "Missing $APP_DIR/.env - copy it first." >&2; exit 1; }
[[ -f "$APP_DIR/requirements.txt" ]] || { echo "Missing $APP_DIR/requirements.txt" >&2; exit 1; }
id "$RUN_USER" >/dev/null 2>&1 || { echo "User $RUN_USER does not exist." >&2; exit 1; }

# 2. Windows line endings (files copied from Windows) break bash/systemd.
find "$APP_DIR" -path "$APP_DIR/.venv" -prune -o \
  \( -name "*.py" -o -name "*.sh" -o -name "*.service" -o -name ".env" -o -name "requirements.txt" \) \
  -type f -print0 | xargs -0 sed -i 's/\r$//'

# 3. Python virtualenv + packages (as the service user)
if [[ ! -x "$APP_DIR/.venv/bin/python" ]]; then
  echo "Creating virtualenv ..."
  sudo -u "$RUN_USER" python3 -m venv "$APP_DIR/.venv"
fi
echo "Installing requirements ..."
sudo -u "$RUN_USER" "$APP_DIR/.venv/bin/pip" install --upgrade pip >/dev/null
sudo -u "$RUN_USER" "$APP_DIR/.venv/bin/pip" install -r "$APP_DIR/requirements.txt"

# 4. The sync scripts write log files next to themselves; the alert watcher
#    keeps its repeat counters in app/monitoring.
chown -R "$RUN_USER" "$APP_DIR/app/sync" "$APP_DIR/app/monitoring"

# 5. Unit files
for svc in "${SERVICES[@]}"; do
  sed -e "s|__APP_DIR__|$APP_DIR|g" \
      -e "s|__RUN_USER__|$RUN_USER|g" \
      -e "s|__API_PORT__|$API_PORT|g" \
      "$SCRIPT_DIR/$svc.service" > "/etc/systemd/system/$svc.service"
  echo "Installed /etc/systemd/system/$svc.service"
done
systemctl daemon-reload

# 6. Start in order: alert watcher, sync (then API if installed).
for svc in "${SERVICES[@]}"; do
  systemctl enable "$svc" >/dev/null
  systemctl restart "$svc"
  sleep 3
done

echo
systemctl --no-pager --lines=0 status "${SERVICES[@]}" || true
cat <<EOF

Done. Useful commands:
  systemctl status ${SERVICES[*]}
  journalctl -u afm-live-sync -f            # live logs
  sudo systemctl restart afm-live-sync      # after a code change
  sudo systemctl stop afm-live-sync         # stop one service
  sudo -u $RUN_USER $APP_DIR/.venv/bin/python -m app.monitoring.alert_watch --test   # test email
Log files also in: $APP_DIR/app/sync/live_sync.log
EOF
