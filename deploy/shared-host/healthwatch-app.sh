#!/usr/bin/env bash
# GuardianSwarm watchdog on the shared host (cron, every 5 min):  journalctl -t guardianswarm-healthwatch --since today
# Checks ONLY GuardianSwarm: its container health and https://<ip>/guardianswarm/api/ready with full certificate validation.
# It may restart the guardianswarm container (at most 3 times in 6 h). It NEVER restarts Caddy or any other app;
# the edge app's own watchdog owns the edge. Optional GUARDIANSWARM_HEARTBEAT_URL in /opt/guardianswarm/.env (Healthchecks.io).
set -uo pipefail
DIR=/opt/guardianswarm; STATE=$DIR/.healthwatch-restarts; MAX=3; WINDOW_H=6
say() { logger -t guardianswarm-healthwatch -- "$*"; }
cd "$DIR" || exit 2
SITE=$(grep -E '^TRACELENS_SITE_ADDRESS=' /opt/tracelens/.env 2>/dev/null | cut -d= -f2-)
HB=$(grep -E '^GUARDIANSWARM_HEARTBEAT_URL=' .env 2>/dev/null | cut -d= -f2-)
now=$(date +%s); touch "$STATE"
awk -v c=$(( now - WINDOW_H * 3600 )) '$1 >= c' "$STATE" > "$STATE.tmp"; mv "$STATE.tmp" "$STATE"; used=$(grep -c . "$STATE" || true)
cid=$(docker compose ps -q guardianswarm 2>/dev/null)
health=$({ [ -n "$cid" ] && docker inspect -f '{{.State.Status}}/{{if .State.Health}}{{.State.Health.Status}}{{end}}' "$cid"; } 2>/dev/null || echo missing)
status=OK
if [ "$health" != running/healthy ] && [ "$health" != running/starting ]; then
  status=DEGRADED; sleep 60
  health=$({ cid=$(docker compose ps -q guardianswarm); [ -n "$cid" ] && docker inspect -f '{{.State.Status}}/{{if .State.Health}}{{.State.Health.Status}}{{end}}' "$cid"; } 2>/dev/null || echo missing)
  if [ "$health" != running/healthy ] && [ ! -e "$DIR/.maintenance" ]; then
    if [ "$used" -lt "$MAX" ]; then say "RECOVER restarting guardianswarm ($health)"; echo "$now" >> "$STATE"; docker compose up -d guardianswarm >/dev/null 2>&1
    else say "ESCALATE guardianswarm $health after $used restarts in ${WINDOW_H}h: not restarting"; fi
  fi
fi
code=$(curl -sS --max-time 15 --connect-to "$SITE:443:127.0.0.1:443" -o /dev/null -w '%{http_code}' "https://$SITE/guardianswarm/api/ready" 2>/dev/null || echo 000)
[ "$code" = 200 ] || status=DEGRADED
summary="$status app=$health https=$code restarts_${WINDOW_H}h=$used/$MAX mem_avail_mb=$(free -m | awk '/Mem:/ {print $7}')"
say "$summary"
if [ -n "$HB" ]; then
  url=$HB; [ "$status" = OK ] || url=${HB%/}/fail
  printf 'url = "%s"\n' "$url" | curl -fsS --max-time 10 --retry 2 -o /dev/null --data-raw "$summary" -K - 2>/dev/null || say "ALERT heartbeat ping failed"
fi
[ "$status" = OK ]
