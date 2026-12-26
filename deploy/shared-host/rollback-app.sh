#!/usr/bin/env bash
# On the instance: switch GuardianSwarm to the previous (or a named) loaded image. Touches only /opt/guardianswarm.
#   /opt/guardianswarm/rollback-app.sh [tag]
set -euo pipefail
cd "${GUARDIANSWARM_DIR:-/opt/guardianswarm}"
CUR=$(grep -E '^GUARDIANSWARM_TAG=' .env | cut -d= -f2-)
T=${1:-$(grep -oE 'previous=[0-9a-f]{12}' releases.log 2>/dev/null | tail -1 | cut -d= -f2 || true)}
{ [ -n "$T" ] && docker image inspect "guardianswarm:$T" >/dev/null 2>&1; } || { echo "guardianswarm:${T:-<none>} is not loaded:"; docker images guardianswarm; exit 1; }
sed -i "s/^GUARDIANSWARM_TAG=.*/GUARDIANSWARM_TAG=$T/" .env
echo "$(date -u +%FT%TZ) rollback from=$CUR to=$T" >> releases.log
docker compose up -d --wait --wait-timeout 60
docker compose ps
