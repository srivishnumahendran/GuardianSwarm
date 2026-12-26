#!/usr/bin/env bash
# Read-only checks of the live site, including the neighbouring apps. A few dozen requests; no load test.
#   bash scripts/verify_live.sh https://<ip> [expected revision]
set -uo pipefail
O=${1:?usage: verify_live.sh https://<ip> [revision]}; REV=${2:-}; BAD=0
check() { local want=$1 got; got=$(curl -s --max-time 20 -o /dev/null -w '%{http_code}' "$O$2"); [ "$got" = "$want" ] && echo "ok    $2 $got" || { echo "FAIL  $2 $got (expected $want)"; BAD=1; }; }
for p in "200 /tracelens/" "200 /tracelens/api/ready" "200 /careeros/" "200 /careeros/api/ready" "302 /" "308 /guardianswarm" "404 /not-a-page" \
  "200 /guardianswarm/" "200 /guardianswarm/replay" "200 /guardianswarm/evaluation" "200 /guardianswarm/api/ready" "200 /guardianswarm/api/evaluation" \
  "404 /guardianswarm/nope" "404 /guardianswarm/api/nope"; do check $p; done
H=$(curl -s --max-time 20 "$O/guardianswarm/api/health"); echo "      health $H"
[ -z "$REV" ] || grep -q "$REV" <<<"$H" || { echo "FAIL  revision is not $REV"; BAD=1; }
curl -sI --max-time 20 "$O/guardianswarm/" | grep -qi '^content-security-policy:' && echo "ok    security headers" || { echo "FAIL  security headers"; BAD=1; }
exit $BAD
