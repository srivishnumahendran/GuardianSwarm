#!/usr/bin/env bash
# Build the production image, check it in a locked-down throwaway container, and save it as a release archive.
#   bash scripts/verify_docker.sh            # needs committed image inputs; writes outputs/release/
#   ALLOW_DIRTY=1 bash scripts/verify_docker.sh   # checks only, no archive
set -euo pipefail
cd "$(dirname "$0")/.."
command -v docker >/dev/null || export PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"
. scripts/image_inputs.sh
BP=/guardianswarm; PORT=${VERIFY_PORT:-8622}; ORIGIN=http://127.0.0.1:$PORT; BASE=$ORIGIN$BP; NAME=guardianswarm-verify
REV=$(git rev-parse HEAD 2>/dev/null || echo unversioned)
if [ -n "${ALLOW_DIRTY:-}" ]; then TAG=dev
else
  [ -z "$(git status --porcelain -- "${IMAGE_INPUTS[@]}")" ] || { echo "Uncommitted image inputs. A release must map to one commit." >&2; exit 1; }
  TAG=${REV:0:12}
fi
PASSED=0
ok() { PASSED=$((PASSED + 1)); echo "PASS: $*"; }
fail() { echo "FAIL: $*" >&2; docker logs $NAME 2>&1 | tail -20 >&2 || true; docker rm -f $NAME >/dev/null 2>&1 || true; exit 1; }
status() { curl -s -o /dev/null -w '%{http_code}' "$@"; }
expect() { local want=$1; shift; local got; got=$(status "$@"); [ "$got" = "$want" ] || fail "${*: -1} returned $got, expected $want"; }

docker build --quiet --platform linux/amd64 -f docker/studio.Dockerfile --build-arg GS_REVISION="$REV" -t "guardianswarm:$TAG" . >/dev/null
IMAGE_ID=$(docker image inspect "guardianswarm:$TAG" --format '{{.Id}}')
SIZE=$(docker image inspect "guardianswarm:$TAG" --format '{{.Size}}' | awk '{printf "%.0f", $1/1e6}')
echo "image $IMAGE_ID  ${SIZE} MB"
[ "$SIZE" -lt 400 ] && ok "image is ${SIZE} MB" || fail "image is ${SIZE} MB"

docker rm -f $NAME >/dev/null 2>&1 || true
START=$(python3 -c 'import time; print(time.time())')
docker run -d --name $NAME --platform linux/amd64 -p 127.0.0.1:$PORT:8600 -e GS_RATE_PER_MINUTE=120000 --read-only --tmpfs /tmp:size=8m \
  --cap-drop ALL --security-opt no-new-privileges:true --memory 160m --cpus 0.5 --pids-limit 64 "guardianswarm:$TAG" >/dev/null
for i in $(seq 1 80); do curl -sf -o /dev/null $BASE/api/ready && break; sleep 0.25; [ "$i" = 80 ] && fail "not ready after 20 s"; done
ok "ready after $(python3 -c "import time; print(f'{time.time() - $START:.1f}')") s with 160 MB, half a CPU, read-only root and no capabilities"

[ "$(docker exec $NAME id -u)" = 10001 ] || fail "wrong user"; ok "runs as uid 10001"
docker exec $NAME sh -c 'touch /app/probe' 2>/dev/null && fail "application files are writable"; ok "application files are read-only"
[ -z "$(docker exec $NAME sh -c 'find / -xdev \( -name "*.pt" -o -name "*.pkl" -o -name ".env" -o -name "*.pem" -path "/app/*" \) 2>/dev/null')" ] || fail "weights or secrets in the image"
docker exec $NAME python -c 'import importlib.util as u, sys; sys.exit(any(u.find_spec(m) for m in ("torch", "pybullet", "PyFlyt", "streamlit")))' || fail "research packages in the image"
ok "no weights, secrets, PyTorch or simulator in the image"
curl -sf $BASE/api/health | grep -q "\"revision\":\"$REV\"" || fail "health does not report the revision"; ok "health reports revision ${REV:0:12}"

PAGE=$(curl -sf $BASE/)
for f in $(printf '%s' "$PAGE" | grep -oE '(src|href)="[^"]+"' | sed -E 's/.*="([^"]+)"/\1/'); do case $f in $BP/*) expect 200 "$ORIGIN$f" ;; *) fail "asset outside $BP: $f" ;; esac; done
ok "every linked asset loads from $BP/"
for p in / /replay /analytics /evaluation /models /lab /methodology /api/runs /api/models /api/evaluation /api/replays; do expect 200 $BASE$p; done; ok "all pages and collections load directly"
[ "$(curl -s -o /dev/null -w '%{http_code} %{redirect_url}' $BASE)" = "308 $BASE/" ] || fail "$BP does not redirect"; expect 404 $ORIGIN/; expect 404 $ORIGIN/api/ready; ok "nothing is served outside $BP/"
for p in /nope /api/nope /api/replays/..%2f..%2fserver%2fapp.py /..%2f..%2fetc%2fpasswd /server/app.py /data/studio/runs.json /api/docs; do expect 404 --path-as-is "$BASE$p"; done; ok "unknown and traversal paths are 404"
for m in POST PUT PATCH DELETE; do expect 405 -X $m $BASE/api/runs; done; ok "read-only: other methods are 405"
HEAD=$(curl -sI $BASE/ | tr -d '\r' | tr 'A-Z' 'a-z')
for h in content-security-policy x-content-type-options x-frame-options referrer-policy permissions-policy; do grep -q "^$h:" <<<"$HEAD" || fail "missing header $h"; done
grep -q '^server:' <<<"$HEAD" && fail "server header exposed"; ok "security headers present, server header absent"

docker restart -t 10 $NAME >/dev/null
for i in $(seq 1 80); do curl -sf -o /dev/null $BASE/api/ready && break; sleep 0.25; [ "$i" = 80 ] && fail "not ready after a restart"; done; ok "comes back after a restart"
for i in $(seq 1 60); do [ "$(docker inspect -f '{{.State.Health.Status}}' $NAME)" = healthy ] && break; sleep 1; [ "$i" = 60 ] && fail "Docker health check never passed"; done; ok "Docker health check passes"
docker logs $NAME 2>&1 | grep -qE "Traceback|ERROR" && fail "errors in the log"; ok "no errors in the log"
docker rm -f $NAME >/dev/null
echo "$PASSED checks passed"

[ -n "${ALLOW_DIRTY:-}" ] && exit 0
REL=outputs/release; mkdir -p $REL
docker save "guardianswarm:$TAG" | gzip -1 > "$REL/guardianswarm-$TAG.tar.gz"
(cd $REL && shasum -a 256 "guardianswarm-$TAG.tar.gz" > "guardianswarm-$TAG.tar.gz.sha256")
printf '{"tag":"%s","revision":"%s","image_id":"%s","base_path":"%s","size_mb":%s,"verified_at":"%s"}\n' "$TAG" "$REV" "$IMAGE_ID" "$BP" "$SIZE" "$(date -u +%FT%TZ)" > "$REL/guardianswarm-$TAG.json"
echo "Release guardianswarm:$TAG saved to $REL"
