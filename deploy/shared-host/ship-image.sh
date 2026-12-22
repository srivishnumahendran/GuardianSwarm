#!/usr/bin/env bash
# Ship a verified release to the shared instance. Touches only /opt/guardianswarm and its Compose project.
#   bash scripts/verify_docker.sh
#   bash deploy/shared-host/ship-image.sh <static-ip> [ssh-key]
# The app is not public until the Caddy route is applied (docs/DEPLOYMENT.md).
set -euo pipefail
IP=${1:?usage: ship-image.sh <static-ip> [ssh-key]}
KEY=${2:-$HOME/.ssh/tracelens-lightsail}
HOST=ubuntu@$IP
SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 "$HOST")
cd "$(dirname "$0")/../.."
command -v docker >/dev/null || export PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"
. scripts/image_inputs.sh

[ -z "$(git status --porcelain -- "${IMAGE_INPUTS[@]}")" ] || { echo "Uncommitted image inputs; commit and verify again." >&2; exit 1; }
REL=outputs/release
TAG=${RELEASE:-$(ls -t "$REL"/guardianswarm-*.json 2>/dev/null | head -1 | sed -E 's#.*/guardianswarm-([0-9a-f]{12})\.json#\1#')}
[ -n "$TAG" ] && [ -f "$REL/guardianswarm-$TAG.tar.gz" ] || { echo "No verified release. Run: bash scripts/verify_docker.sh" >&2; exit 1; }
field() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$REL/guardianswarm-$TAG.json" "$1"; }
REV=$(field revision); IMAGE_ID=$(field image_id)
git diff --quiet "$REV" HEAD -- "${IMAGE_INPUTS[@]}" || { echo "Image inputs changed since $TAG was verified." >&2; exit 1; }
(cd "$REL" && shasum -a 256 -c "guardianswarm-$TAG.tar.gz.sha256" >/dev/null) || { echo "Local archive checksum mismatch" >&2; exit 1; }
SHA=$(cut -d' ' -f1 "$REL/guardianswarm-$TAG.tar.gz.sha256")
echo "Release guardianswarm:$TAG  revision $REV  image $IMAGE_ID"

"${SSH[@]}" "docker network inspect tracelens_default >/dev/null" || { echo "The proxy network is missing." >&2; exit 1; }
[ "$("${SSH[@]}" 'df --output=avail -m / | tail -1' | tr -d ' ')" -gt 3000 ] || { echo "Less than 3 GB free on the instance" >&2; exit 1; }
[ "$("${SSH[@]}" "free -m | awk '/Mem:/ {print \$7}'")" -gt 400 ] || { echo "Less than 400 MB of memory available on the instance" >&2; exit 1; }
if ! "${SSH[@]}" "docker image inspect guardianswarm:$TAG --format '{{.Id}}'" 2>/dev/null | grep -qx "$IMAGE_ID"; then
  scp -q -i "$KEY" "$REL/guardianswarm-$TAG.tar.gz" "$HOST:/tmp/"
  "${SSH[@]}" "echo '$SHA  /tmp/guardianswarm-$TAG.tar.gz' | sha256sum -c --quiet && gunzip -c /tmp/guardianswarm-$TAG.tar.gz | docker load >/dev/null && rm /tmp/guardianswarm-$TAG.tar.gz"
fi
[ "$("${SSH[@]}" "docker image inspect guardianswarm:$TAG --format '{{.Id}}'")" = "$IMAGE_ID" ] || { echo "Image ID mismatch after load" >&2; exit 1; }
echo "Remote image ID matches the verified image."

"${SSH[@]}" "sudo install -d -o ubuntu -g ubuntu -m 755 /opt/guardianswarm"
scp -q -i "$KEY" deploy/shared-host/{compose.yaml,env.example,healthwatch-app.sh,rollback-app.sh} "$HOST:/opt/guardianswarm/"
"${SSH[@]}" "TAG=$TAG REV=$REV bash -s" <<'REMOTE'
set -euo pipefail
cd /opt/guardianswarm
[ -f .env ] || cp env.example .env
chmod 600 .env; chmod 755 healthwatch-app.sh rollback-app.sh
PREVIOUS=$(grep -E '^GUARDIANSWARM_TAG=' .env | cut -d= -f2- || true); [ "$PREVIOUS" = REPLACE_WITH_TAG ] && PREVIOUS=
sed -i "s/^GUARDIANSWARM_TAG=.*/GUARDIANSWARM_TAG=$TAG/" .env
echo "$(date -u +%FT%TZ) previous=${PREVIOUS:-none} new=$TAG revision=$REV" | tee -a releases.log
docker compose up -d
for i in $(seq 1 30); do
  [ "$(docker inspect -f '{{.State.Health.Status}}' "$(docker compose ps -q guardianswarm)")" = healthy ] && break
  sleep 2
  if [ "$i" = 30 ]; then
    echo "guardianswarm:$TAG did not become healthy." >&2
    if [ -n "$PREVIOUS" ]; then sed -i "s/^GUARDIANSWARM_TAG=.*/GUARDIANSWARM_TAG=$PREVIOUS/" .env; docker compose up -d; echo "Rolled back to $PREVIOUS." >&2
    else docker compose stop; echo "First release: GuardianSwarm stopped; the other apps are untouched." >&2; fi
    exit 1
  fi
done
echo "*/5 * * * * ubuntu /opt/guardianswarm/healthwatch-app.sh" | sudo tee /etc/cron.d/guardianswarm-healthwatch >/dev/null
docker images guardianswarm --format '{{.Tag}}' | grep -vxE "$TAG|${PREVIOUS:-none}" | xargs -r -I{} docker rmi guardianswarm:{} >/dev/null || true
docker compose ps
REMOTE
