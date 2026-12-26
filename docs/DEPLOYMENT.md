# Deployment

> **Status: deferred by the owner.** Nothing here has been run against a server. The steps are ready for when
> a host is chosen. The target below is the planned shared instance; another host needs only a different
> address and, if it has no existing Caddy proxy, the stand-alone route in `deploy/shared-host/guardianswarm.caddy`.

GuardianSwarm is designed to run as one read-only container beside other apps on a shared Lightsail instance.
Caddy, which belongs to another project on that instance, handles HTTPS and routes by path.

```
browser ── https://<ip>/guardianswarm/ ── Caddy ──(private Docker network)── guardianswarm:8600
                        /tracelens/  ─────┤
                        /careeros/   ─────┘
```

The app has its own Compose project in `/opt/guardianswarm`. It publishes no port, stores nothing, and has no secrets.

## Before a release

```bash
bash scripts/verify_docker.sh      # builds from a commit, checks the running container, saves outputs/release/
```

The release archive carries a checksum and an image ID. Shipping stops if either differs on the server.

## First deployment

1. **Ship the image.** The app starts but is not reachable from outside yet.
   ```bash
   bash deploy/shared-host/ship-image.sh <static-ip>
   ```
2. **Check it from inside the instance**, through the private network.
   ```bash
   ssh -i <key> ubuntu@<static-ip> 'docker run --rm --network tracelens_default --entrypoint wget caddy:2.11.9-alpine -qO- http://guardianswarm:8600/guardianswarm/api/ready'
   ```
3. **Add the route.** Start from the Caddyfile that is live on the server, never from an old copy.
   ```bash
   scp -i <key> ubuntu@<static-ip>:/opt/tracelens/Caddyfile /tmp/Caddyfile.live
   diff /tmp/Caddyfile.live <proxy-repo>/deploy/lightsail/Caddyfile        # must be identical; stop if not
   python3 deploy/shared-host/render-caddyfile.py /tmp/Caddyfile.live > /tmp/Caddyfile.new
   diff /tmp/Caddyfile.live /tmp/Caddyfile.new                             # only the reserved GuardianSwarm block changes
   cp /tmp/Caddyfile.new <proxy-repo>/deploy/lightsail/Caddyfile
   bash <proxy-repo>/deploy/lightsail/apply-config.sh <static-ip>
   ```
   That script validates the file, takes a backup, restarts Caddy (about one second of downtime for every app)
   and rolls back by itself if the neighbouring apps stop answering.
4. **Verify the live site**, neighbours included.
   ```bash
   bash scripts/verify_live.sh https://<static-ip> <commit>
   ```

## Later releases

Run `verify_docker.sh`, `ship-image.sh`, then `verify_live.sh`. The route does not change, so Caddy is not touched.

## Rollback

| Problem | Action | Effect on other apps |
|---|---|---|
| A new version is not healthy | `ship-image.sh` puts the previous one back by itself | None |
| A new version is healthy but wrong | On the instance: `/opt/guardianswarm/rollback-app.sh [tag]` | None |
| The route causes trouble | On the instance: `/opt/tracelens/apply-config.sh --rollback /opt/tracelens/backups/<timestamp>` | Caddy restarts, about 1 s |
| Remove the app | Roll the route back, then `cd /opt/guardianswarm && docker compose down`, and delete `/etc/cron.d/guardianswarm-healthwatch` | None after the route change |

## Operations

- A cron job runs `healthwatch-app.sh` every five minutes. It checks this app only and restarts only this app, at most three times in six hours. Read it with `journalctl -t guardianswarm-healthwatch`.
- Logs are capped at 3 files of 5 MB: `docker logs guardianswarm-guardianswarm-1`.
- `FORWARDED_ALLOW_IPS=*` is safe here only because the port is unpublished and Caddy replaces any `X-Forwarded-For` header sent by a client. Do not publish the port.
- Do not load-test the public address or the shared instance. Resource and limit tests run locally against the release image (`scripts/measure_container.py`).

## Models and research artifacts

The public image needs no model weights: it serves recorded replays and summaries built in `data/studio/`.
The weights (`checkpoints/*.pt`, `archive/checkpoints/*.pt`) are not in the repository and are shared only
privately by the research owners. To rebuild the data, put them back in place, then:

```bash
python3 -m pipeline.pickle_scan checkpoints/*.pt archive/checkpoints/*.pt   # refuse unexpected pickle imports
docker build --platform linux/amd64 -f docker/research.Dockerfile -t guardianswarm-research:local .
docker run --rm --platform linux/amd64 --network none -v "$PWD:/work" guardianswarm-research:local \
  python -m pipeline.inspect_checkpoints        # refuses any file whose hash is not in PACKAGE_MANIFEST.json
```

The research tools load weights with PyTorch's restricted unpickler (`weights_only=True`, plus plain NumPy
arrays), after the hash check and scan. Resuming training (`train.py`) still uses the full unpickler. None of this
makes an untrusted file safe: only load weights you trust, in the isolated research container, never in the
public image.
