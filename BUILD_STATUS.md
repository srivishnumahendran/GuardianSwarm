# Build status

As of 2026-12-22.

| Area | Status |
|---|---|
| Product implementation | **Complete.** Replay studio, training analytics, evaluation, reproduction check, model registry, learning lab, methodology, exports, light and dark themes, phone layout |
| Research verification | **Complete, with stated differences.** The held-out evaluation finished (720 of 720 episodes). 14 of 16 archived episodes and the MAPPO validation score reproduce exactly. IPPO's validation (0.1606 recorded, 0.1333 re-run) and two 12k episodes do not; likely causes are in EVIDENCE §4 |
| UI/UX | **Complete.** Reviewed in a browser on desktop and phone in both themes; axe finds no WCAG 2.2 AA violations; no console errors |
| Testing | **Passing.** See below |
| Docker readiness | **Ready.** Release image verified by 15 checks; local proxy rehearsal passed |
| GitHub and CI | **Prepared, not published.** Local Git history is ready; CI workflow written and its jobs run locally. The repository does not exist yet and needs the owner (see below) |
| Resource registration | **Contribution written, consolidation pending.** `../resource-register.d/GuardianSwarm.csv` follows the shared register's columns; the shared register itself was not edited |
| Production deployment | **DEFERRED BY USER REQUEST.** Nothing was deployed and no server was changed |

## Release

| | |
|---|---|
| Release image | `guardianswarm:90ce7a1f3c6b` |
| Image ID | `sha256:74333d909a8a81ed7cac556c4ee3f7ea4b5ecd8679e91212a5ed517aa39eb24f` |
| Built from | commit `90ce7a1`. Later commits change only documentation and offline research code; `git diff 90ce7a1 -- $(IMAGE_INPUTS)` is empty, so the image contents are the same |
| Archive | `outputs/release/guardianswarm-90ce7a1f3c6b.tar.gz` with a SHA-256 file (local, not in Git) |
| Size, start-up, memory | 218 MB; ready in 2.8–3.5 s; 38 MiB idle, 53 MiB peak at 64 clients |

## Tests (2026-12-22, real data)

| Suite | Result |
|---|---|
| Original research tests (`tests/`, research image) | 69 passed |
| Server, data and lab tests (`tests_studio/`, server environment) | 100 passed, 2 skipped (need PyTorch) |
| Checkpoint scan and restricted loader (`tests_studio/`, research image) | 47 passed |
| Web unit tests (Vitest) | 37 passed |
| Type check (`tsc -b`) | clean |
| End-to-end (Playwright, desktop and phone, both themes, axe), against the release container | 55 passed |
| Release container checks (`scripts/verify_docker.sh`) | 15 passed |
| Local proxy rehearsal (shared Caddy configuration plus the route) | all checks passed |
| Dependency audit (`npm audit`, `pip-audit`) | 0 known vulnerabilities, after upgrading FastAPI/Starlette |

## What needs the owner

1. **Create the GitHub repository.** Private, `srivishnumahendran/GuardianSwarm`, then push the `main` and
   `guardianswarm/dev` branches. `gh` is not installed here and no credentials are configured.
2. **Publication permission.** The research is joint work; see [docs/PUBLICATION.md](docs/PUBLICATION.md) before
   making the repository public or deploying.
3. **Hosting decision**, when the portfolio's shared hosting is reassessed. Then follow
   [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).
