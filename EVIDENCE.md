# Evidence

What was checked while building the studio, how, and what was found. Commands are given so that each finding can be
repeated. Dates are 2026-12-21 and 2026-12-22.

## 1. The original package

- **Preserved:** `private/original-2026-12-21.tar.gz`, 136 files, read-only, with a SHA-256 file beside it.
  Five of the 136 were editor-extension files (`.github/modernize/`), not part of the project. They are left in
  place and ignored by Git.
- **Manifest:** `PACKAGE_MANIFEST.json` (created 2026-10-31) lists 59 hashes. 52 match. 7 differ:
  `README.md`, `archive/README.md`, `app.py`, `evaluate.py`, `swarm/algorithms.py`, `swarm/checkpoints.py`,
  `swarm/compat.py`. All seven were last modified on 1 or 2 November, after the manifest was written. The original
  test suite passes with them (section 5).
- **Checkpoints:** all 9 primary and 11 archived `.pt` files match their recorded hashes. Three archived pairs are
  byte-identical: `optiona_dagger_round3_best_actor.pt` = `optiona_dagger_pilot_71_best_actor.pt`,
  `optiona_dagger_round3_bootstrap_actor.pt` = `optiona_dagger_bootstrap_mappo_actor.pt`, and
  `optiona_original_bc_actor.pt` = `v8_pursuit_teacher_actor_seed11.pt`. The registry shows this.
- **Safe to load:** the original loader used `torch.load(weights_only=False)`, which can run code from a malicious
  file. All 20 checkpoints also load with PyTorch's restricted unpickler (`weights_only=True`) once plain NumPy
  arrays are allowed, and the results are identical (checkpoint metadata, and a re-run evaluation shard byte for
  byte). So `swarm.evaluation.load_policy` and the studio's tools (`pipeline/safe_load.py`) now use the restricted
  unpickler. Before that, the studio's tools check each file's SHA-256 against the package records, and
  `pipeline/pickle_scan.py` follows the pickle's opcodes, stack and memo without unpickling and refuses any import
  outside tensors, storages, `OrderedDict`, numeric NumPy arrays and `_codecs.encode`. All 20 files pass
  (`python -m pipeline.pickle_scan checkpoints/*.pt archive/checkpoints/*.pt`). Training resume in `train.py` still
  uses the full unpickler for its own `latest.pt` files, which hold optimiser state and were not available to test.
  The public app never loads a checkpoint.
- **Compatibility:** all 9 primary checkpoints pass the project's observation-signature check.
- **No replays existed.** Every replay in the studio was generated for the studio and is labelled "Simulated".
- **No secrets** were found (pattern scan of every text file, values not printed). No e-mail addresses, student
  numbers or institution names. One run configuration records a generic cloud-notebook home directory, and
  `packages.txt` files contain public conda build paths. These are historical records and are left unchanged; the
  studio's data builder strips absolute paths, and a test checks the published data for them.
- **Course wording** ("Part C", rubric and grading remarks) was removed from `README.md`, `docs/EXPERIMENTS.md`
  and `docs/ALGORITHMS.md`. The originals remain in the private archive.

## 2. Which simulator trained which policy

`runs/*/source_manifest.json` records the hash of each source file at training time.

| Runs | `swarm/env.py` at training | Today |
|---|---|---|
| 250k IPPO, MAPPO, MANSAC | `env.py`, configs, map and models identical to today | Same code |
| 12k IPPO, MAPPO, MANSAC ("Option A") | An earlier `env.py`, not kept in the package | Different file |

For the 12k runs only the observation code is confirmed unchanged (same observation signature). Their curriculum
and reward vector also differ, and their logs lack `safety_correction_magnitude`. The studio says so on the
Methodology page and in the README.

## 3. Things in the original that could mislead

- **Baseline settings.** `evaluate.py` evaluates baselines with a default configuration that has no safety filter
  unless `--config` is given, while learned policies use their training configuration. The studio's evaluation runs
  every controller, baselines included, with `configs/main.yaml`'s environment.
- **Tie rule.** `docs/EXPERIMENTS.md` said ties keep the first checkpoint. `train.py` saves on `>=`, so ties keep
  the latest, and the packaged MANSAC "best" file is step 194,560 although step 10,240 scored the same. The doc
  is corrected.
- **Hybrid results.** Two archived evaluations both report 69 of 90 interceptions with different networks. They
  used a scripted pursuit fallback, so they measure the fallback. The studio labels them.
- **MAPPO "best"** was chosen at step 40,960, before the full three-intruder task started at 100,000.
- **Training hardware differed:** IPPO and MAPPO 250k used PyTorch 2.8.0 on a Tesla T4. MANSAC used PyTorch 2.10
  on an NVIDIA L4. Wall-clock times are not comparable.

## 4. Held-out evaluation for the studio

- **Command:** `python -m pipeline.rollouts --workers 6 --episodes 15` in the research image (Docker on a Mac,
  6 worker processes). 144 shards, 720 episodes, 3,803 s, exit code 0. Log: `results/holdout_v2/rollouts.log`
  (local, ignored by Git). Output: `data/studio/evaluation.json` and `data/studio/csv/evaluation.csv.gz`.
- **Design:** 12 controllers × 4 scenarios (`standard`, `fog`, `unseen_spawns`, `evasive`) × seeds 10,000–10,014,
  the same seeds for every controller. Learned policies take their mean action. Every checkpoint is hash-checked
  and pickle-scanned first. Baselines use the same environment settings as the learned policies.
- **Findings** (weighted protection, standard scenario): pursuit 0.86, best learned MAPPO v3 12k 0.34, IPPO v3 12k
  0.27, hover 0.13; the six 250k policies 0.00–0.10; MANSAC v3 12k and random 0.00. Pursuit is higher than every
  learned policy in all four scenarios. `tests_studio/test_data.py::test_written_claims_hold` checks the sentences
  the app states as fixed text.
- **Safety filter:** interventions per episode divided by three defenders × decisions: about 51% for IPPO 250k,
  47–53% for MANSAC 250k, 23% for MAPPO v1, under 10% for the 12k policies and 0.1% for pursuit.
- **Consistency with archived results:** IPPO v3 12k intercepted 24 of 90 (27%) in the archived learned-only
  evaluation (seeds 69,001+); here it intercepts 31% in the standard scenario. MANSAC v3 12k caught none in both.

### Reproduction (`python -m pipeline.reproduce --workers 6`, output `data/studio/reproduction.json`)

| Check | Result |
|---|---|
| Archived test episodes, IPPO v3 12k (8 episodes) | 6 identical in interceptions and score, 2 differ (seeds 69,004 and 69,005) |
| Archived test episodes, MANSAC v3 12k (8 episodes) | 8 identical (all zero interceptions) |
| Safety-intervention counts in those episodes | Equal or within a few counts, except seed 69,005 (113 vs 179) |
| Validation score, MAPPO v1 250k (10 episodes, seeds 20,000+) | 0.1333 recorded, 0.1333 re-run |
| Validation score, IPPO v1 250k (10 episodes) | 0.1606 recorded, 0.1333 re-run |

The IPPO difference was checked with the original `swarm.evaluation.run_episode` as well as the studio's
rollout code: both give 0.1333, so the studio pipeline is not the cause. The recorded score was computed during
training on a Tesla T4 GPU; the re-run used a CPU. In a chaotic flight simulation, floating-point differences
between devices can change an episode's outcome. That is the likely cause but it was not proven, for example by
re-running on a T4. The 12k differences have a second plausible cause: those policies trained and were first
evaluated with an earlier `env.py` that is not in the package.


## 5. Tests

All run on 2026-12-22 against the real data, on commit `90ce7a1` (server tests after the dependency upgrade); the web unit tests, end-to-end tests, container
checks and proxy rehearsal were repeated on the release `d6cb92b`.

| Suite | Command | Result |
|---|---|---|
| Original research tests | `pytest tests` in the research image, read-only mount, no network | 69 passed |
| Server, data, lab and checkpoint-scan tests | `pytest tests_studio` | 99 passed (includes the hash checks, because the weights are present locally) |
| Web unit tests | `npm test` (Vitest) | 37 passed |
| Type check | `tsc -b` | No errors |
| End-to-end, desktop and phone, both themes | Playwright against the release container `guardianswarm:d6cb92bc2e16` | 55 passed |
| Same, against the local preview server | Playwright | 55 passed |
| Dependency audit | `npm audit --omit=dev`; `pip-audit --require-hashes -r requirements-server.lock.txt` | 0 vulnerabilities after the upgrade below |

The end-to-end suite covers: every page in both themes on desktop and a 390 px phone with axe (WCAG 2.2 AA),
no horizontal scrolling, no console errors and no requests outside `/guardianswarm/`; replay playback, the
timeline, jumping to events, chart-to-scene synchronisation, side-by-side comparison, bookmarks, PNG, CSV and
JSON exports, the plan view without WebGL, failed-request recovery, analytics, the model registry (no weight
links) and the lab.

**Dependency fix.** `pip-audit` found published advisories against Starlette 0.50.0, pulled in by FastAPI
0.121.3. Four concern features the app does not use (form parsing, `HTTPEndpoint`, Windows static files); two
concern how `request.url` is rebuilt from the Host header and path, which could apply. FastAPI was upgraded to
0.168.4 (Starlette 1.11.2, uvicorn 0.58.0); all suites above were rerun afterwards.

**Not tested:** real phones and GPUs, a real screen reader (accessibility was checked with axe's rules and keyboard
tests only), and browsers other than Chromium.

## 6. Container and deployment rehearsal

Release image `guardianswarm:d6cb92bc2e16` (`sha256:a6960fc926fc…`), 218 MB, built from a committed tree by
`scripts/verify_docker.sh`. 15 checks passed: size, ready within the start-up time under the production limits, non-root user,
read-only application files, no weights, secrets, PyTorch or simulator in the image, revision reported by the
health endpoint, every asset loaded from `/guardianswarm/`, nothing served outside it, 404 for unknown and
traversal paths, 405 for writes, security headers present and server header absent, recovery after a restart,
Docker health check, and a clean log. Output: [docs/benchmarks/verify-docker.txt](docs/benchmarks/verify-docker.txt).

**Proxy rehearsal** (local only). The shared Caddy configuration, copied read-only from the server earlier and
rendered with the GuardianSwarm route, was run locally with stand-ins for the other two apps:

- `caddy validate` passes;
- `/tracelens/` and `/careeros/` still answer;
- `/guardianswarm` redirects to `/guardianswarm/`, the pages and API answer, and unknown paths are 404;
- the app's CSP reaches the browser and the server header is hidden;
- 400 rapid requests, each with a different forged `X-Forwarded-For`, were still limited (84 served, 316 × 429),
  so the client cannot choose its own rate-limit key;
- a second client and the neighbouring app stayed unaffected.

Output: [docs/benchmarks/proxy-rehearsal.txt](docs/benchmarks/proxy-rehearsal.txt). Nothing was changed on the
server. **Deployment is deferred by the owner.**

**Resources:** see [docs/RESOURCE_REQUIREMENTS.md](docs/RESOURCE_REQUIREMENTS.md). Briefly: 38 MiB idle, 52 MiB
peak at 64 clients, CPU-bound at its 0.5 CPU limit (196–228 requests a second), with load shed by HTTP 503
rather than a crash.

**Security limits that remain:**

- Checkpoints are still pickles. The restricted unpickler, hash checks and opcode scan narrow the risk a great
  deal, but a flaw in PyTorch's unpickler or NumPy could still be exploited by a crafted file, and `train.py`'s
  resume path uses the full unpickler. Use only trusted weights, in the isolated research container. The public
  image contains no PyTorch and cannot load a checkpoint. Converting the weights to `safetensors` would remove
  pickles entirely; it changes the original files, so it awaits the contributors' agreement.
- `style-src` allows `'unsafe-inline'`, so injected styles are not blocked; scripts are limited to `'self'`.
- Rate limiting is in-process, so it resets on restart and is not shared between replicas (there is one).
- `FORWARDED_ALLOW_IPS=*` is safe only while the port stays unpublished behind Caddy.
