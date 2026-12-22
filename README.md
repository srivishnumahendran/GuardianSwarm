# GuardianSwarm

Multi-agent drone protection in a high-fidelity quadrotor simulator, trained
with three reinforcement-learning algorithms — **IPPO**, **MAPPO** and
**MANSAC** — and presented through an interactive 3D replay application.

Nine pre-trained policies are included: each algorithm provides three training
variants, selectable in the application or evaluable from the command line.

Full technical documentation — environment rules, reward design, every
algorithm, the training and evaluation protocols, and the Option A / Option B
research directions — is available as a website at `docs/index.html`.

## Features

- **Three algorithms, nine trained policies.** IPPO (independent PPO), MAPPO
  (shared policy with individual or team critics) and MANSAC (a
  multi-agent SAC-family implementation) in `checkpoints/`.
- **Interactive 3D replay.** Run any policy in the urban airspace and play the
  episode back with auto-play controls, a frame slider, rotation and zoom,
  plus offline data and animated HTML export.
- **Held-out evaluation pipeline.** `evaluate.py` and `analyze.py` produce
  per-scenario metrics, confidence intervals and paired comparisons against
  rule-based pursuit, random and hover baselines.
- **Reproducible training.** Staged smoke / pilot / main runs with full
  provenance: configuration, source hashes, checkpoints, logs and validation
  curves under `runs/`.

## The policies

| Algorithm | Variant | File | Transitions | Seed | Best validation score |
|---|---|---:|---:|---:|---:|
| IPPO | v1 · independent PPO, curriculum, 250k, best | `ippo_v1_independent_250k_best.pt` | 102,400 | 11 | 0.1606 |
| IPPO | v2 · independent PPO, curriculum, 250k, final | `ippo_v2_independent_250k_final.pt` | 250,000 | 11 | 0.1606 |
| IPPO | v3 · DAgger warm start, 12k | `ippo_v3_dagger_warmstart_12k_best.pt` | 6,144 | 11 | 0.2300 |
| MAPPO | v1 · shared actor, individual critics, 250k, best | `mappo_v1_shared_individual_250k_best.pt` | 40,960 | 11 | 0.1333 |
| MAPPO | v2 · shared actor, individual critics, 250k, final | `mappo_v2_shared_individual_250k_final.pt` | 250,000 | 11 | 0.1333 |
| MAPPO | v3 · shared actor, team critic, 12k | `mappo_v3_shared_team_v4_dagger_12k_best.pt` | 3,072 | 81 | 0.1923 |
| MANSAC | v1 · independent actors, twin Q, curriculum, 250k, best | `mansac_v1_independent_250k_best.pt` | 194,560 | 11 | 0.0429 |
| MANSAC | v2 · independent actors, twin Q, curriculum, 250k, final | `mansac_v2_independent_250k_final.pt` | 250,000 | 11 | 0.0429 |
| MANSAC | v3 · DAgger warm start, 12k | `mansac_v3_dagger_warmstart_12k_best.pt` | 12,288 | 11 | 0.0000 |

The three variants per algorithm cover one learning run from two perspectives
plus a shorter alternative recipe:

- **v1** — validation-selected checkpoint of the completed 250k run.
- **v2** — final training-step checkpoint of the same 250k run.
- **v3** — a 12k-transition Option A warm-start or fine-tune variant, trained
  in the Option A environment.

The validation score is the weighted-protection metric evaluated on the
validation environment (seeds 20,000+) and is the criterion used to select
checkpoints during training. Exact settings for every run are recorded in
`runs/<...>/config.json`.

## Quick start

The dependency set targets Linux x86-64 with Python 3.10–3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -r requirements.txt
python scripts/preflight.py
```

PyTorch is installed separately because its wheel depends on the OS and CUDA
version. On SageMaker, `bash scripts/setup_sagemaker.sh` reuses the image's
PyTorch. `pybullet==3.2.7` does not build against the current Apple SDK, so
the simulator cannot be installed on macOS from this repository.

## Run the application

```bash
bash run_gui.sh
```

Open <http://localhost:8501>. The sidebar lists the nine policies grouped by
algorithm plus three baselines (rule-based pursuit, random actions, hover).
Choose a scenario and an episode seed in the held-out test range
10,000–19,999 and run the simulation. The replay tab reports interception,
breach, unresolved and collision metrics together with weighted protection,
and supports auto-play, manual scrubbing, rotation and zoom, an animated
offline export and full JSON replay data.

## Evaluation

Each policy is evaluated in the environment it was trained in; omit
`--config` for that behaviour, or pass one to force a single shared
environment against all checkpoints.

```bash
python evaluate.py \
  --checkpoints checkpoints/*.pt \
  --episodes 100 \
  --seed-start 10000 \
  --out results/holdout

python analyze.py \
  --input results/holdout/episodes.csv \
  --runs runs/main/ippo/seed_11 runs/main/mappo/seed_11 runs/main/mansac/seed_11 \
  --out results/analysis
```

Evaluation output folders are never overwritten; choose a new `--out` each
time. `analyze.py` computes intervals over training seeds, and paired effect
sizes between algorithms at matched training budgets and episode seeds.

## Training

```bash
python -m pytest -q
python scripts/run_experiments.py --stage smoke
python scripts/run_experiments.py --stage pilot
python scripts/run_experiments.py --stage main --seeds 11 22 33
```

`configs/main.yaml` is the recipe behind the 250k policies;
`configs/mappo_shared_team_v4.yaml` is the shared-team MAPPO recipe. New runs
are written under `runs/<stage>/<algorithm>/seed_<n>` with full provenance.

## Project layout

| Path | Role |
|---|---|
| `app.py` | Interactive replay and evaluation application. |
| `run_gui.sh` | Application launcher. |
| `swarm/` | Library: environment, models, algorithms, evaluation, compatibility checks. |
| `checkpoints/` | The nine pre-trained policies plus `INDEX.json` with hashes. |
| `runs/` | Training metadata for the runs behind those policies. |
| `configs/` | Training and evaluation presets. |
| `train.py`, `evaluate.py`, `analyze.py` | Command-line training, evaluation and analysis. |
| `scripts/` | Experiment orchestration, preflight check, SageMaker setup. |
| `tests/` | Unit tests, including a load-and-verify test for all nine policies. |
| `docs/` | Technical documentation website (`docs/index.html`), algorithm notes, environment specification, experiment protocol, SageMaker guide. |
| `archive/` | Superseded checkpoints and optional evaluation files. |

## Compatibility and provenance

`swarm/compat.py` verifies that a checkpoint can still be evaluated against
the current source. It checks the observation builder and action spaces
(the `observation_signature` stored in each checkpoint) and the architecture
files `swarm/config.py`, `swarm/map_config.py` and `swarm/models.py`, then
loads the policy weights strictly. Other training-time code is not part of a
frozen policy and does not block evaluation. `checkpoints/INDEX.json` records
the SHA-256 and origin of every shipped policy.