# Experiment protocol

Research question: under limited observations, does centralized training improve
cooperative interception and protection relative to independent learning, and how does
an off-policy SAC-family method compare under the same interaction budget?

## Staged run plan

| Stage | Algorithms | Seeds | Budget per run | Purpose |
|---|---|---|---:|---|
| Smoke | IPPO, MAPPO, MANSAC | 11 | 256 | Runtime, updates, checkpoints, evaluation |
| Pilot | Same | 11 | 10,000 | Diagnose learnability, throughput, flight failures |
| Main | Same | 11, 22, 33 | initially 250,000 | Fair comparison with training-seed variation |
| Test | Frozen validation-selected policies + baselines | shared test episodes | 100 episodes/scenario | Held-out performance and robustness |

Compare identical environment version, reward, architecture width, observation/action
spaces and environment-transition budget. A joint environment transition contains
three agent actions; do not multiply it by three when reporting training steps.
PPO epochs are optimizer passes through a rollout, not environment episodes. Log wall
time and update counts because sample efficiency and compute efficiency differ.

Validation uses seeds 20,000 onward. Evaluation uses 10,000–19,999. Training seeds
map to disjoint large integer blocks per training seed and worker. Scenarios share
episode seeds across methods. Changing a scenario changes the task; do not pool scenario
means into a single unqualified score. Checkpoint selection is maximum validation
weighted protection; ties keep the latest checkpoint (`train.py` saves on `>=`). If every validation score is
zero, the early best checkpoint is not evidence of learning: inspect curves and tune
using validation before freezing the experiment.

Run the main suite only after reviewing pilot behavior. If necessary, tune learning
rate, entropy, sample budget or shaping using a separately documented pilot grid with
equal tuning effort. Do not tune on the final test suite. Keep all unsuccessful runs
and report exclusions with reasons. Do not tune the reward to reproduce earlier numbers.

## Test suite

`standard` uses the trained random-weather distribution. `fog` and `gusty` are conditional
weather slices: these weather types were seen during training, so they are not unseen
domain tests. `unseen_spawns` uses east/west/north rather than south starts. `weave`,
`target_switch` and `evasive` are held-out scripted behaviors. `one_intruder` is optional.
Three baselines are available: random actions, hover, and local-observation pure pursuit
with a public-asset patrol fallback. Pursuit is neither RL nor an omniscient policy.

The main comparison must show capture, breach, unresolved and intruder-failure rates
together. Also show weighted protection, all-intercepted success, collision/failure counts,
conditional interception time, episode return and path/effort proxies. Inspect individual
episodes to explain failures; plot averages cannot establish coordination on their own.

## Useful optional ablations

Use new config files and new run directories, same seeds and budgets:

1. `full_observation: true` versus range-limited sensing (requires retraining).
2. `shaping_scale: 0.0` versus shaped reward (requires retraining).
3. Clear-only weather versus randomized-weather training (requires retraining).

For each ablation, evaluate with a matching `--config` and separate output folder.
Do not put ablations in the primary comparison CSV. Save the full config with every run.

## Evidence to retain

Each run stores config/runtime JSON, package versions, source SHA256 manifest,
episodes/updates/validation JSONL, latest resumable checkpoint and best validation
checkpoint. Evaluation stores episode CSV, checkpoint SHA256, exact scenario seeds and
replays. Analysis emits tables, learning curves and paired differences across matched
training seeds and test episodes. RL intervals use training-seed means rather than
treating hundreds of test episodes as independent training replicates.

Three seeds give only a modest estimate of training variability. Report per-seed values
and interval limitations. Baseline intervals use variation across test episodes and are
not the same uncertainty quantity. Missing interception times remain missing. Example
replays use the first predetermined test seed, not the most impressive episode.

## Completion criteria

- All local and SageMaker smoke checks pass, including GPU forward/update checks if used.
- Learning runs finish with finite losses and preserved evidence.
- Policies are compared against pursuit and naive baselines on matched seeds.
- No unsupported claims of superiority, intent prediction or generalization.
- At least one successful and one failure/limitation case are explained from actual runs.
- Final results, source version, setup and limitations are documented.
- Demo can load a real trained checkpoint and show its measured behavior.
