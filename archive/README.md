# Archive

Superseded artefacts kept for provenance. They are not loaded by the
application or by `evaluate.py`.

## `checkpoints/`

Every file here is a checkpoint that was **not** selected as one of the nine
primary policies, renamed so the algorithm, recipe and training step are
visible from the filename.

| File | What it is |
|---|---|
| `optiona_mappo_v4_12k_seed81_final_12288.pt` | Option A shared-team MAPPO, last training step (the primary set keeps its validation-selected step instead) |
| `optiona_mappo_v4_12k_seed81_snapshot_6144.pt` | Option A shared-team MAPPO, step-6144 snapshot |
| `optiona_dagger_bootstrap_mappo_actor.pt` | Option A DAgger bootstrap actor used to warm-start MAPPO |
| `optiona_dagger_round3_bootstrap_actor.pt` | Option A DAgger round-3 bootstrap actor |
| `optiona_dagger_round3_best_actor.pt` | Option A DAgger round-3 selected actor (identical bytes to `optiona_dagger_pilot_71_best_actor.pt`) |
| `optiona_dagger_pilot_71_best_actor.pt` | Option A DAgger pilot-71 selected actor |
| `optiona_original_bc_actor.pt` | Behaviour-cloned actor before DAgger (identical bytes to `v8_pursuit_teacher_actor_seed11.pt`) |
| `v8_pursuit_teacher_actor_seed11.pt` | Rule-based pursuit teacher actor used to seed behaviour cloning |
| `hierarchical_discrete_mappo_pilot_8192_seed41.pt` | Hierarchical discrete-action MAPPO pilot |
| `hierarchical_discrete_mappo_coordination_8192_seed51.pt` | Hierarchical discrete-action MAPPO coordination pilot |
| `hybrid_v8_mappo_250k_final.pt` | Copy of the V8 MAPPO final checkpoint kept with the Option B hybrid evaluator |

The actor-only files (`*_actor.pt`) are plain actor state dictionaries without
a schema version, so `swarm.evaluation.load_policy` cannot open them.

## `evaluations/`

Team-evaluation JSON files produced by the Option B hybrid evaluator, which
picks a scripted pursuit fallback instead of the learned policy. Their capture
rates therefore combine the policy with the fallback. Re-run the primary
policies with `evaluate.py` for pure policy metrics.