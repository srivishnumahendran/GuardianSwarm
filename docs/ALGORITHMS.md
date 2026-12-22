# Learning implementation and sources

IPPO and the default MAPPO use three independently parameterized feedforward actors.
The V8 observation has 86 local features; centralized critics receive all 258 concatenated
values. Default hidden layers are 128/128 with tanh activations. Actions use a
tanh-squashed diagonal Gaussian. The Jacobian correction is included in log probabilities
using a numerically stable softplus expression. Deterministic evaluation uses tanh(mean).
Orthogonal initialization and gradient clipping are used.

## IPPO and MAPPO

IPPO has three local value networks, each using that defender's observation. The default
MAPPO uses three separate value networks taking the 258 concatenated local observations.
Actors remain decentralized at inference. This is an explicit MAPPO-style CTDE
implementation, not a bit-for-bit reproduction of the paper's benchmark code.

## Shared-policy MAPPO

With `shared_policy: true`, the factory selects `SharedMAPPO`: one actor is shared by the
three defenders and a centralized critic emits one value per defender. The V8 seed-11
250k checkpoint uses this architecture. Its config mixes 75% individual reward with 25%
team-mean reward for GAE. This shared-individual variant is distinct from default MAPPO.

## Shared-team MAPPO (Option A, variant `shared_team_v4`)

With `shared_variant: shared_team_v4` the factory selects `SharedTeamMAPPO`: one shared
actor and a single central team critic trained on the team return only, so a defender
cannot be credited for a failure another defender caused. The critic keeps running target
statistics with output-preserving affine rescaling; team GAE continues through an
individual defender's failure, while actor updates are restricted to living agents.

This architecture produced the packaged `mappo_v3` checkpoint. It was warm-started from a
behaviour-cloned teacher produced by the Option A DAgger pipeline, which is not part of
this bundle; the archived teacher weights remain in `archive/checkpoints/`. A fresh run
from `configs/mappo_shared_team_v4.yaml` sets `imitation_coef: 0` and therefore does not
reproduce the archived checkpoint exactly.

PPO collects on-policy rollouts, computes gamma=0.99 / lambda=0.95 GAE, normalizes
advantages per agent, and updates with a clipped policy objective, clipped value loss,
Monte Carlo squashed-policy entropy, and KL early stopping. Default clipping is 0.2,
learning rate 3e-4, five optimization epochs, entropy coefficient 0.01. Bootstrapping and
GAE trace continuation use separate masks: time limits bootstrap but reset the trace;
true terminals and defender failures do not bootstrap.

## MANSAC (project MASAC variant)

MANSAC is this project's name for its off-policy multi-agent SAC-family comparison.
This code implements that described structure; it does not attribute the acronym to a
specific paper. There are three stochastic actors, three centralized twin-Q pairs,
three target twin-Q pairs and a joint replay buffer. Each Q input is 258 observation
values plus 12 joint action values (270 total). Replay stores transitions before
automatic reset.

For agent i, the target is its reward plus discounted minimum target Q evaluated at
joint next-policy actions, minus alpha_i times its own next action log probability.
Other agents' actions are detached when updating actor i. Critic parameters are frozen
during the actor step. The local entropy convention is deliberate: it is not a joint
sum-of-entropies team-value variant. Each agent's temperature is learned with target
entropy -4; initial alpha is 0.2. Target critics use Polyak rate 0.005. Default replay
capacity is 100,000 joint transitions and batch size 256. Warmup uses random actions.
See YAML for updates-per-collection; equal sample budgets do not imply equal compute.

## Verification and remaining work

Tests cover finite log probabilities near saturation, PPO and SAC parameter updates,
separate actor weights, critic input dimensions, checkpoint action equivalence, replay
wraparound/RNG restore and GAE time-limit handling. They establish implementation
properties, not successful convergence or superiority. Inspect losses and held-out
behavior during the SageMaker pilot before committing to a final budget.

## Primary references

- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*: https://arxiv.org/abs/1707.06347
- Yu et al. (2022), *The Surprising Effectiveness of PPO in Cooperative, Multi-Agent Games*: https://arxiv.org/abs/2103.01955
- Haarnoja et al. (2018), *Soft Actor-Critic*: https://arxiv.org/abs/1801.01290
- Tai et al. (2023), *PyFlyt*: https://arxiv.org/abs/2304.01305
- QuadX mode definitions: https://taijunjet.com/PyFlyt/documentation/core/drones/quadx.html
- PettingZoo Parallel API: https://pettingzoo.farama.org/api/parallel/

Distinguish the underlying
algorithms from the project-specific adaptations described above.
