# Environment specification

The coordinate frame is world X/Y/Z in metres. X and Y are bounded by ±80 m, altitude
by 0.5–50 m. The uploaded five POI positions, dimensions, colors, twelve buildings and
six road corridors are retained in `swarm/map_config.py`. Building boxes are collidable;
roads, windows, roof trims, target beacons and enlarged drone symbols are visual only.
The real Crazyflie model and physics come from PyFlyt. Enlarged symbols aid visibility
on a city-scale view and are not physical size claims.

Three defender agents act simultaneously. Intruders are scripted environment dynamics
and never appear as trainable agent keys. Dead defenders keep fixed slots containing
zero observations/actions until the team episode ends. Their losses are masked. This
avoids dynamically changing neural-network input/output dimensions.

## Controls and time

Each action `[ax, ay, ayaw, az]` must be finite and within [-1,1]. It maps to PyFlyt
QuadX **mode 6**, world velocities `[8ax, 8ay, 1.2ayaw, 3az]` (m/s and rad/s).
Horizontal limits are per axis. Intruders use a 5 m/s horizontal speed magnitude.
Physics runs at 240 Hz and flight control at 120 Hz. Each decision advances six control
cycles = 12 physics ticks = 0.05 s. At 700 decisions, the limit is 35 simulated seconds
and 8,400 physics ticks. Wall-clock duration is a separate measurement.

The implementation queries world positions/velocities directly from Bullet, rather
than accidentally interpreting body-frame velocities as world coordinates.

## Observation layout (zero-based half-open slices)

| Slice | Count | Meaning |
|---|---:|---|
| 0:3 | 3 | Own position / [80,80,50] |
| 3:6 | 3 | Own world velocity / [8,8,3] |
| 6:41 | 35 | Five other drones, seven values each: relative position, relative velocity, visibility flag |
| 41:61 | 20 | Five public assets: relative XYZ and randomized value / 5 |
| 61:66 | 5 | Weather one-hot: clear, windy, gusty, rain, fog |
| 66:69 | 3 | Current wind vector / 7.5 |
| 69:70 | 1 | Elapsed fraction of time limit |
| 70:73 | 3 | Defender identity one-hot |
| 73:85 | 12 | Three nearest obstacle surfaces: relative nearest-point XYZ / `REL_SCALE`, plus signed distance / 20 m |
| 85:86 | 1 | Alive flag |

Other drones are ordered intruder 0/1/2 then defenders excluding self. Relative positions
are divided by [160,160,50], relative velocities by [16,16,6]. All final values are clipped
to [-1,1]. Invisible or inactive entities have seven zero values. Actors never receive
intruders' target IDs. Central critics receive the concatenated 258 local values, not
the simulator's hidden target state. The V8 layout is the 74-value base layout plus the
12 nearest-obstacle features, followed by the alive flag.

Observation range is 65 m in clear/windy conditions, 58.5 m gusty, 48.75 m rain and
32.5 m fog. Occlusion by buildings is not implemented. Wind follows a seeded direction
with a sinusoidal gust term. Rain/fog are sensor-range abstractions, not fluid optics.

## Initialization and intruders

All drones start safely above the buildings (32–34 m) instead of flying through the
urban obstacles during an unavoidable takeoff. XY jitter is sampled per episode.
Training intruders start on the south edge. The unseen-start scenario uses east, west
or north edges. Asset values are integers 1–5; intruder target IDs are independently
sampled. Physics and scenario RNGs are seeded separately. Intruders cruise at 34 m,
descend over their target roof, and taper speed near the target.

`direct` moves toward the sampled asset. `weave` adds sinusoidal lateral motion.
`switch` changes each target once after 5+i simulated seconds. `evasive` adds local
avoidance when a defender is within 15 m. These held-out scripted behaviors are stress
tests; no adversarial intruder learning is claimed.

## Rewards and outcome rules

For each living defender, per decision:

- Time cost: -0.002.
- Effort cost: -0.002 × mean squared normalized action.
- Shaping: 0.03 × clipped decrease in nearest active-intruder distance (clip ±2 m).
- Team interception: +5 × current target value / 5 to every defender.
- Team breach: -5 × current target value / 5 to every defender.
- Individual flight failure: -3 to that defender.
- All defenders lost: an additional -3 to each defender.

The shaping is a practical progress heuristic, not a guaranteed policy-invariant
potential-based shaping theorem. The same active-intruder set is used before and after
each step to avoid a reward jump when an intruder disappears.

Capture is an abstract 3 m proximity event. Breach occurs within 4 m of the current
roof target. Swept linear distances between decision endpoints reduce missed crossings.
Capture takes precedence if capture and breach occur in the same interval. Curved
within-interval motion is approximated. Physical contact is collected at control cycles.
Building/ground/drone contacts retire affected live drones. Boundary violations retire
the offending drone. Intruder crashes are **failures, never interceptions**. Resolved
drones are removed from collision processing and parked outside the map.

Episodes terminate when all intruders resolve or all defenders fail. The maximum time
is a truncation, unless true termination also occurs. PPO and SAC bootstrap at time
limits using the final observation, but not at true termination or agent failure.

## Metrics

Interception, breach, failure and unresolved rates divide by initial active intruders;
they sum to one. `all_intercepted` is a stricter episode-level success measure.
`weighted_protection_score` divides captured target value by all target value, counting
failed and unresolved intruders in the denominator. For target switching, use values
at resolution and the current value for unresolved intruders; save initial value separately.

`asset_protection_rate` is the fraction of five unique assets not breached. The weighted
asset variant uses their values. These can look good when intruders crash or time out,
so always show the four intruder outcomes beside them. No-breach alone is insufficient.

Mean interception time is conditional on successful interceptions; no successes produce
null, not a misleading zero. Collisions count contact pairs, not persistent contact ticks.
Control effort is an integrated normalized-action proxy, not measured battery joules.
Path length sums living defender movement. Coordination efficiency is one minus the
fraction of eligible steps with duplicate nearest-intruder assignments when alternatives
exist. This is only a proxy; it does not establish that drones learned communication.
