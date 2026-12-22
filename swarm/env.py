"""GuardianSwarm v2: defender-only PettingZoo ParallelEnv backed by PyFlyt.

All interception is an abstract proximity event. No weapons or hardware control.
The actor API never exposes hidden intruder targets or the simulator's full state.
"""
from dataclasses import asdict
import math
import numpy as np
from gymnasium.spaces import Box
from pettingzoo import ParallelEnv
from .config import EnvConfig, OBS_DIM
from .prediction import predicted_progress
from .safety import safe_action
from .map_config import building_specification, poi_specification, road_specification

WEATHER = {
    "clear": (0.0, 0.0, 1.0), "windy": (4.0, 0.6, 1.0),
    "gusty": (5.0, 2.5, 0.9), "rain": (3.0, 1.0, 0.75),
    "fog": (1.0, 0.25, 0.5),
}
POS_SCALE = np.array([80., 80., 50.])
REL_SCALE = np.array([160., 160., 50.])
VEL_SCALE = np.array([8., 8., 3.])


def swept_distance(a0, a1, b0, b1):
    """Closest approach along relative linear motion within a control interval."""
    r, d = a0 - b0, (a1 - a0) - (b1 - b0)
    t = np.clip(-np.dot(r, d) / max(np.dot(d, d), 1e-12), 0., 1.)
    return float(np.linalg.norm(r + t * d))


class GuardianSwarmEnv(ParallelEnv):
    metadata = {"name": "guardian_swarm_v2", "render_modes": ["rgb_array", "human"], "render_fps": 20, "is_parallelizable": True}

    def __init__(self, config=None, render_mode=None):
        self.cfg = config if isinstance(config, EnvConfig) else EnvConfig(**(config or {}))
        if render_mode not in (None, "rgb_array", "human"):
            raise ValueError("render_mode must be None, rgb_array or human")
        self.render_mode = render_mode
        self.possible_agents = [f"defender_{i}" for i in range(3)]
        self.agents = []
        self.observation_spaces = {a: Box(-1., 1., (OBS_DIM,), np.float32) for a in self.possible_agents}
        self.action_spaces = {a: Box(-1., 1., (4,), np.float32) for a in self.possible_agents}
        self.state_space = Box(-1., 1., (3 * OBS_DIM,), np.float32)
        self.aviary = None
        self.rng = np.random.default_rng()
        self.dt = self.cfg.control_repeat / 120.
        self.poi_specs = poi_specification()
        self.poi_positions = np.array([[*s["xy"], s["size"][2] + 5.] for s in self.poi_specs])
        obstacle_specs = self.poi_specs + building_specification()
        self._obstacle_centers = np.asarray(
            [[*s["xy"], s["size"][2] / 2] for s in obstacle_specs], dtype=float)
        self._obstacle_half_sizes = np.asarray(
            [np.asarray(s["size"], dtype=float) / 2 for s in obstacle_specs])

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def _box(self, xy, size, color, collision=True, z=None):
        import pybullet as p
        half = np.asarray(size) / 2
        c = self.aviary.createCollisionShape(p.GEOM_BOX, halfExtents=half) if collision else -1
        v = self.aviary.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color)
        return self.aviary.createMultiBody(baseMass=0, baseCollisionShapeIndex=c,
            baseVisualShapeIndex=v, basePosition=[*xy, size[2]/2 if z is None else z])

    def _build_map(self):
        import pybullet as p
        self.aviary.changeVisualShape(self.aviary.planeId,-1,textureUniqueId=-1,rgbaColor=(.90,.93,.94,1))
        # Cover Bullet's checkerboard with a clean ground surface (visual only).
        self._box((0,0),(166,166,.01),(.76,.81,.77,1),False,.006)
        for road in road_specification():
            self._box(road["xy"], road["size"], road["colour"], False)
            if self.cfg.detailed_visuals or self.render_mode:
                x,y=road["xy"];w,d,_=road["size"]
                for along in np.arange(-max(w,d)/2+4,max(w,d)/2-2,9):
                    xy=(x,y+along) if d>w else (x+along,y)
                    size=(.25,4,.015) if d>w else (4,.25,.015)
                    self._box(xy,size,(.9,.86,.65,1),False,.06)
        self.building_ids = []
        for spec in self.poi_specs + building_specification():
            self.building_ids.append(self._box(spec["xy"], spec["size"], spec["colour"]))
            if self.cfg.detailed_visuals or self.render_mode:
                x, y = spec["xy"]; w, d, h = spec["size"]
                # Roof trim and facade windows are visual only; physics is unchanged.
                self._box((x,y), (w+.4,d+.4,.5), (.12,.19,.27,1), False, h+.25)
                for z in np.arange(3., h-1., 4.):
                    for dx in np.arange(-w/2+2., w/2-1., 4.):
                        self._box((x+dx,y-d/2-.03), (1.4,.08,1.7), (.55,.79,.88,1), False, z)
            if spec["poi"]:
                idx = [s["name"] for s in self.poi_specs].index(spec["name"])
                v = self.aviary.createVisualShape(p.GEOM_SPHERE, radius=1.4, rgbaColor=spec["colour"])
                self.aviary.createMultiBody(baseMass=0, baseVisualShapeIndex=v,
                    basePosition=self.poi_positions[idx], baseCollisionShapeIndex=-1)
        for i, drone in enumerate(self.aviary.drones):
            color = (.93,.30,.23,1) if i < 3 else (.1,.64,.94,1)
            for link in range(-1, self.aviary.getNumJoints(drone.Id)):
                self.aviary.changeVisualShape(drone.Id, link, rgbaColor=color)
            # Visible team marker; excludes contacts and does not affect dynamics.
            v = self.aviary.createVisualShape(p.GEOM_BOX, halfExtents=[.55,.35,.2], rgbaColor=color)
            rotor = self.aviary.createVisualShape(p.GEOM_CYLINDER, radius=.58, length=.08, rgbaColor=(.13,.18,.23,1))
            arm = self.aviary.createVisualShape(p.GEOM_BOX, halfExtents=[1.65,.1,.08], rgbaColor=color)
            quat1=p.getQuaternionFromEuler([0,0,np.pi/4]);quat2=p.getQuaternionFromEuler([0,0,-np.pi/4])
            self.markers.append(self.aviary.createMultiBody(baseMass=0,baseVisualShapeIndex=v,baseCollisionShapeIndex=-1,
                linkMasses=[0]*6,linkCollisionShapeIndices=[-1]*6,linkVisualShapeIndices=[rotor]*4+[arm]*2,
                linkPositions=[[1.2,1.2,0],[-1.2,1.2,0],[-1.2,-1.2,0],[1.2,-1.2,0],[0,0,0],[0,0,0]],
                linkOrientations=[[0,0,0,1]]*4+[quat1,quat2],linkInertialFramePositions=[[0,0,0]]*6,
                linkInertialFrameOrientations=[[0,0,0,1]]*6,linkParentIndices=[0]*6,linkJointTypes=[p.JOINT_FIXED]*6,linkJointAxis=[[0,0,1]]*6))
        self.aviary.register_all_new_bodies()
        if self.render_mode == "human":
            self.aviary.resetDebugVisualizerCamera(155, 40, -52, [0,0,8])

    def reset(self, seed=None, options=None):
        from PyFlyt.core import Aviary
        self.close()
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            for i, a in enumerate(self.possible_agents):
                self.action_spaces[a].seed(seed + i)
        self.episode_seed = seed
        self.step_count = 0
        self.agents = self.possible_agents.copy()
        self.alive = np.ones(6, dtype=bool)
        self.alive[self.cfg.num_attackers:3] = False
        self.status = ["active" if i < self.cfg.num_attackers else "inactive" for i in range(3)]
        self.weather = str(self.rng.choice(list(WEATHER))) if self.cfg.weather == "random" else self.cfg.weather
        base, gust, self.sensor_multiplier = WEATHER[self.weather]
        angle, phase = self.rng.uniform(0, 2*np.pi, 2)
        self.wind_dir = np.array([math.cos(angle), math.sin(angle), 0.])
        self.wind_base, self.wind_gust, self.wind_phase = base, gust, phase
        self.poi_values = self.rng.integers(1, 6, 5).astype(float)
        self.targets = self.rng.integers(0, 5, 3)
        self.initial_targets = self.targets.copy()
        self.switch_done = np.zeros(3, dtype=bool)
        self.phases = self.rng.uniform(0, 2*np.pi, 3)
        start = np.array([[-20,-68,32],[0,-68,34],[20,-68,32],[-26,-5,32],[0,0,34],[26,-5,32]], dtype=float)
        start[:,:2] += self.rng.uniform(-self.cfg.spawn_jitter, self.cfg.spawn_jitter, (6,2))
        if self.cfg.spawn_mode == "perimeter":
            for i in range(3):
                # East/west/north starts are excluded from south-only training.
                side = int(self.rng.integers(0,3)); c = self.rng.uniform(-60,60)
                start[i,:2] = ((-72,c),(72,c),(c,72))[side]
        # Separate streams: physics randomness cannot perturb the scenario RNG.
        physics_rng = np.random.default_rng(int(self.rng.integers(0, 2**31)))
        self.aviary = Aviary(start_pos=start, start_orn=np.zeros((6,3)),
            drone_type="quadx", drone_options={"control_hz":120,"use_camera":False},
            render=self.render_mode == "human", physics_hz=240, np_random=physics_rng)
        self.aviary.set_mode(6)
        self.markers = []
        self._build_map()
        def wind_field(time, positions):
            wind = self.wind_dir * (base + gust * math.sin(.7*time + phase))
            return np.broadcast_to(wind, np.asarray(positions).shape).copy()
        self.aviary.register_wind_field_function(wind_field)
        self.interception_times = []
        self.events = []
        self.breached_assets = set()
        self.metrics = dict(interceptions=0, breaches=0, intruder_failures=0,
            defender_failures=0, collisions=0, boundary_violations=0,
            defender_ceiling_failures=0, defender_horizontal_boundary_failures=0,
            defender_ground_failures=0, defender_collision_failures=0,
            unresolved_loss_penalty=0., safety_interventions=0, safety_correction_magnitude=0.,
            total_control_effort=0., path_length=0., duplicate_pursuit_steps=0,
            assignment_steps=0, protected_target_value=0., resolved_target_value=0.,
            initial_target_value=float(sum(self.poi_values[self.targets[:self.cfg.num_attackers]])))
        self.positions, self.velocities = self._physics_state()
        self.last_positions = self.positions.copy()
        self.initial_positions = self.positions.copy()
        for i in range(self.cfg.num_attackers, 3):
            self._park(i)
        return self._observations(), self._infos()

    def _physics_state(self):
        positions, velocities = [], []
        for drone in self.aviary.drones:
            positions.append(self.aviary.getBasePositionAndOrientation(drone.Id)[0])
            velocities.append(self.aviary.getBaseVelocity(drone.Id)[0])
        p, v = np.asarray(positions), np.asarray(velocities)
        if not np.isfinite(p).all() or not np.isfinite(v).all():
            raise FloatingPointError("Non-finite physics state; stop this run and inspect its config.")
        return p, v

    def _park(self, i):
        self.alive[i] = False
        body = self.aviary.drones[i].Id
        for link in range(-1, self.aviary.getNumJoints(body)):
            self.aviary.setCollisionFilterGroupMask(body, link, 0, 0)
        self.aviary.changeDynamics(body, -1, mass=0)
        self.aviary.resetBasePositionAndOrientation(body, [1000.+i*10,0,100], [0,0,0,1])
        self.aviary.resetBaseVelocity(body, [0,0,0], [0,0,0])

    def _wind(self):
        return self.wind_dir * (self.wind_base + self.wind_gust * math.sin(.7*self.step_count*self.dt + self.wind_phase))


    def _nearby_obstacles(self, position):
        """Three nearest public collision surfaces."""
        p = np.asarray(position, dtype=float)

        lower = (
            self._obstacle_centers
            - self._obstacle_half_sizes
        )
        upper = (
            self._obstacle_centers
            + self._obstacle_half_sizes
        )

        nearest_points = np.clip(
            p[None, :], lower, upper
        )
        vectors = nearest_points - p[None, :]
        distances = np.linalg.norm(vectors, axis=1)

        inside = np.all(
            (p[None, :] >= lower)
            & (p[None, :] <= upper),
            axis=1
        )

        order = np.argsort(
            distances, kind="stable"
        )[:3]

        result = []

        for index in order:
            direction = vectors[index].copy()
            signed_distance = float(distances[index])

            if inside[index]:
                low_margin = p - lower[index]
                high_margin = upper[index] - p
                margins = np.minimum(
                    low_margin, high_margin
                )

                axis = int(np.argmin(margins))

                face = (
                    lower[index, axis]
                    if low_margin[axis] <= high_margin[axis]
                    else upper[index, axis]
                )

                direction[axis] = face - p[axis]
                signed_distance = -float(
                    margins[axis]
                )

            result.extend(
                np.clip(
                    direction / REL_SCALE,
                    -1., 1.
                ).tolist()
            )

            result.append(
                float(np.clip(
                    signed_distance / 20.,
                    -1., 1.
                ))
            )

        return result

    def _observations(self):
        result = {}
        for j, agent in enumerate(self.possible_agents):
            i = j+3
            if not self.alive[i]:
                result[agent] = np.zeros(OBS_DIM, dtype=np.float32)
                continue
            p, v = self.positions[i], self.velocities[i]
            obs = [*(p/POS_SCALE), *(v/VEL_SCALE)]
            for k in range(6):
                if k == i: continue
                relative = self.positions[k] - p
                visible = self.alive[k] and (self.cfg.full_observation or np.linalg.norm(relative) <= self.cfg.detection_range*self.sensor_multiplier)
                obs.extend([*(relative/REL_SCALE), *((self.velocities[k]-v)/(2*VEL_SCALE)), 1.] if visible else [0.]*7)
            for k, poi in enumerate(self.poi_positions):
                obs.extend([*((poi-p)/REL_SCALE), self.poi_values[k]/5.])
            obs.extend([float(self.weather == w) for w in WEATHER])
            obs.extend(self._wind()/7.5)
            obs.append(self.step_count/self.cfg.max_steps)
            obs.extend(np.eye(3)[j])
            obs.extend(self._nearby_obstacles(p))
            obs.append(1.)
            value = np.clip(np.asarray(obs, dtype=np.float32), -1., 1.)
            if value.shape != (OBS_DIM,) or not np.isfinite(value).all():
                raise AssertionError("Invalid observation")
            result[agent] = value
        return result

    def state(self):
        """Centralized training input: joint local observations, no hidden goals."""
        obs = self._observations()
        return np.concatenate([obs[a] for a in self.possible_agents])

    def _intruder_action(self, i):
        p = self.positions[i]
        if self.cfg.behavior == "switch" and not self.switch_done[i] and self.step_count*self.dt >= 5.+i:
            self.targets[i] = (self.targets[i]+1+int(self.rng.integers(0,4)))%5
            self.switch_done[i] = True
            self.events.append({"step": self.step_count, "event":"target_switch", "intruder":i})
        target = self.poi_positions[self.targets[i]]
        delta = target[:2]-p[:2]; dist = np.linalg.norm(delta)
        direction = delta/max(dist,1e-6)
        if self.cfg.behavior in ("weave", "evasive") and dist > 15:
            direction = direction + .45*np.sin(self.step_count*self.dt*1.4+self.phases[i])*np.array([-direction[1], direction[0]])
        if self.cfg.behavior == "evasive":
            live = np.flatnonzero(self.alive[3:])+3
            if len(live):
                k = live[np.argmin(np.linalg.norm(self.positions[live]-p,axis=1))]
                away = p[:2]-self.positions[k,:2]; d = np.linalg.norm(away)
                if d < 15: direction += .6*away/max(d,1.)
        direction /= max(np.linalg.norm(direction),1e-6)
        # Descend only above the target roof. Horizontal speed tapers near target.
        altitude = 34. if dist > 7. else target[2]
        speed = min(self.cfg.attacker_speed, dist*1.2)
        return np.array([*(direction*speed), 0., np.clip((altitude-p[2])*1.2,-3.,3.)])

    def step(self, actions):
        if not self.agents: return {}, {}, {}, {}, {}
        if set(actions) != set(self.agents):
            raise ValueError(f"Expected actions for {self.agents}; got {list(actions)}")
        normalized = []
        for a in self.possible_agents:
            v = np.asarray(actions[a], dtype=float)
            if v.shape != (4,) or not np.isfinite(v).all():
                raise ValueError(f"Action for {a} must contain four finite values")
            if np.any(np.abs(v)>1.00001):
                raise ValueError("Actions must lie in [-1,1]")
            normalized.append(np.clip(v,-1.,1.))
        normalized = np.stack(normalized)
        correction_cost = np.zeros(3, dtype=float)

        if self.cfg.safety_filter:
            for j in range(3):
                i = j + 3
                if self.alive[i]:
                    adjusted = safe_action(
                        normalized[j],
                        self.positions[i],
                        self.velocities[i],
                        self.cfg.defender_speed,
                        self.cfg.vertical_speed,
                    )
                    magnitude = float(
                        np.linalg.norm(
                            adjusted - normalized[j]
                        )
                    )

                    if magnitude > 1e-6:
                        self.metrics["safety_interventions"] += 1
                        self.metrics[
                            "safety_correction_magnitude"
                        ] += magnitude

                        correction_cost[j] = (
                            0.012 * magnitude
                        )

                    normalized[j] = adjusted
        before = self.positions.copy()
        alive_before = self.alive.copy()
        active = np.flatnonzero(self.alive[:3])
        setpoints = np.zeros((6,4))
        for i in active: setpoints[i] = self._intruder_action(i)
        for j in range(3):
            if self.alive[j+3]:
                setpoints[j+3] = normalized[j]*[self.cfg.defender_speed,self.cfg.defender_speed,1.2,self.cfg.vertical_speed]
        self.aviary.set_all_setpoints(setpoints)
        contacts = set()
        for _ in range(self.cfg.control_repeat):
            self.aviary.step()
            # Count each contact pair once per episode because drones retire on contact.
            ids = {d.Id:i for i,d in enumerate(self.aviary.drones) if self.alive[i]}
            for contact in self.aviary.getContactPoints():
                a, b = contact[1:3]
                if a in ids or b in ids: contacts.add(tuple(sorted((a,b))))
        self.positions, self.velocities = self._physics_state()
        self.step_count += 1
        rewards = -correction_cost.copy()
        for j in range(3):
            if not alive_before[j+3]: continue
            effort = float(np.mean(normalized[j]**2))
            rewards[j] -= .002 + .002*effort
            self.metrics["total_control_effort"] += effort*self.dt
            self.metrics["path_length"] += float(np.linalg.norm(self.positions[j+3]-before[j+3]))
            visible_active = (
                np.asarray([
                    int(i) for i in active
                    if np.linalg.norm(
                        before[i] - before[j + 3]
                    ) <= (
                        self.cfg.detection_range
                        * self.sensor_multiplier
                    )
                ], dtype=int)
                if self.cfg.reward_version == "v4"
                else active
            )

            if len(visible_active):
                if self.cfg.reward_version in ("v2", "v3", "v4"):
                    # Credit movement made by the defender, rather
                    # than approach caused by the intruder alone.
                    d0 = np.min(np.linalg.norm(
                        self.positions[visible_active] - before[j + 3], axis=1))
                else:
                    # Preserve the original reward behaviour.
                    d0 = np.min(np.linalg.norm(
                        before[visible_active] - before[j + 3], axis=1))

                d1 = np.min(np.linalg.norm(
                    self.positions[visible_active] - self.positions[j + 3], axis=1))
                rewards[j] += self.cfg.shaping_scale * np.clip(
                    d0 - d1, -2., 2.)

                if self.cfg.reward_version == "v4":
                    # Use only locally visible intruders.
                    detection = (
                        self.cfg.detection_range
                        * self.sensor_multiplier
                    )
                    seen = [
                        i for i in active
                        if np.linalg.norm(
                            before[i] - before[j + 3]
                        ) <= detection
                    ]

                    if seen:
                        progress = predicted_progress(
                            before[j + 3],
                            self.positions[j + 3],
                            self.positions[seen],
                            self.velocities[seen],
                            horizon=1.5,
                        )
                        rewards[j] += 0.015 * progress

            if self.cfg.reward_version in ("v2", "v3", "v4"):
                # Penalise proximity to existing buildings,
                # the ground and flight boundaries.
                # These penalties act before a flight failure.
                pos = self.positions[j + 3]

                outside = np.maximum(
                    np.abs(self._obstacle_centers - pos)
                    - self._obstacle_half_sizes, 0.)

                clearance = np.linalg.norm(outside, axis=1).min()

                risk_building = np.clip(
                    (6. - clearance) / 6., 0., 1.) ** 2

                risk_ground = np.clip(
                    (6. - pos[2]) / 6., 0., 1.) ** 2

                risk_edge = np.clip(
                    (max(abs(pos[0]), abs(pos[1])) - 72.) / 8.,
                    0., 1.) ** 2

                risk_ceiling = (np.clip((pos[2] - 44.) / 6., 0., 1.) ** 2
                                if self.cfg.reward_version in ("v3", "v4") else 0.)
                rewards[j] -= 0.03 * (
                    risk_building + risk_ground + risk_edge + risk_ceiling)
        nearest = []
        if len(active):
            for j in np.flatnonzero(alive_before[3:])+3:
                distances = np.linalg.norm(before[active]-before[j],axis=1)
                if distances.min() <= self.cfg.detection_range*self.sensor_multiplier:
                    nearest.append(int(active[np.argmin(distances)]))
        if len(nearest)>1:
            self.metrics["assignment_steps"] += 1
            self.metrics["duplicate_pursuit_steps"] += int(len(set(nearest))<min(len(nearest),len(active)))
        # Abstract capture takes priority over breach at the same decision interval.
        for i in active:
            value = self.poi_values[self.targets[i]]/5.
            live_defenders = np.flatnonzero(self.alive[3:])+3
            capture = any(swept_distance(before[i],self.positions[i],before[j],self.positions[j])<=self.cfg.intercept_radius for j in live_defenders)
            if capture:
                self.status[i] = "intercepted"
                self.metrics["interceptions"] += 1
                self.metrics["protected_target_value"] += self.poi_values[self.targets[i]]
                self.metrics["resolved_target_value"] += self.poi_values[self.targets[i]]
                self.interception_times.append(self.step_count*self.dt)
                rewards += 5.*value
                self.events.append({"step":self.step_count,"event":"interception","intruder":int(i)})
                self._park(i)
            elif swept_distance(before[i],self.positions[i],self.poi_positions[self.targets[i]],self.poi_positions[self.targets[i]])<=self.cfg.target_radius:
                self.status[i] = "breached"
                self.metrics["breaches"] += 1
                self.metrics["resolved_target_value"] += self.poi_values[self.targets[i]]
                self.breached_assets.add(int(self.targets[i]))
                rewards -= 5.*value
                self.events.append({"step":self.step_count,"event":"breach","intruder":int(i),"asset":int(self.targets[i])})
                self._park(i)
        id_to_i = {d.Id:i for i,d in enumerate(self.aviary.drones)}
        failed = set()
        for pair in contacts:
            involved = [id_to_i[b] for b in pair if b in id_to_i and self.alive[id_to_i[b]]]
            if not involved: continue
            # Contacts with already resolved drones do not count as crash events.
            if any(b in id_to_i and not self.alive[id_to_i[b]] for b in pair): continue
            self.metrics["collisions"] += 1
            failed.update(involved)
        for i in np.flatnonzero(self.alive):
            p = self.positions[i]
            if abs(p[0])>80 or abs(p[1])>80 or p[2]<.5 or p[2]>50:
                self.metrics["boundary_violations"] += 1
                failed.add(int(i))
        for i in sorted(failed):
            p = self.positions[i]
            reasons = []
            if abs(p[0]) > 80: reasons.append("x_boundary")
            if abs(p[1]) > 80: reasons.append("y_boundary")
            if p[2] < .5: reasons.append("lower_altitude")
            if p[2] > 50: reasons.append("altitude_ceiling")
            if not reasons: reasons.append("collision")
            if i >= 3:
                if "altitude_ceiling" in reasons: self.metrics["defender_ceiling_failures"] += 1
                if "x_boundary" in reasons or "y_boundary" in reasons: self.metrics["defender_horizontal_boundary_failures"] += 1
                if "lower_altitude" in reasons: self.metrics["defender_ground_failures"] += 1
                if "collision" in reasons: self.metrics["defender_collision_failures"] += 1
            self.events.append({"step":self.step_count,"event":"flight_failure",
                                "drone":i,"reasons":reasons,"position":p.tolist()})
            if i < 3:
                self.status[i] = "failed"
                self.metrics["intruder_failures"] += 1
                self.metrics["resolved_target_value"] += self.poi_values[self.targets[i]]
            else:
                self.metrics["defender_failures"] += 1
                rewards[i-3] -= 3.
            self._park(i)
        terminal = not self.alive[:3].any() or not self.alive[3:].any()
        truncated = self.step_count >= self.cfg.max_steps and not terminal
        if not self.alive[3:].any():
            rewards -= 3.
            if self.cfg.reward_version in ("v3", "v4"):
                # Charge the loss of remaining threats when the team is gone.
                # Outcome metrics remain unresolved, never fabricated breaches.
                remaining_loss = float(sum(self.poi_values[self.targets[i]]
                                           for i in np.flatnonzero(self.alive[:3])))
                rewards -= remaining_loss
                self.metrics["unresolved_loss_penalty"] = remaining_loss
                self.events.append({"step":self.step_count, "event":"team_eliminated",
                                    "unresolved_loss_penalty":remaining_loss})
        self.last_positions = before
        obs = self._observations()
        info = self._infos()
        reward_dict = {a:float(rewards[j]) for j,a in enumerate(self.possible_agents)}
        term = {a:bool(terminal) for a in self.possible_agents}
        trunc = {a:bool(truncated) for a in self.possible_agents}
        if terminal or truncated: self.agents = []
        return obs, reward_dict, term, trunc, info

    def episode_metrics(self):
        n = self.cfg.num_attackers
        unresolved = sum(s=="active" for s in self.status)
        # On switching scenarios, denominator uses value at resolution/current target.
        denominator = self.metrics["resolved_target_value"] + sum(self.poi_values[self.targets[i]] for i in range(n) if self.status[i]=="active")
        result = dict(self.metrics)
        result.update(interception_rate=self.metrics["interceptions"]/n,
            breach_rate=self.metrics["breaches"]/n, unresolved_rate=unresolved/n,
            intruder_failure_rate=self.metrics["intruder_failures"]/n,
            weighted_protection_score=self.metrics["protected_target_value"]/max(denominator,1.),
            asset_protection_rate=1.-len(self.breached_assets)/5.,
            weighted_asset_protection=1.-sum(self.poi_values[list(self.breached_assets)])/sum(self.poi_values),
            all_intercepted=float(self.metrics["interceptions"]==n),
            no_breach=float(self.metrics["breaches"]==0),
            mean_interception_seconds=float(np.mean(self.interception_times)) if self.interception_times else None,
            episode_length=self.step_count, simulated_seconds=self.step_count*self.dt,
            physics_steps=self.step_count*self.cfg.control_repeat*2,
            coordination_efficiency=1.-self.metrics["duplicate_pursuit_steps"]/max(self.metrics["assignment_steps"],1))
        return result

    def _infos(self):
        m = self.episode_metrics()
        return {a:{"weather":self.weather,"alive":bool(self.alive[j+3]),"episode_metrics":m.copy()} for j,a in enumerate(self.possible_agents)}

    def snapshot(self):
        """Full state for evaluator visualization only; never a policy input."""
        return dict(step=self.step_count, time=self.step_count*self.dt,
            positions=self.positions.tolist(), alive=self.alive.tolist(),
            status=self.status.copy(), weather=self.weather, metrics=self.episode_metrics(),
            poi_positions=self.poi_positions.tolist(),poi_values=self.poi_values.tolist())

    def render(self):
        if self.aviary is None: raise RuntimeError("Call reset before render")
        import pybullet as p
        for i, marker in enumerate(self.markers):
            pos = self.positions[i] if self.alive[i] else [1000,0,100]
            rotation=self.aviary.getBasePositionAndOrientation(self.aviary.drones[i].Id)[1]
            self.aviary.resetBasePositionAndOrientation(marker, pos, rotation)
        if self.render_mode == "human": return None
        view = p.computeViewMatrixFromYawPitchRoll([0,0,8],215,40,-52,0,2)
        proj = p.computeProjectionMatrixFOV(57, 16/9, .1, 400)
        rgba = self.aviary.getCameraImage(960,540,viewMatrix=view,projectionMatrix=proj,
            renderer=p.ER_TINY_RENDERER,shadow=1,lightDirection=[-1,-1,3])[2]
        return np.asarray(rgba,dtype=np.uint8).reshape(540,960,4)[:,:,:3]

    def close(self):
        if self.aviary is not None:
            self.aviary.disconnect()
            self.aviary = None
