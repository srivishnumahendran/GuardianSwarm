"""Versioned, serializable experiment configuration."""
from dataclasses import asdict, dataclass
from pathlib import Path

OBS_DIM = 86
import yaml


@dataclass
class EnvConfig:
    max_steps: int = 700
    control_repeat: int = 6  # 120 Hz flight controller / 6 = 20 Hz decisions
    num_attackers: int = 3
    weather: str = "random"
    behavior: str = "direct"
    spawn_mode: str = "south"
    spawn_jitter: float = 6.0
    detection_range: float = 65.0
    full_observation: bool = False
    shaping_scale: float = 0.03
    reward_version: str = "v1"
    attacker_speed: float = 5.0
    defender_speed: float = 8.0
    vertical_speed: float = 3.0
    safety_filter: bool = False
    intercept_radius: float = 3.0
    target_radius: float = 4.0
    detailed_visuals: bool = False

    def __post_init__(self):
        if self.reward_version not in ("v1", "v2", "v3", "v4"):
            raise ValueError("reward_version must be v1, v2, v3 or v4")
        if not 1 <= self.num_attackers <= 3:
            raise ValueError("num_attackers must be 1, 2 or 3 (fixed observation slots).")
        if self.max_steps <= 0 or self.control_repeat <= 0:
            raise ValueError("Step counts must be positive.")
        if self.weather not in {"random", "clear", "windy", "gusty", "rain", "fog"}:
            raise ValueError("Unknown weather.")
        if self.behavior not in {"direct", "weave", "switch", "evasive"}:
            raise ValueError("Unknown intruder behavior.")
        if self.spawn_mode not in {"south", "perimeter"}:
            raise ValueError("spawn_mode must be south or perimeter.")
        if not 0 <= self.spawn_jitter <= 10:
            raise ValueError("spawn_jitter must lie in [0,10].")
        for name in ("detection_range", "attacker_speed", "defender_speed", "vertical_speed", "intercept_radius", "target_radius"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")


def load_config(path):
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict) or "env" not in data or "train" not in data:
        raise ValueError("A config needs env and train mappings.")
    data["env"] = asdict(EnvConfig(**data["env"]))
    return data


SCENARIOS = {
    "standard": {},
    "clear": {"weather": "clear"},
    "fog": {"weather": "fog"},
    "gusty": {"weather": "gusty"},
    "unseen_spawns": {"spawn_mode": "perimeter"},
    "weave": {"behavior": "weave"},
    "target_switch": {"behavior": "switch"},
    "evasive": {"behavior": "evasive"},
    "one_intruder": {"num_attackers": 1},
}
