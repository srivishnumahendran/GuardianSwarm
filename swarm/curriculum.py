
"""Episode-based curriculum for MAPPO training."""

ALLOWED = {"weather", "spawn_jitter", "num_attackers"}

def stage_for_step(step, train_cfg, env_cfg):
    stages = train_cfg.get("curriculum", [])
    last_until = -1

    for stage in stages:
        until = stage["until_steps"]

        if not isinstance(until, int) or until <= last_until:
            raise ValueError(
                "Curriculum milestones must increase"
            )

        required = {
            "name", "until_steps",
            "weather", "spawn_jitter"
        }

        if (
            not required.issubset(stage)
            or set(stage) - required - {"num_attackers"}
        ):
            raise ValueError("Invalid curriculum fields")

        if (
            "num_attackers" in stage
            and stage["num_attackers"] not in (1, 2, 3)
        ):
            raise ValueError("Invalid attacker count")

        if (
            stage["weather"] not in ("clear", "random")
            or not 0 <= stage["spawn_jitter"] <= 10
        ):
            raise ValueError("Invalid curriculum settings")

        if step < until:
            return (
                {k: stage[k] for k in ALLOWED if k in stage},
                stage["name"]
            )

        last_until = until

    keys = (
        ALLOWED
        if any("num_attackers" in s for s in stages)
        else {"weather", "spawn_jitter"}
    )

    return (
        {k: env_cfg[k] for k in keys},
        "full"
    )
