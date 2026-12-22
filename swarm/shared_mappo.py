"""Shared actor and central critic, with credit through individual failures.

Two MAPPO architectures live here:

* ``SharedMAPPO`` (variant ``shared_individual_v8``) is the current model. It
  keeps three critic heads and mixes individual and team reward, so each
  defender is credited for its own failures.
* ``SharedTeamMAPPO`` (variant ``shared_team_v4``) is the earlier Option A
  model. It keeps a single team critic and pure team reward. It is retained so
  the archived Option A checkpoints stay loadable and comparable.

The actor only learns from living agents. The critic learns the team's return
until the environment ends, including events after an individual drone fails.
Outputs remain compatible with train.py and evaluation.py (3 fixed slots).
"""
import numpy as np
import torch
from .algorithms import checked_step, gae
from .config import OBS_DIM
from .models import Actor, mlp


def blended_gae(rollout, cfg):
    """Defender-specific advantages with cooperative rewards."""
    alpha = float(cfg.get("individual_reward_weight", .75))

    if not 0 <= alpha <= 1:
        raise ValueError("Invalid individual reward weight")

    rewards = np.asarray(
        rollout["reward"], dtype=np.float32
    )

    team = rewards.mean(axis=-1, keepdims=True)
    mixed = alpha * rewards + (1 - alpha) * team

    return gae(
        mixed,
        rollout["value"],
        rollout["next_value"],
        rollout["terminated"],
        rollout["ended"],
        np.ones_like(rollout["next_alive"]),
        cfg.get("gamma", .997),
        cfg.get("gae_lambda", .97)
    )


def team_gae(rollout, cfg):
    team_reward = np.asarray(rollout["reward"]).mean(axis=-1, keepdims=True)
    rewards = np.repeat(team_reward, 3, axis=-1)
    adv, returns = gae(
        rewards, rollout["value"], rollout["next_value"],
        rollout["terminated"], rollout["ended"],
        np.ones_like(rollout["next_alive"]),
        cfg.get("gamma", .997), cfg.get("gae_lambda", .99),
    )
    return adv, returns


class SharedMAPPO:
    algorithm = "mappo"

    def __init__(self, algorithm, cfg, device="cpu"):
        if algorithm != "mappo":
            raise ValueError("SharedMAPPO requires algorithm=mappo")
        self.cfg, self.device = cfg, torch.device(device)
        hidden = cfg.get("hidden", 128)
        self.actor = Actor(hidden).to(device)

        with torch.no_grad():
            self.actor.log_std.fill_(
                float(cfg.get("initial_log_std", -.8))
            )

        self.critic = mlp(
            3 * OBS_DIM, 3, hidden
        ).to(device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.get("actor_lr", cfg.get("lr", 3e-4)), eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.get("lr", 3e-4), eps=1e-5)
        self.value_mean, self.value_std, self.value_count = 0., 1., 0
        self.value_m2 = 0.

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def values(self, obs):
        x = self.tensor(obs)
        value = self.critic(x.flatten(-2)).squeeze(-1) * self.value_std + self.value_mean
        return value.cpu().numpy().copy()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        action, logprob, raw = self.actor.sample(self.tensor(obs), deterministic)
        return action.cpu().numpy(), logprob.cpu().numpy(), raw.cpu().numpy()

    def _normalize_targets(self, values):
        """Running target statistics with output-preserving affine rescaling.

        Optimizer moments of the rescaled last layer are reset; hidden-layer
        moments remain intact. Collection values are always in reward units.
        """
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        old_mean, old_std = self.value_mean, self.value_std
        count = len(values)
        delta = float(values.mean()) - self.value_mean
        total = self.value_count + count
        self.value_m2 += float(((values - values.mean()) ** 2).sum()) + delta**2 * self.value_count * count / total
        self.value_mean += delta * count / total
        self.value_count = total
        self.value_std = max(float(np.sqrt(self.value_m2 / total)), 0.1)
        last = self.critic[-1]
        with torch.no_grad():
            last.weight.mul_(old_std / self.value_std)
            last.bias.mul_(old_std).add_(old_mean - self.value_mean).div_(self.value_std)
        for parameter in last.parameters():
            self.critic_opt.state.pop(parameter, None)

    def update(self, rollout):
        cfg = self.cfg
        # Environment rewards already contain the shared capture/breach term;
        # averaging retains it once and adds the mean individual cost/shaping.
        adv, returns = blended_gae(rollout, cfg)
        joint = self.tensor(rollout["obs"].reshape(-1, 3, OBS_DIM))
        local = joint.reshape(-1, OBS_DIM)
        raw = self.tensor(rollout["raw"].reshape(-1, 4))
        oldlp = self.tensor(rollout["logprob"].reshape(-1))
        alive = self.tensor(rollout["alive"].reshape(-1)) > .5
        indices = torch.where(alive)[0]
        if not len(indices):
            raise RuntimeError("Rollout contains no living defenders")
        advantages = self.tensor(adv.reshape(-1))
        valid_adv = advantages[indices]
        advantages = (advantages - valid_adv.mean()) / (valid_adv.std(unbiased=False) + 1e-8)

        # One central team value target per environment transition, including
        # states where one or two defenders have already failed.
        self._normalize_targets(
            returns[rollout["alive"] > .5]
        )

        targets = self.tensor(
            (returns.reshape(-1) - self.value_mean)
            / self.value_std
        )

        old_values = self.tensor(
            (rollout["value"].reshape(-1) - self.value_mean)
            / self.value_std
        )
        batch = cfg.get("minibatch_size", 256)
        epochs = cfg.get("ppo_epochs", 5)
        clip = cfg.get("clip", .2)
        actor_log, critic_log = [], []
        stop = False
        for _ in range(epochs):
            order = indices[torch.randperm(len(indices), device=self.device)]
            for idx in order.split(batch):
                dist = self.actor.distribution(local[idx])
                lp = self.actor.log_prob(dist, raw[idx])
                logratio = lp - oldlp[idx]
                ratio = logratio.exp()
                kl = ((ratio - 1) - logratio).mean()
                if kl.item() > cfg.get("target_kl", .03) * 1.5:
                    stop = True
                    break
                policy_loss = -torch.minimum(
                    ratio * advantages[idx],
                    ratio.clamp(1 - clip, 1 + clip) * advantages[idx],
                ).mean()
                _, sample_lp, _ = self.actor.sample(local[idx])
                entropy = -sample_lp.mean()
                loss = policy_loss - cfg.get("entropy_coef", .01) * entropy
                norm = checked_step(loss, self.actor_opt, list(self.actor.parameters()), cfg.get("max_grad_norm", .5))
                actor_log.append([policy_loss.item(), entropy.item(), kl.item(), norm])
            if stop:
                break
        for _ in range(epochs):
            order = indices[
                torch.randperm(len(indices), device=self.device)
            ]

            for idx in order.split(batch):
                joint_idx = torch.div(
                    idx, 3, rounding_mode="floor"
                )
                head_idx = idx % 3

                all_values = self.critic(
                    joint[joint_idx].flatten(-2)
                )

                value = all_values[
                    torch.arange(
                        len(idx), device=self.device
                    ),
                    head_idx
                ]

                clipped = old_values[idx] + (
                    value - old_values[idx]
                ).clamp(-clip, clip)

                value_loss = .5 * torch.maximum(
                    (value - targets[idx]).square(),
                    (clipped - targets[idx]).square()
                ).mean()
                checked_step(cfg.get("value_coef", .5) * value_loss, self.critic_opt,
                             list(self.critic.parameters()), cfg.get("max_grad_norm", .5))
                critic_log.append(value_loss.item())
        if not actor_log:
            raise RuntimeError("No actor updates; inspect rollout log probabilities")
        result = dict(zip(("policy_loss", "entropy", "approx_kl", "grad_norm"), np.mean(actor_log, axis=0).tolist()))
        with torch.no_grad():
            visible = torch.stack([
                local[:, 12 + 7*k] > .5
                for k in range(3)
            ], -1)

            delta = torch.stack([
                local[:, 6 + 7*k:9 + 7*k]
                for k in range(3)
            ], 1)

            distance = torch.linalg.vector_norm(
                delta, dim=-1
            ).masked_fill(~visible, float("inf"))

            has_target = visible.any(-1) & alive

            if has_target.any():
                ix = distance.argmin(-1)

                target = delta[
                    torch.arange(
                        len(local), device=self.device
                    ),
                    ix,
                    :2
                ]

                action = torch.tanh(raw[:, :2])

                denominator = (
                    torch.linalg.vector_norm(
                        target, dim=-1
                    )
                    *
                    torch.linalg.vector_norm(
                        action, dim=-1
                    )
                    + 1e-8
                )

                cosine = (
                    (target * action).sum(-1)
                    / denominator
                )

                pursuit_alignment = float(
                    cosine[has_target].mean()
                )

                away_fraction = float(
                    (cosine[has_target] < 0)
                    .float().mean()
                )
            else:
                pursuit_alignment = 0.
                away_fraction = 0.

        result.update(
            value_loss=float(np.mean(critic_log)),
            value_target_mean=self.value_mean,
            value_target_std=self.value_std,
            pursuit_alignment=pursuit_alignment,
            commands_away_fraction=away_fraction,
            critic_heads=3,
            individual_reward_weight=float(
                cfg.get("individual_reward_weight", .75)
            )
        )

        return result

    def state_dict(self):
        return dict(variant="shared_individual_v8", actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                    actor_opt=self.actor_opt.state_dict(), critic_opt=self.critic_opt.state_dict(),
                    normalizer=dict(mean=self.value_mean, std=self.value_std,
                                    count=self.value_count, m2=self.value_m2))

    def load_state_dict(self, state, training=True):
        if state.get("variant") != "shared_individual_v8":
            raise ValueError("This variant requires a shared_individual_v8 checkpoint; start a new run")
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        normalizer = state["normalizer"]
        self.value_mean, self.value_std = normalizer["mean"], normalizer["std"]
        self.value_count, self.value_m2 = normalizer["count"], normalizer["m2"]
        if training:
            self.actor_opt.load_state_dict(state["actor_opt"])
            self.critic_opt.load_state_dict(state["critic_opt"])


class SharedTeamMAPPO:
    """Option A MAPPO: one shared actor and one central team critic.

    The critic is trained on the team return only, so defenders cannot be
    credited for a failure another defender caused. The actor keeps the same
    interface as ``SharedMAPPO``.
    """

    algorithm = "mappo"
    variant = "shared_team_v4"

    def __init__(self, algorithm, cfg, device="cpu"):
        if algorithm != "mappo":
            raise ValueError("SharedTeamMAPPO requires algorithm=mappo")
        self.cfg, self.device = cfg, torch.device(device)
        hidden = cfg.get("hidden", 128)
        self.actor = Actor(hidden).to(device)
        self.critic = mlp(3 * OBS_DIM, 1, hidden).to(device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.get("actor_lr", cfg.get("lr", 3e-4)), eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.get("lr", 3e-4), eps=1e-5)
        self.value_mean, self.value_std, self.value_count = 0., 1., 0
        self.value_m2 = 0.

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def values(self, obs):
        x = self.tensor(obs)
        value = self.critic(x.flatten(-2)).squeeze(-1) * self.value_std + self.value_mean
        return value.unsqueeze(-1).expand(*value.shape, 3).cpu().numpy().copy()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        action, logprob, raw = self.actor.sample(self.tensor(obs), deterministic)
        return action.cpu().numpy(), logprob.cpu().numpy(), raw.cpu().numpy()

    def _normalize_targets(self, values):
        """Running target statistics with output-preserving affine rescaling."""
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        old_mean, old_std = self.value_mean, self.value_std
        count = len(values)
        delta = float(values.mean()) - self.value_mean
        total = self.value_count + count
        self.value_m2 += float(((values - values.mean()) ** 2).sum()) + delta**2 * self.value_count * count / total
        self.value_mean += delta * count / total
        self.value_count = total
        self.value_std = max(float(np.sqrt(self.value_m2 / total)), 0.1)
        last = self.critic[-1]
        with torch.no_grad():
            last.weight.mul_(old_std / self.value_std)
            last.bias.mul_(old_std).add_(old_mean - self.value_mean).div_(self.value_std)
        for parameter in last.parameters():
            self.critic_opt.state.pop(parameter, None)

    def update(self, rollout):
        cfg = self.cfg
        adv, returns = team_gae(rollout, cfg)
        joint = self.tensor(rollout["obs"].reshape(-1, 3, OBS_DIM))
        local = joint.reshape(-1, OBS_DIM)
        raw = self.tensor(rollout["raw"].reshape(-1, 4))
        oldlp = self.tensor(rollout["logprob"].reshape(-1))
        alive = self.tensor(rollout["alive"].reshape(-1)) > .5
        imitation_coef = float(cfg.get("imitation_coef", 0.))
        expert = None
        if imitation_coef > 0:
            if "teacher" not in rollout:
                raise RuntimeError(
                    "imitation_coef needs teacher actions in the rollout; "
                    "the Option A DAgger teacher pipeline is not part of this bundle"
                )
            expert = self.tensor(rollout["teacher"].reshape(-1, 4))
        indices = torch.where(alive)[0]
        if not len(indices):
            raise RuntimeError("Rollout contains no living defenders")
        advantages = self.tensor(adv.reshape(-1))
        valid_adv = advantages[indices]
        advantages = (advantages - valid_adv.mean()) / (valid_adv.std(unbiased=False) + 1e-8)

        self._normalize_targets(returns[..., 0])
        targets = self.tensor((returns[..., 0].reshape(-1) - self.value_mean) / self.value_std)
        old_values = self.tensor((rollout["value"][..., 0].reshape(-1) - self.value_mean) / self.value_std)
        batch = cfg.get("minibatch_size", 256)
        epochs = cfg.get("ppo_epochs", 5)
        clip = cfg.get("clip", .2)
        actor_log, critic_log, imitation_log = [], [], []
        stop = False
        for _ in range(epochs):
            order = indices[torch.randperm(len(indices), device=self.device)]
            for idx in order.split(batch):
                dist = self.actor.distribution(local[idx])
                lp = self.actor.log_prob(dist, raw[idx])
                logratio = lp - oldlp[idx]
                ratio = logratio.exp()
                kl = ((ratio - 1) - logratio).mean()
                if kl.item() > cfg.get("target_kl", .03) * 1.5:
                    stop = True
                    break
                policy_loss = -torch.minimum(
                    ratio * advantages[idx],
                    ratio.clamp(1 - clip, 1 + clip) * advantages[idx],
                ).mean()
                _, sample_lp, _ = self.actor.sample(local[idx])
                entropy = -sample_lp.mean()
                imitation_loss = (torch.mean((self.actor.mean(local[idx]).tanh() - expert[idx]).square())
                                  if expert is not None else policy_loss.new_zeros(()))
                loss = (policy_loss - cfg.get("entropy_coef", .01) * entropy
                        + imitation_coef * imitation_loss)
                norm = checked_step(loss, self.actor_opt, list(self.actor.parameters()), cfg.get("max_grad_norm", .5))
                actor_log.append([policy_loss.item(), entropy.item(), kl.item(), norm])
                imitation_log.append(float(imitation_loss.detach()))
            if stop:
                break
        for _ in range(epochs):
            order = torch.randperm(len(joint), device=self.device)
            for idx in order.split(batch):
                value = self.critic(joint[idx].flatten(-2)).squeeze(-1)
                clipped = old_values[idx] + (value - old_values[idx]).clamp(-clip, clip)
                value_loss = .5 * torch.maximum((value - targets[idx]).square(), (clipped - targets[idx]).square()).mean()
                checked_step(cfg.get("value_coef", .5) * value_loss, self.critic_opt,
                             list(self.critic.parameters()), cfg.get("max_grad_norm", .5))
                critic_log.append(value_loss.item())
        if not actor_log:
            raise RuntimeError("No actor updates; inspect rollout log probabilities")
        result = dict(zip(("policy_loss", "entropy", "approx_kl", "grad_norm"), np.mean(actor_log, axis=0).tolist()))
        result.update(value_loss=float(np.mean(critic_log)), value_target_mean=self.value_mean,
                      value_target_std=self.value_std,
                      imitation_loss=float(np.mean(imitation_log)))
        return result

    def state_dict(self):
        return dict(variant="shared_team_v4", actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                    actor_opt=self.actor_opt.state_dict(), critic_opt=self.critic_opt.state_dict(),
                    normalizer=dict(mean=self.value_mean, std=self.value_std,
                                    count=self.value_count, m2=self.value_m2))

    def load_state_dict(self, state, training=True):
        if state.get("variant") != "shared_team_v4":
            raise ValueError("This variant requires a shared_team_v4 checkpoint")
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        normalizer = state["normalizer"]
        self.value_mean, self.value_std = normalizer["mean"], normalizer["std"]
        self.value_count, self.value_m2 = normalizer["count"], normalizer["m2"]
        if training:
            self.actor_opt.load_state_dict(state["actor_opt"])
            self.critic_opt.load_state_dict(state["critic_opt"])
