"""Small independent actors; no parameter sharing between defenders."""
import math
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F
from .config import OBS_DIM


def mlp(input_dim, output_dim, hidden=128):
    net = nn.Sequential(nn.Linear(input_dim,hidden),nn.Tanh(),
                        nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,output_dim))
    for layer in net:
        if isinstance(layer,nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(net[-1].weight, gain=.01 if output_dim == 4 else 1.)
    return net


class Actor(nn.Module):
    def __init__(self, hidden=128, state_std=False):
        super().__init__()
        self.mean = mlp(OBS_DIM,4,hidden)
        self.state_std = state_std
        if state_std: self.log_std = mlp(OBS_DIM,4,hidden)
        else: self.log_std = nn.Parameter(torch.full((4,),-.5))

    def distribution(self, obs):
        log_std = self.log_std(obs) if self.state_std else self.log_std.expand(*obs.shape[:-1],4)
        return Normal(self.mean(obs), log_std.clamp(-5,1).exp())

    @staticmethod
    def log_prob(dist, raw):
        correction = 2*(math.log(2)-raw-F.softplus(-2*raw))
        return (dist.log_prob(raw)-correction).sum(-1)

    def sample(self, obs, deterministic=False):
        dist = self.distribution(obs)
        raw = dist.mean if deterministic else dist.rsample()
        return raw.tanh(), self.log_prob(dist,raw), raw


class TwinQ(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.q1, self.q2 = mlp(3*(OBS_DIM+4),1,hidden), mlp(3*(OBS_DIM+4),1,hidden)

    def forward(self, obs, actions):
        x = torch.cat((obs.flatten(-2),actions.flatten(-2)),dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)
