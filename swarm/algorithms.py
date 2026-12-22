"""IPPO, MAPPO and an explicitly documented multi-agent SAC-family variant."""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .models import Actor, TwinQ, mlp
from .config import OBS_DIM


def checked_step(loss, optimizer, parameters, max_norm=.5):
    if not torch.isfinite(loss): raise FloatingPointError("Non-finite training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(parameters,max_norm,error_if_nonfinite=True)
    optimizer.step()
    return float(norm)


def gae(rewards, values, next_values, terminated, ended, next_alive, gamma, lam):
    """Bootstrap time limits; never carry GAE through resets or defender failure."""
    advantages = np.zeros_like(rewards)
    carry = np.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        bootstrap = (1.-terminated[t,:,None])*next_alive[t]
        trace = (1.-ended[t,:,None])*next_alive[t]
        delta = rewards[t]+gamma*bootstrap*next_values[t]-values[t]
        carry = delta+gamma*lam*trace*carry
        advantages[t] = carry
    return advantages, advantages+values


class PPO:
    def __init__(self, algorithm, cfg, device="cpu"):
        self.algorithm, self.cfg, self.device = algorithm,cfg,torch.device(device)
        h = cfg.get("hidden",128)
        self.actors = nn.ModuleList([Actor(h) for _ in range(3)]).to(device)
        self.critics = nn.ModuleList([mlp(OBS_DIM if algorithm=="ippo" else 3*OBS_DIM,1,h) for _ in range(3)]).to(device)
        self.optimizers = [torch.optim.Adam(list(self.actors[i].parameters())+list(self.critics[i].parameters()),lr=cfg.get("lr",3e-4),eps=1e-5) for i in range(3)]

    def tensor(self,x): return torch.as_tensor(x,dtype=torch.float32,device=self.device)

    def values_tensor(self,obs):
        return torch.stack([self.critics[i](obs[...,i,:] if self.algorithm=="ippo" else obs.flatten(-2)).squeeze(-1) for i in range(3)],-1)

    @torch.no_grad()
    def values(self,obs): return self.values_tensor(self.tensor(obs)).cpu().numpy()

    @torch.no_grad()
    def act(self,obs,deterministic=False):
        x = self.tensor(obs)
        out = [self.actors[i].sample(x[...,i,:],deterministic) for i in range(3)]
        return (torch.stack([v[0] for v in out],-2).cpu().numpy(),
                torch.stack([v[1] for v in out],-1).cpu().numpy(),
                torch.stack([v[2] for v in out],-2).cpu().numpy())

    def update(self,rollout):
        c=self.cfg
        adv,ret=gae(rollout["reward"],rollout["value"],rollout["next_value"],rollout["terminated"],rollout["ended"],rollout["next_alive"],c.get("gamma",.99),c.get("gae_lambda",.95))
        obs=self.tensor(rollout["obs"].reshape(-1,3,OBS_DIM))
        raw=self.tensor(rollout["raw"].reshape(-1,3,4))
        oldlp=self.tensor(rollout["logprob"].reshape(-1,3))
        oldv=self.tensor(rollout["value"].reshape(-1,3))
        adv=self.tensor(adv.reshape(-1,3)); ret=self.tensor(ret.reshape(-1,3))
        active=self.tensor(rollout["alive"].reshape(-1,3))
        results=[]
        for i in range(3):
            valid=torch.where(active[:,i]>.5)[0]
            if len(valid)==0: continue
            a=adv[valid,i]
            adv[valid,i]=(a-a.mean())/(a.std(unbiased=False)+1e-8)
            stop=False
            for _ in range(c.get("ppo_epochs",5)):
                order=valid[torch.randperm(len(valid),device=self.device)]
                for idx in order.split(c.get("minibatch_size",256)):
                    dist=self.actors[i].distribution(obs[idx,i])
                    lp=self.actors[i].log_prob(dist,raw[idx,i])
                    logratio=lp-oldlp[idx,i]; ratio=logratio.exp()
                    kl=((ratio-1)-logratio).mean()
                    if kl.item()>c.get("target_kl",.03)*1.5:
                        stop=True;break
                    clip=c.get("clip",.2)
                    policy=-torch.minimum(ratio*adv[idx,i],ratio.clamp(1-clip,1+clip)*adv[idx,i]).mean()
                    v=self.critics[i](obs[idx,i] if self.algorithm=="ippo" else obs[idx].flatten(-2)).squeeze(-1)
                    vc=oldv[idx,i]+(v-oldv[idx,i]).clamp(-clip,clip)
                    value=.5*torch.maximum((v-ret[idx,i]).square(),(vc-ret[idx,i]).square()).mean()
                    _,sample_lp,_=self.actors[i].sample(obs[idx,i])
                    entropy=-sample_lp.mean()
                    loss=policy+c.get("value_coef",.5)*value-c.get("entropy_coef",.01)*entropy
                    parameters=list(self.actors[i].parameters())+list(self.critics[i].parameters())
                    grad=checked_step(loss,self.optimizers[i],parameters,c.get("max_grad_norm",.5))
                    results.append([policy.item(),value.item(),entropy.item(),kl.item(),grad])
                if stop: break
        if not results: raise RuntimeError("No valid PPO updates; inspect observations and KL.")
        return dict(zip(["policy_loss","value_loss","entropy","approx_kl","grad_norm"],np.mean(results,axis=0).tolist()))

    def state_dict(self):
        return dict(actors=self.actors.state_dict(),critics=self.critics.state_dict(),optimizers=[o.state_dict() for o in self.optimizers])

    def load_state_dict(self,state,training=True):
        self.actors.load_state_dict(state["actors"]);self.critics.load_state_dict(state["critics"])
        if training:
            for o,s in zip(self.optimizers,state["optimizers"]):o.load_state_dict(s)


class Replay:
    def __init__(self,capacity,seed):
        self.capacity,self.size,self.pos=capacity,0,0
        self.rng=np.random.default_rng(seed)
        self.data={k:np.empty((capacity,*shape),np.float32) for k,shape in {
            "obs":(3,OBS_DIM),"action":(3,4),"reward":(3,),"next_obs":(3,OBS_DIM),"terminated":(),"alive":(3,),"next_alive":(3,)}.items()}

    def add(self,**batch):
        n=len(batch["obs"])
        for j in range(n):
            for k in self.data:self.data[k][self.pos]=batch[k][j]
            self.pos=(self.pos+1)%self.capacity;self.size=min(self.size+1,self.capacity)

    def sample(self,n,device):
        idx=self.rng.integers(0,self.size,n)
        return {k:torch.as_tensor(v[idx],device=device) for k,v in self.data.items()}

    def state_dict(self):
        return dict(capacity=self.capacity,size=self.size,pos=self.pos,rng=self.rng.bit_generator.state,data={k:v[:self.size].copy() for k,v in self.data.items()})

    def load_state_dict(self,s):
        if self.capacity!=s["capacity"]:raise ValueError("Replay capacity changed during resume")
        self.size,self.pos=s["size"],s["pos"];self.rng.bit_generator.state=s["rng"]
        for k,v in s["data"].items():self.data[k][:self.size]=v


class MANSAC:
    """Multi-agent SAC variant: independent actors, per-agent central twin Q, local entropy.

    Other agents' actions are detached when differentiating each actor's objective.
    """
    algorithm="mansac"
    def __init__(self,algorithm,cfg,device="cpu"):
        self.cfg,self.device=cfg,torch.device(device)
        h=cfg.get("hidden",128)
        self.actors=nn.ModuleList([Actor(h,True) for _ in range(3)]).to(device)
        self.critics=nn.ModuleList([TwinQ(h) for _ in range(3)]).to(device)
        self.targets=copy.deepcopy(self.critics).requires_grad_(False)
        self.log_alpha=nn.Parameter(torch.full((3,),float(np.log(cfg.get("alpha",.2))),device=device))
        lr=cfg.get("lr",3e-4)
        self.actor_opts=[torch.optim.Adam(a.parameters(),lr=lr) for a in self.actors]
        self.critic_opts=[torch.optim.Adam(q.parameters(),lr=lr) for q in self.critics]
        self.alpha_opt=torch.optim.Adam([self.log_alpha],lr=lr)

    @torch.no_grad()
    def act(self,obs,deterministic=False):
        x=torch.as_tensor(obs,dtype=torch.float32,device=self.device)
        out=[self.actors[i].sample(x[...,i,:],deterministic) for i in range(3)]
        return torch.stack([o[0] for o in out],-2).cpu().numpy(),None,None

    def update(self,b):
        c=self.cfg;gamma=c.get("gamma",.99);alpha=self.log_alpha.detach().exp()
        with torch.no_grad():
            next_out=[a.sample(b["next_obs"][:,i]) for i,a in enumerate(self.actors)]
            next_actions=torch.stack([o[0] for o in next_out],1)*b["next_alive"].unsqueeze(-1)
        losses=[];alpha_losses=[]
        for i in range(3):
            mask=b["alive"][:,i];denom=mask.sum().clamp_min(1.)
            with torch.no_grad():
                q1,q2=self.targets[i](b["next_obs"],next_actions)
                target=b["reward"][:,i]+gamma*(1-b["terminated"])*b["next_alive"][:,i]*(torch.minimum(q1,q2)-alpha[i]*next_out[i][1])
            q1,q2=self.critics[i](b["obs"],b["action"])
            qloss=(((q1-target).square()+(q2-target).square())*mask).sum()/denom
            checked_step(qloss,self.critic_opts[i],list(self.critics[i].parameters()),10.)
            # Current joint policy; gradients only through actor i.
            actions=[];own_lp=None
            for j,a in enumerate(self.actors):
                if j==i:
                    aj,own_lp,_=a.sample(b["obs"][:,j])
                else:
                    with torch.no_grad():aj,_,_=a.sample(b["obs"][:,j])
                actions.append(aj*b["alive"][:,j,None])
            self.critics[i].requires_grad_(False)
            q1,q2=self.critics[i](b["obs"],torch.stack(actions,1))
            actor_loss=((alpha[i]*own_lp-torch.minimum(q1,q2))*mask).sum()/denom
            checked_step(actor_loss,self.actor_opts[i],list(self.actors[i].parameters()),10.)
            self.critics[i].requires_grad_(True)
            # target_entropy=-action_dimension; conventional SAC temperature objective.
            alpha_losses.append(-(self.log_alpha[i]*(own_lp.detach()-4)*mask).sum()/denom)
            losses.append([actor_loss.item(),qloss.item(),float(alpha[i])])
        checked_step(torch.stack(alpha_losses).mean(),self.alpha_opt,[self.log_alpha],10.)
        with torch.no_grad():
            self.log_alpha.clamp_(-10,2)
            for target,source in zip(self.targets.parameters(),self.critics.parameters()):
                target.lerp_(source,c.get("tau",.005))
        return dict(zip(["policy_loss","q_loss","alpha"],np.mean(losses,axis=0).tolist()))

    def state_dict(self):
        return dict(actors=self.actors.state_dict(),critics=self.critics.state_dict(),targets=self.targets.state_dict(),
            log_alpha=self.log_alpha.detach().cpu(),actor_opts=[o.state_dict() for o in self.actor_opts],
            critic_opts=[o.state_dict() for o in self.critic_opts],alpha_opt=self.alpha_opt.state_dict())

    def load_state_dict(self,s,training=True):
        self.actors.load_state_dict(s["actors"]);self.critics.load_state_dict(s["critics"]);self.targets.load_state_dict(s["targets"])
        with torch.no_grad():self.log_alpha.copy_(s["log_alpha"])
        if training:
            for o,v in zip(self.actor_opts,s["actor_opts"]):o.load_state_dict(v)
            for o,v in zip(self.critic_opts,s["critic_opts"]):o.load_state_dict(v)
            self.alpha_opt.load_state_dict(s["alpha_opt"])


def make_algorithm(name,cfg,device,variant=None):
    if name not in ("ippo","mappo","mansac"):raise ValueError(name)
    if name == "mappo" and cfg.get("shared_policy", False):
        from .shared_mappo import SharedMAPPO, SharedTeamMAPPO
        variant=variant or cfg.get("shared_variant")
        if variant == "shared_team_v4":
            return SharedTeamMAPPO(name, cfg, device)
        return SharedMAPPO(name, cfg, device)
    return (MANSAC if name=="mansac" else PPO)(name,cfg,device)
