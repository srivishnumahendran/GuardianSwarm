"""Independent Bullet clients, optionally in spawned processes (CUDA safe)."""
import multiprocessing as mp
import traceback
import numpy as np
from .env import GuardianSwarmEnv


def _worker(conn,config):
    env=GuardianSwarmEnv(config)
    try:
        while True:
            cmd,data=conn.recv()
            if cmd=="close":break
            if cmd == "reset":
                seed, overrides = data

                for field, value in overrides.items():
                    if field not in ("weather", "spawn_jitter", "num_attackers"):
                        raise ValueError(
                            f"Unsupported curriculum field: {field}"
                        )
                    setattr(env.cfg, field, value)

                result = env.reset(seed=int(seed))
            else:
                result = env.step(data)
            conn.send((True,result))
    except EOFError: pass
    except BaseException:
        conn.send((False,traceback.format_exc()))
    finally:
        env.close();conn.close()


class EnvPool:
    def __init__(self,config,n,parallel=False):
        self.n=n;self.parallel=parallel and n>1;self.names=[f"defender_{i}" for i in range(3)]
        self.envs=[];self.conns=[];self.procs=[]
        if self.parallel:
            ctx=mp.get_context("spawn")
            for _ in range(n):
                parent,child=ctx.Pipe();p=ctx.Process(target=_worker,args=(child,config),daemon=True)
                p.start();child.close();self.conns.append(parent);self.procs.append(p)
        else:self.envs=[GuardianSwarmEnv(config) for _ in range(n)]

    def _receive(self,i):
        if not self.conns[i].poll(300):raise TimeoutError(f"Environment worker {i} timed out")
        ok,value=self.conns[i].recv()
        if not ok:raise RuntimeError(value)
        return value

    def reset_one(self, i, seed, overrides=None):
        updates = dict(overrides or {})

        if set(updates) - {"weather", "spawn_jitter", "num_attackers"}:
            raise ValueError("Unsupported curriculum override")

        if self.parallel:
            self.conns[i].send((
                "reset", (int(seed), updates)
            ))
            obs, info = self._receive(i)
        else:
            for field, value in updates.items():
                setattr(self.envs[i].cfg, field, value)

            obs, info = self.envs[i].reset(
                seed=int(seed)
            )

        return np.stack([
            obs[a] for a in self.names
        ])

    def reset(self, seeds, overrides=None):
        return np.stack([
            self.reset_one(i, s, overrides=overrides)
            for i, s in enumerate(seeds)
        ])

    def step(self,actions):
        dicts=[{a:actions[i,j] for j,a in enumerate(self.names)} for i in range(self.n)]
        if self.parallel:
            for conn,action in zip(self.conns,dicts):conn.send(("step",action))
            output=[self._receive(i) for i in range(self.n)]
        else:output=[e.step(a) for e,a in zip(self.envs,dicts)]
        obs=np.stack([[v[0][a] for a in self.names] for v in output])
        rew=np.array([[v[1][a] for a in self.names] for v in output],np.float32)
        terminated=np.array([all(v[2].values()) for v in output],np.float32)
        truncated=np.array([all(v[3].values()) for v in output],np.float32)
        metrics=[v[4][self.names[0]]["episode_metrics"] for v in output]
        return obs,rew,terminated,truncated,metrics

    def close(self):
        for e in self.envs:e.close()
        for c in self.conns:
            try:c.send(("close",None))
            except (BrokenPipeError,EOFError,OSError):pass
        for p in self.procs:
            p.join(timeout=3)
            if p.is_alive():p.terminate();p.join(timeout=3)
        for c in self.conns:c.close()
