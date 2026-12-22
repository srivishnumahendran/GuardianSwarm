"""Aggregate evaluation with training-seed uncertainty, and generate report figures."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS=["interception_rate","breach_rate","weighted_protection_score","asset_protection_rate",
    "episode_return","mean_interception_seconds","episode_length","collisions","coordination_efficiency",
    "intruder_failure_rate","unresolved_rate","defender_failures","path_length"]


def interval(values):
    x=np.asarray(values,dtype=float);x=x[np.isfinite(x)]
    if len(x)==0:return np.nan,np.nan,np.nan
    mean=float(x.mean())
    if len(x)<2:return mean,np.nan,np.nan
    half=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return mean,mean-half,mean+half


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",nargs="+",required=True)
    p.add_argument("--runs",nargs="*",default=[])
    p.add_argument("--out",default="results/analysis")
    args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    df=pd.concat([pd.read_csv(f) for f in args.input],ignore_index=True)
    # One row per policy label; older result files without the column fall back
    # to the algorithm name.
    if "policy" not in df.columns:df["policy"]=df["algorithm"]
    keys=["policy","scenario","episode_seed"]
    if df.duplicated(keys).any():raise ValueError("Duplicate evaluation episodes. Do not mix repeated tests.")
    if df.groupby("policy").training_steps.nunique().max()>1:
        raise ValueError("Mixed training budgets within a policy; analyze each budget separately.")
    rows=[]
    for (policy,scenario),group in df.groupby(["policy","scenario"]):
        for metric in METRICS:
            # RL replicates = separately trained seeds, not all test episodes pooled.
            is_baseline=(group.training_seed==-1).all()
            sample=group[metric].dropna() if is_baseline else group.groupby("training_seed")[metric].mean().dropna()
            mean,lo,hi=interval(sample)
            rows.append(dict(policy=policy,algorithm=group.algorithm.iloc[0],scenario=scenario,metric=metric,mean=mean,ci95_low=lo,ci95_high=hi,
                independent_units=len(sample),episodes=len(group),uncertainty_unit="test_episode" if is_baseline else "training_seed"))
    summary=pd.DataFrame(rows);summary.to_csv(out/"summary.csv",index=False)
    colors={"ippo":"#4e79a7","mappo":"#59a14f","mansac":"#b07aa1","pursuit":"#f28e2b","random":"#9c9c9c","hover":"#c8b46a"}
    for metric in ["interception_rate","breach_rate","weighted_protection_score","collisions"]:
        sub=summary[summary.metric==metric];pivot=sub.pivot(index="scenario",columns="policy",values="mean")
        fig,ax=plt.subplots(figsize=(12,5),layout="constrained")
        pivot.plot.bar(ax=ax,color=[colors.get(summary[summary.policy==column].algorithm.iloc[0],"#4e79a7") for column in pivot.columns],width=.82)
        for idx,column in enumerate(pivot.columns):
            ci=sub[sub.policy==column].set_index("scenario").reindex(pivot.index)
            y=ci["mean"].to_numpy();err=(ci.ci95_high-ci["mean"]).to_numpy()
            xpos=np.arange(len(pivot.index))-.41+(.82/len(pivot.columns))*(idx+.5)
            valid=np.isfinite(err)
            ax.errorbar(xpos[valid],y[valid],yerr=err[valid],fmt="none",ecolor="#333333",capsize=2,lw=1)
        ax.set_title(metric.replace("_"," ").title()+" · mean and 95% t interval")
        ax.set_ylabel(metric.replace("_"," "));ax.set_xlabel("");ax.tick_params(axis="x",rotation=25)
        ax.spines[["top","right"]].set_visible(False)
        fig.savefig(out/f"{metric}.png",dpi=180);plt.close(fig)
    # Paired effect size: same train seed, same training budget, same held-out episode seed.
    pairs=[]
    for a,b in [("mappo","ippo"),("mansac","ippo"),("mappo","mansac")]:
        left=df[df.algorithm==a];right=df[df.algorithm==b]
        merged=left.merge(right,on=["training_seed","training_steps","scenario","episode_seed"],suffixes=("_a","_b"))
        for scenario,g in merged.groupby("scenario"):
            for metric in ("interception_rate","weighted_protection_score"):
                d=g.assign(difference=g[f"{metric}_a"]-g[f"{metric}_b"]).groupby(["training_seed","policy_a","policy_b"]).difference.mean()
                mean,lo,hi=interval(d)
                pairs.append(dict(comparison=f"{a} minus {b}",scenario=scenario,metric=metric,mean_difference=mean,ci95_low=lo,ci95_high=hi,
                    policy_pairs="; ".join(sorted({f"{x} vs {y}" for x,y in zip(d.index.get_level_values("policy_a"),d.index.get_level_values("policy_b"))})) or "none",
                    training_seed_pairs=len(d)))
    pd.DataFrame(pairs).to_csv(out/"paired_differences.csv",index=False)
    if args.runs:
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout="constrained")
        for path in args.runs:
            path=Path(path);runtime=json.loads((path/"runtime.json").read_text());label=f"{runtime['algorithm']} seed {runtime['seed']}"
            data=pd.read_json(path/"episodes.jsonl",lines=True)
            axes[0].plot(data.step,data.episode_return.rolling(20,min_periods=1).mean(),label=label)
            axes[1].plot(data.step,data.interception_rate.rolling(20,min_periods=1).mean(),label=label)
        for ax,title in zip(axes,["Training return (20-episode rolling mean)","Training interception rate"]):
            ax.set_title(title);ax.set_xlabel("Environment transitions");ax.spines[["top","right"]].set_visible(False);ax.legend(fontsize=7)
        fig.savefig(out/"training_curves.png",dpi=180);plt.close(fig)
    (out/"STATISTICS.md").write_text("# Interpretation\n\nRL intervals use independent training-seed means. Baseline intervals use test episodes. "
        "They describe different sources of variation. One training seed has no training-variance interval. "
        "With three seeds, t intervals are wide and assumption-sensitive; report individual seed results. "
        "Intervals are not clipped to [0,1]. Interception times condition on successful interceptions; absent successes are missing, not zero. "
        "No-breach and asset protection can be high when intruders fail or time out: always report all four intruder outcomes. "
        "Coordination efficiency is a nearest-intruder assignment proxy, not proof of emergent cooperation. "
        "Do not merge smoke and final results, different budgets, or different environment versions.\n")
    print(f"Saved analysis to {out}")


if __name__=="__main__":main()
