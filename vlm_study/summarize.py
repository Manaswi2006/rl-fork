"""Collect complete full runs and draw real checkpoint curves, not interpolated final-only curves."""
import argparse,json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",help="e.g. vlm_runs/500000steps/full")
    a=p.parse_args()
    root=Path(a.root)
    rows,curves=[],[]
    for path in sorted(root.glob("*px/*/*/result.json")):
        run=path.parent
        if ".failed." in run.name or not (run/"DONE").exists():continue
        r=json.loads(path.read_text())
        size=int(run.parent.parent.name[:-2]);method=run.parent.name;task=run.name.rsplit("_s",1)[0]
        if r["image_size"]!=size or r["steps"]!=int(root.parent.name.replace("steps","")):raise RuntimeError(f"mismatched result {run}")
        meta=dict(size=size,method=method,task=task,seed=r["seed"])
        rows.append({**meta,**{k:r.get(k) for k in ("steps","final_success_rate","final_true_return","wall_hours","teacher_queries","labels_kept","invalid_labels","frm_updates_attempted","frm_updates_accepted")}})
        x=pd.read_csv(run/"eval.csv")
        for k,v in meta.items():x[k]=v
        curves.append(x)
    if not rows:raise SystemExit("No complete runs")
    out=root/"summary";out.mkdir(exist_ok=True)
    df=pd.DataFrame(rows)
    if df.duplicated(["size","method","task","seed"]).any():raise RuntimeError("duplicate seed")
    df.to_csv(out/"seed_results.csv",index=False)
    metrics=["final_success_rate","final_true_return","wall_hours"]
    df.groupby(["size","method","task"])[metrics].agg(["count","mean","std"]).to_csv(out/"seed_averaged.csv")
    c=pd.concat(curves,ignore_index=True)
    c.to_csv(out/"curves_all_seeds.csv",index=False)
    if c.duplicated(["size","method","task","seed","step"]).any():raise RuntimeError("duplicate checkpoints")
    g=c.groupby(["size","method","task","step"])[["success_rate","true_return"]].agg(["count","mean","std"])
    g.columns=["_".join(x) for x in g.columns];g=g.reset_index()
    g.to_csv(out/"curves_averaged.csv",index=False)
    for size,data in g.groupby("size"):
        for metric,label in [("success_rate","Success rate (%)"),("true_return","Environment return")]:
            fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
            for ax,task in zip(axes.flat,["button","hammer","dial","peg"]):
                for method,z in data[data.task==task].groupby("method"):
                    z=z.sort_values("step");x=z.step.to_numpy()/1000;y=z[metric+"_mean"].to_numpy();sd=z[metric+"_std"].to_numpy()
                    line=ax.plot(x,y,label=method)[0];ax.fill_between(x,y-sd,y+sd,alpha=.13,color=line.get_color())
                ax.set(title=task,xlabel="Training steps (k)",ylabel=label);ax.grid(alpha=.2)
                if metric=="success_rate":ax.set_ylim(-5,105)
            handles,labels=axes.flat[0].get_legend_handles_labels()
            if handles:fig.legend(handles,labels,loc="outside upper center",ncol=3)
            fig.suptitle(f"{size}px, available completed seeds: mean and sample SD")
            fig.savefig(out/f"{size}px_{metric}.png",dpi=180);plt.close(fig)
    print("Wrote",out,"from",len(df),"completed runs. Final checkpoint uses 50 episodes; earlier checkpoints use 10.")
if __name__=="__main__":main()
