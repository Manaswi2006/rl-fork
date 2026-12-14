"""Independent reference-image order sanity check; no output used for training."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .teacher import Teacher
from .queue import TASKS
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="vlm_runs/reference_check")
    a=p.parse_args()
    out=Path(a.output)/time.strftime("%Y%m%d-%H%M%S")
    rows=[]
    for task,env in TASKS.items():
        teacher=Teacher(env,out/task,seed=0)
        clips=[np.repeat(im[None],20,axis=0) for im in teacher.refs]
        for order in (0,1):
            ans=teacher.compare(clips[order],clips[1-order])
            y=None if ans is None else int(ans[0])
            expected=1-order
            row=dict(task=task,order=order,label=y,expected=expected,correct=y==expected)
            rows.append(row); print(row,flush=True)
    (out/"results.json").write_text(json.dumps(rows,indent=2))
    print("Reference-only checks:",sum(r["correct"] for r in rows),"/",len(rows))
    print("Not a held-out trajectory accuracy estimate. No labels were passed to training.")
if __name__=="__main__": main()
