"""Model-generated numeric FRM refinement using real VLM preferences.

Starts from the released FRM. Every 25k steps until 100k, asks the same local
Qwen model in text mode for four candidate reward functions. Accepts a candidate
only if its ranking agreement on the current preference buffer improves.
This is an adapted implementation, not a byte-identical upstream reproduction.
"""
import ast, json, re
from pathlib import Path
import numpy as np
from .teacher import UP

# Deliberately restricted numeric Python subset; not a general security sandbox.
NP_FUNCS={"array","asarray","clip","tanh","exp","sqrt","square","abs","maximum","minimum","sum","mean","dot","cross","where","concatenate","stack","sign","log","log1p","sin","cos","arctan2","power","isfinite","float32","float64","norm"}
BUILTINS={"float":float,"int":int,"max":max,"min":min,"abs":abs,"len":len,"sum":sum}
ALLOWED=(ast.Module,ast.FunctionDef,ast.arguments,ast.arg,ast.Return,ast.Assign,ast.AnnAssign,ast.AugAssign,ast.If,ast.IfExp,ast.Expr,ast.Constant,ast.Name,ast.Load,ast.Store,ast.BinOp,ast.UnaryOp,ast.BoolOp,ast.Compare,ast.Call,ast.Attribute,ast.Subscript,ast.Slice,ast.Tuple,ast.List,ast.Dict,ast.keyword,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.Pow,ast.Mod,ast.USub,ast.UAdd,ast.And,ast.Or,ast.Not,ast.Eq,ast.NotEq,ast.Lt,ast.LtE,ast.Gt,ast.GtE,ast.Import,ast.alias)
def compile_candidate(raw):
    match=re.search(r"\x60\x60\x60(?:python)?\s*(.*?)\x60\x60\x60",raw,re.S|re.I)
    code=(match[1] if match else raw).strip()
    if len(code)>12000:
        raise ValueError("candidate too long")
    tree=ast.parse(code)
    funcs=[x for x in tree.body if isinstance(x,ast.FunctionDef)]
    if len(funcs)!=1 or funcs[0].name!="reward_function":
        raise ValueError("expected one reward_function")
    f=funcs[0]
    if [x.arg for x in f.args.args]!=["observation","action","target_pos"] or f.decorator_list or f.args.defaults or f.args.kw_defaults or f.args.kwonlyargs or f.args.vararg or f.args.kwarg or f.args.posonlyargs:
        raise ValueError("unexpected signature")
    if any(not isinstance(x,(ast.Import,ast.FunctionDef)) for x in tree.body):
        raise ValueError("unexpected top-level statement")
    for node in ast.walk(tree):
        if not isinstance(node,ALLOWED):
            raise ValueError(f"disallowed {type(node).__name__}")
        if isinstance(node,ast.Name) and ("__" in node.id or (isinstance(node.ctx,ast.Store) and node.id in ("np","reward_function"))):
            raise ValueError("reserved name")
        if isinstance(node,ast.Import) and any(x.name!="numpy" or x.asname!="np" for x in node.names):
            raise ValueError("only import numpy as np")
        if isinstance(node,ast.Attribute):
            root=node.value
            if isinstance(root,ast.Name) and root.id=="np" and (node.attr in NP_FUNCS or node.attr=="linalg"):
                pass
            elif isinstance(root,ast.Attribute) and isinstance(root.value,ast.Name) and root.value.id=="np" and root.attr=="linalg" and node.attr=="norm":
                pass
            else:
                raise ValueError("disallowed attribute")
        if isinstance(node,ast.Call):
            if isinstance(node.func,ast.Name) and node.func.id not in BUILTINS:
                raise ValueError("disallowed call")
            if not isinstance(node.func,(ast.Name,ast.Attribute)):
                raise ValueError("disallowed call type")
        if isinstance(node,ast.Constant) and isinstance(node.value,(int,float)) and abs(node.value)>1e6:
            raise ValueError("large numeric literal")
    tree.body=[x for x in tree.body if not isinstance(x,ast.Import)]
    scope={"__builtins__":BUILTINS,"np":np}
    exec(compile(tree,"<numeric-frm>","exec"),scope)
    return scope["reward_function"],code

def reward(fn,obs,act,goal):
    r, components=fn(obs.copy(),act.copy(),goal.copy())
    r=float(r)
    if not np.isfinite(r):
        raise ValueError("non-finite reward")
    if not isinstance(components,dict) or any(not isinstance(k,str) or not np.isfinite(float(v)) for k,v in components.items()):
        raise ValueError("expected finite scalar component dictionary")
    return float(np.clip(r,-1,1))

class DynamicFRM:
    def __init__(self,runner):
        self.r=runner
        self.dir=Path(runner.run_dir)/"frm_refinement"
        self.dir.mkdir(exist_ok=True)
        self.current_code=(UP/"envs/frm_code"/(runner.cfg.env.replace("-","_").lower()+"_frm.py")).read_text()
        self.env_info=(UP/"envs/env_info"/(runner.cfg.env.lower()+"_info.py")).read_text()
        self.accepted=0
        self.attempts=0

    def alignment(self,fn):
        rrm=self.r.RRM
        n=rrm.capacity if rrm.buffer_full else rrm.buffer_index
        if not n:
            raise RuntimeError("no VLM preferences for FRM refinement")
        ds=rrm.ds
        pred=[]
        for clips in (rrm.buffer_frm1[:n],rrm.buffer_frm2[:n]):
            totals=[]
            for clip in clips:
                totals.append(sum(reward(fn,x[:ds-3],x[ds:],x[ds-3:ds]) for x in clip))
            pred.append(np.asarray(totals))
        labels=rrm.buffer_label[:n].reshape(-1)
        return float(np.mean((pred[1]>pred[0])==labels))

    def update(self):
        r=self.r
        self.attempts+=1
        current=self.alignment(r.FRM)
        best=current
        best_fn,best_code=None,None
        # Match original policy feedback: logged task scores and component statistics.
        feedback=r.frm_history[-100:]
        task=r.RRM.client.task
        prompt=f"""Task: {task}
Robot environment specification:
{self.env_info}

Current reward function:
{self.current_code}

Recent policy feedback (episode success and FRM component sums):
{json.dumps(feedback)}

Current agreement with collected visual preferences: {current:.4f}.
Write a better Python reward_function(observation, action, target_pos).
Return (finite scalar reward, dictionary of numeric component scores).
Only use numeric numpy operations, scalar math, indexing and if-statements.
No loops, other functions, imports other than numpy as np, file access, or state mutation.
Return only the Python function, optionally in a python code fence.
"""
        records=[]
        for i in range(int(r.cfg.frm_candidates)):
            raw=r.RRM.client.chat([{"role":"system","content":"You are a robot reinforcement-learning reward engineer."},{"role":"user","content":prompt}],temperature=0.7,max_tokens=1800)
            rec={"candidate":i,"response":raw}
            try:
                fn,code=compile_candidate(raw)
                score=self.alignment(fn)
                rec["alignment"]=score
                if score>best:
                    # Validate entire replay before accepting; avoid partial relabel on error.
                    n=len(r.replay)
                    vals=np.array([reward(fn,r.replay.next_obses[j],r.replay.actions[j],r.goal_history[j]) for j in range(n)],dtype=np.float32)
                    best,best_fn,best_code,best_values=score,fn,code,vals
            except Exception as e:
                rec["rejected"]=str(e)
            records.append(rec)
        if best_fn is not None:
            r.FRM=best_fn
            self.current_code=best_code
            self.accepted+=1
            n=len(r.replay)
            r.replay.rewards_frm[:n,0]=best_values
            r.replay.rewards[:n]=(1-r.alpha)*r.replay.rewards_frm[:n]+r.alpha*r.replay.rewards_rrm[:n]
            (self.dir/f"{r.step}_accepted.py").write_text(best_code+"\n")
        (self.dir/f"{r.step}.json").write_text(json.dumps(dict(step=r.step,model=r.RRM.client.model,prompt=prompt,old_alignment=current,best_alignment=best,accepted=best_fn is not None,candidates=records),indent=2))
        print(f"FRM refinement step={r.step} alignment={current:.3f}->{best:.3f} accepted={best_fn is not None}",flush=True)
