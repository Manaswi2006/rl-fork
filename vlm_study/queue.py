"""Sequential real-Qwen queue. One training GPU and one dedicated inference GPU."""
import argparse, fcntl, itertools, json, os, shutil, signal, subprocess, sys, time
from pathlib import Path
from urllib.request import urlopen

REPO=Path(__file__).resolve().parents[1]
TASKS={"button":"metaworld_button-press-topdown-v2","hammer":"metaworld_hammer-v2","dial":"metaworld_dial-turn-v2","peg":"metaworld_peg-insert-side-v2"}
METHODS={"core_static":("core","none","static"),"core_dynamic":("core","none","dynamic"),"outcome_sparse":("ext","outcome","static"),"rrm_only":("rrm_only","none","static"),"env_dense":("env_dense","none","static"),"env_sparse":("env_sparse","none","static")}
LEARNED=set(list(METHODS)[:4])

def ram_gib():
    host=next(int(x.split()[1])*1024 for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
    for lim,used in [("/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory.current"),("/sys/fs/cgroup/memory/memory.limit_in_bytes","/sys/fs/cgroup/memory/memory.usage_in_bytes")]:
        try:
            limit=int(Path(lim).read_text())
            usage=int(Path(used).read_text())
            stats=dict(x.split() for x in (Path(used).parent/"memory.stat").read_text().splitlines())
            host=min(host,max(0,limit-max(0,usage-int(stats.get("total_inactive_file",stats.get("inactive_file","0"))))))
        except (ValueError,OSError): pass
    return host/2**30

def gpu_free(index):
    out=subprocess.check_output(["nvidia-smi","-i",str(index),"--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
    return int(out.strip())/1024

def done(path,job,steps):
    if not (path/"DONE").is_file(): return False
    r=json.loads((path/"result.json").read_text())
    method,task,seed,size=job
    expected,ext,frm=METHODS[method]
    if (r["steps"],r["seed"],r["env"],r["method"],r["ext"],r["frm_mode"],r["image_size"])!=(steps,seed,TASKS[task],expected,ext,frm,size):
        raise RuntimeError(f"mismatched DONE marker: {path}")
    if method in LEARNED and (r["teacher"]!="Qwen3-VL" or r["labels_kept"]<=0):
        raise RuntimeError(f"not a real-VLM run: {path}")
    if method in LEARNED and r.get("rrm_activation_step") is None:
        raise RuntimeError(f"RRM never activated: {path}")
    if method=="core_dynamic" and r.get("frm_updates_attempted",0)<1:
        raise RuntimeError(f"Dynamic FRM never attempted: {path}")
    return True

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--suite",choices=["main","resolution","all","smoke"],default="all")
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--egl-device",type=int)
    p.add_argument("--vlm-gpu",type=int,default=1)
    p.add_argument("--steps",type=int,default=500000)
    p.add_argument("--tasks",nargs="+",choices=TASKS,default=list(TASKS))
    p.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    p.add_argument("--output",default=str(REPO/"vlm_runs"))
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    if a.gpu==a.vlm_gpu or a.steps<=20000 or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0:
        p.error("separate GPUs, steps >20k, unique nonnegative seeds required")
    steps=6000 if a.suite=="smoke" else a.steps
    if a.suite=="smoke":
        jobs=[(m,"button",0,300) for m in ("core_static","outcome_sparse","core_dynamic")]
    else:
        jobs=[]
        for size in ([128,300] if a.suite=="all" else [300] if a.suite=="main" else [128]):
            for t,s,m in itertools.product(a.tasks,a.seeds,a.methods):
                if size==128 and m not in LEARNED: continue
                jobs.append((m,t,s,size))
    if not jobs: p.error("empty queue")
    root=Path(a.output).expanduser().resolve()/f"{steps}steps"/("smoke" if a.suite=="smoke" else "full")
    for m,t,s,z in jobs: print(f"{z}px {t} {m} seed={s}",flush=True)
    print(f"{len(jobs)} runs; {steps} steps each; training GPU {a.gpu}, VLM GPU {a.vlm_gpu}",flush=True)
    if a.dry_run: return
    root.mkdir(parents=True,exist_ok=True)
    lockdir=Path.home()/".cache/rl-fork/locks"
    lockdir.mkdir(parents=True,exist_ok=True)
    lock=(lockdir/f"train_gpu{a.gpu}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env=os.environ.copy()
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=str(a.gpu),MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",MUJOCO_EGL_DEVICE_ID=str(a.gpu if a.egl_device is None else a.egl_device),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",TORCH_NUM_THREADS="1",PYTHONUNBUFFERED="1",MPLBACKEND="Agg")
    env.setdefault("VLM_URL","http://127.0.0.1:8000/v1")
    env.setdefault("VLM_MODEL","qwen3vl8b")
    if not env.get("VLM_SNAPSHOT_PATH"):
        raise RuntimeError("Use vlm_study/start.sh or set VLM_SNAPSHOT_PATH to the actual immutable model snapshot path.")
    with urlopen(env["VLM_URL"].rstrip("/")+"/models",timeout=60) as f:
        models=json.load(f)
    if env["VLM_MODEL"] not in [x["id"] for x in models["data"]]:
        raise RuntimeError("expected Qwen server model is not available")
    subprocess.check_call([sys.executable,"-c","import torch; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name(0)); torch.ones(1,device='cuda')"],env=env)
    env.setdefault("RL_CUDA_FRACTION","0.25")
    env.setdefault("RRM_MICROBATCH","2")
    manifest={"rrm_microbatch":env["RRM_MICROBATCH"],"rl_cuda_fraction":env["RL_CUDA_FRACTION"],"suite":a.suite,"steps":steps,"jobs":jobs,"gpu":a.gpu,"vlm_gpu":a.vlm_gpu,"server_models":models,"git_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),"upstream_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO/"experimentation/upstream/CoRe",text=True).strip(),"model_path":env.get("VLM_SNAPSHOT_PATH")}
    stamp=time.strftime("%Y%m%d-%H%M%S")
    (root/f"queue_{stamp}.json").write_text(json.dumps(manifest,indent=2))
    min_disk=float(env.get("MIN_FREE_DISK_GIB","5"))
    for job in jobs:
        m,t,s,z=job
        rd=root/f"{z}px"/m/f"{t}_s{s}"
        if done(rd,job,steps):
            old=json.loads((rd/"launch.json").read_text())["manifest"]
            for key in ("git_commit","upstream_commit","model_path","rrm_microbatch","rl_cuda_fraction"):
                if old[key]!=manifest[key]:
                    raise RuntimeError(f"Completed run provenance mismatch ({key}): {rd}; use a new output directory.")
            print("SKIP verified",rd,flush=True)
            continue
        # 300px replay: 54 GB, trajectory cache: 13.5 GB, preference images: 5.4 GB.
        need=(18 if a.suite=="smoke" else (90 if z==300 else 25)) if m in LEARNED else 8
        if ram_gib()<need or gpu_free(a.gpu)<(10 if m in LEARNED else 8):
            raise RuntimeError(f"Resource gate: need {need} GiB available RAM and sufficient GPU memory; now RAM={ram_gib():.1f}, GPU={gpu_free(a.gpu):.1f}. No process was killed.")
        if shutil.disk_usage(root).free<min_disk*2**30:
            raise RuntimeError(f"Disk safety floor: less than {min_disk:g} GiB free")
        if rd.exists():
            rd.rename(rd.with_name(rd.name+".failed."+time.strftime("%Y%m%d-%H%M%S")))
        rd.mkdir(parents=True)
        method,ext,frm=METHODS[m]
        overrides=dict(method=method,ext_name=ext,frm_mode=frm,env=TASKS[t],seed=s,image_size=z,run_dir=str(rd),run_id=f"{m}_{t}_s{s}_{z}",num_train_steps=steps)
        if a.suite=="smoke":
            overrides.update(num_seed_steps=500,num_pre_steps=1000,num_interact=500,replay_buffer_capacity=6000,max_feedback=90,RRM_batch=10,min_first_labels=1,eval_frequency=1500,num_eval_episodes=2,num_final_eval_episodes=2,diag_episodes=0,frm_align_step=2000,frm_align_max_steps=4000,frm_candidates=1)
        cmd=[sys.executable,"-u","-m","vlm_study.train",*[f"{k}={v}" for k,v in overrides.items()]]
        (rd/"launch.json").write_text(json.dumps({"command":cmd,"manifest":manifest},indent=2))
        print("START",rd,flush=True)
        with (rd/"stdout.log").open("w",buffering=1) as log:
            proc=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while proc.poll() is None:
                    time.sleep(15)
                    if shutil.disk_usage(root).free<min_disk*2**30:
                        raise RuntimeError(f"Disk safety floor: less than {min_disk:g} GiB free; stopping our run only")
                    if ram_gib()<3:
                        raise RuntimeError("Available RAM below 3 GiB")
                    if gpu_free(a.gpu)<1:
                        raise RuntimeError("Shared GPU free VRAM below 1 GiB; stopping our process only")
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try: proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        if proc.returncode!=0 or not done(rd,job,steps):
            raise RuntimeError(f"FAILED {rd}; inspect stdout.log. Queue stopped, no silent fallback.")
        print("DONE",rd,flush=True)
    print("QUEUE COMPLETE",flush=True)

if __name__=="__main__":
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    main()
