#!/usr/bin/env python3
"""Run one 200k_fill queue using one explicitly assigned physical GPU.
Uses separate output directories, saves only this queue, and preserves partial logs.
No mid-run resume: the upstream training code only saves final model checkpoints.
"""
import argparse, fcntl, json, os, pathlib, shutil, signal, subprocess, sys, time, zipfile
P = pathlib.Path
KIT = P(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("queue")
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--parallel", type=int, default=1)
ap.add_argument("--limit", type=int, default=0, help="maximum new jobs this invocation; 0 = all")
ap.add_argument("--minutes", type=int, default=None, help="wall-clock budget after setup; Kaggle default 600")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--egl-device", type=int, default=None, help="physical EGL device index, if different from GPU")
a = ap.parse_args()
if a.parallel < 1 or a.limit < 0 or a.gpu < 0 or (a.minutes is not None and a.minutes < 1):
    ap.error("invalid GPU, parallel, limit or minutes")
kaggle = P("/kaggle/working").is_dir()
work = P(os.environ.get("WORK", "/kaggle/working/rl200k_fill" if kaggle else str(P.home()/"rl200k_fill"))).resolve()
exp = work/"rl-oracle-testing"/"experimentation"
py = work/"venv"/"bin"/"python"
if not py.is_file(): sys.exit("Run setup.sh first.")
queue = P(a.queue).stem
qfile = KIT/"jobs"/(queue+".txt")
if not qfile.is_file(): sys.exit(f"Unknown queue: {queue}")
lines = [l.split() for l in qfile.read_text().splitlines() if l.strip()]
if not lines: sys.exit("Empty queue")
for l in lines:
    if not l[0].startswith("runs/stage200k_fill/") or "num_train_steps=200000" not in l or "num_final_eval_episodes=50" not in l:
        sys.exit(f"Invalid job line: {l}")
heavy = any(not any(x in ("method=env_dense","method=env_sparse") for x in l) for l in lines)
env = os.environ.copy()
env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(a.gpu),
           PYTHONPATH=str(exp), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TORCH_NUM_THREADS="1")
env.setdefault("MUJOCO_GL","egl")
env["PYOPENGL_PLATFORM"]=env["MUJOCO_GL"]
# Headless training: ignore the notebook-only Matplotlib backend.
env["MPLBACKEND"]="Agg"
if env["MUJOCO_GL"]=="egl":
    env["MUJOCO_EGL_DEVICE_ID"]=str(a.gpu if a.egl_device is None else a.egl_device)
def available():
    m = next(int(x.split()[1])*1024 for x in P("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
    for lim,used in [("/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory.current"),
                     ("/sys/fs/cgroup/memory/memory.limit_in_bytes","/sys/fs/cgroup/memory/memory.usage_in_bytes")]:
        try:
            limit=int(P(lim).read_text())
            usage=int(P(used).read_text())
            # Inactive file cache is ordinarily reclaimable under cgroup pressure.
            # Bound the estimate by host MemAvailable as well as the cgroup limit.
            stats=dict(x.split() for x in (P(used).parent/"memory.stat").read_text().splitlines())
            cache=int(stats.get("total_inactive_file",stats.get("inactive_file","0")))
            m=min(m,max(0,limit-max(0,usage-cache)))
        except (ValueError,OSError): pass
    return m/2**30
ram=available()
reserve=2 if a.smoke else 4
per_run=3 if a.smoke else (16 if heavy else 3)
cap=min(a.parallel,max(0,int((ram-reserve)/per_run)),max(1,len(os.sched_getaffinity(0))//2))
if cap < 1: sys.exit(f"Insufficient available RAM: {ram:.1f} GiB; need about {reserve+per_run} GiB for this {'smoke test' if a.smoke else 'full run'}. Use a larger-memory session or free your own unused processes.")
print(f"[200k_fill] {queue}: {len(lines)} jobs | requested {a.parallel}, using {cap} | RAM available {ram:.1f} GiB",flush=True)
probe = subprocess.check_output([str(py),"-c","import torch; assert torch.cuda.is_available(); assert torch.__version__.startswith('2.5.1') and torch.version.cuda=='12.4'; x=torch.ones((1,3,16,16),device='cuda'); w=torch.ones((4,3,3,3),device='cuda'); assert torch.nn.functional.conv2d(x,w).sum().item()>0; torch.cuda.synchronize(); print(torch.__version__,torch.cuda.get_device_name(0))"],env=env,text=True).strip()
print("[200k_fill] CUDA test OK:",probe,flush=True)
metadata={"queue":queue,"torch_gpu":probe,"physical_gpu":a.gpu,"egl_device":env.get("MUJOCO_EGL_DEVICE_ID"),"render_backend":env["MUJOCO_GL"],"parallel":cap,"available_ram_gib":ram,
          "training_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=exp,text=True).strip(),
          "kit_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=KIT,text=True).strip()}
if a.smoke:
    lines=lines[:1]
    for l in lines:
        l[0]=l[0].replace("runs/stage200k_fill/","runs_smoke/stage200k_fill/")
        overrides=dict(num_train_steps=3000,replay_buffer_capacity=4000,num_seed_steps=500,num_pre_steps=1000,num_interact=500,eval_frequency=1500,num_final_eval_episodes=2,max_feedback=60,diag_episodes=2)
        l[1:]=[x for x in l[1:] if x.split("=")[0] not in overrides]+[f"{k}={v}" for k,v in overrides.items()]
    cap=1
def done(l):
    rd=exp/l[0]
    if not (rd/"DONE").is_file(): return False
    try:
        result=json.loads((rd/"result.json").read_text())
        return result.get("steps")== (3000 if a.smoke else 200000)
    except (OSError,ValueError): return False
def archive():
    if a.smoke: return
    target=work/f"results200k_{queue}.zip"
    tmp=target.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        z.writestr("queue_manifest.json",json.dumps({**metadata,"completed":[l[0] for l in lines if done(l)],"requested_jobs":[" ".join(l) for l in lines]},indent=2))
        for l in lines:
            rd=exp/l[0]
            if not rd.is_dir(): continue
            # Never copy live/incomplete checkpoints as final results.
            if done(l):
                fs=rd.rglob("*")
            else:
                fs=[rd/n for n in ("stdout.log","cfg.yaml","train.csv","eval.csv")]
            for f in fs:
                if f.is_file() and f.name != ".run.lock":
                    try: z.write(f,str(f.relative_to(exp)))
                    except FileNotFoundError: pass
    tmp.replace(target)
    print("[200k_fill] saved",target,flush=True)
pending=[l for l in lines if not done(l)]
if a.limit: pending=pending[:a.limit]
minutes=a.minutes if a.minutes is not None else (600 if kaggle else None)
deadline=time.monotonic()+60*minutes if minutes else float("inf")
running=[]; attempts=0; durations=[]; last=0
def stop(signum,frame):
    raise KeyboardInterrupt
signal.signal(signal.SIGTERM,stop)
def end_process(p):
    if p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try: p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL);p.wait()
try:
    while pending or running:
        now=time.monotonic()
        if now>=deadline: print("[200k_fill] time budget reached",flush=True);break
        for p,l,start,log,lock in running[:]:
            if p.poll() is not None:
                log.close();lock.close();running.remove((p,l,start,log,lock))
                ok=done(l)
                if ok: durations.append(time.monotonic()-start)
                print(f"[200k_fill] {'DONE' if ok else 'FAILED'} {l[0]} exit={p.returncode} minutes={(time.monotonic()-start)/60:.1f}",flush=True)
                archive()
        while pending and len(running)<cap:
            if durations and deadline-time.monotonic()<max(durations)*1.1:
                print("[200k_fill] too little session time for another measured-length run",flush=True)
                pending.clear();break
            # Do not start a new heavy process if the live RAM budget has collapsed.
            # Existing processes grow over time; cap was computed before the first launch.
            if available() < (18 if heavy and not a.smoke else 4):
                if not running: pending.clear()
                break
            l=pending.pop(0); rd=exp/l[0];rd.mkdir(parents=True,exist_ok=True)
            lock=open(rd/".run.lock","a")
            try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close();print("[200k_fill] already running",l[0],flush=True);continue
            if done(l): lock.close();continue
            if (rd/"DONE").exists(): lock.close();sys.exit(f"Invalid DONE marker in {rd}; inspect before rerunning")
            log=open(rd/"stdout.log","a",buffering=1)
            log.write(f"\n--- new attempt {time.ctime()} ---\n")
            (rd/"runtime.json").write_text(json.dumps(metadata,indent=2))
            cmd=[str(py),"-m","src.common.core_train",f"run_dir={l[0]}",f"run_id={rd.name}","device=cuda",*l[1:]]
            try: p=subprocess.Popen(cmd,cwd=exp,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            except Exception: log.close();lock.close();raise
            running.append((p,l,time.monotonic(),log,lock)); attempts+=1
            print("[200k_fill] started",l[0],"pid",p.pid,flush=True)
            time.sleep(3)
        if time.monotonic()-last>60:
            print(f"[200k_fill] {sum(done(l) for l in lines)}/{len(lines)} complete | RAM available {available():.1f} GiB",flush=True)
            for p,l,start,log,lock in running:
                try:
                    with (exp/l[0]/"stdout.log").open("rb") as f:
                        f.seek(max(0,f.seek(0,2)-4096));tail=f.read().decode(errors="replace").splitlines()
                    progress=[x for x in tail if " eval SR " in x]
                    if progress: print(progress[-1],flush=True)
                except OSError: pass
            last=time.monotonic()
        if running or pending: time.sleep(5)
except KeyboardInterrupt:
    print("[200k_fill] interrupted; saving partial output",flush=True)
finally:
    for p,l,start,log,lock in running:
        end_process(p);log.close();lock.close()
    archive()
    print(f"[200k_fill] {sum(done(l) for l in lines)}/{len(lines)} complete; {attempts} new attempts",flush=True)
if not all(done(l) for l in lines): sys.exit(1)
