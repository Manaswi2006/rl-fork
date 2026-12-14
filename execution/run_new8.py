#!/usr/bin/env python3
"""Dispatch independent 500k jobs on an explicitly allocated Linux NVIDIA host.
One experiment per GPU, shared RAM reservations, no changes to existing runner.
"""
import argparse, fcntl, json, os, pathlib, shutil, signal, subprocess, sys, time
P=pathlib.Path
KIT=P(__file__).resolve().parent
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument("--gpus",default="0,1,2,3,4,5,6,7",help="authorized physical nvidia-smi GPU indices")
ap.add_argument("--include-kaggle",action="store_true",help="also restart four original Kaggle seeds; not checkpoint resume")
ap.add_argument("--max-parallel",type=int,default=8)
ap.add_argument("--reserve-gib",type=int,default=16)
ap.add_argument("--plan",action="store_true",help="list jobs without launching")
a=ap.parse_args()
try:
    gpus=[int(x) for x in a.gpus.split(",")]
    assert gpus and min(gpus)>=0 and len(set(gpus))==len(gpus)
    assert a.max_parallel>0 and a.reserve_gib>=12
except (ValueError,AssertionError):
    ap.error("invalid GPU list, parallelism or reserve (minimum 12 GiB)")
work=P(os.environ.get("WORK",str(P.home()/"rl500k"))).resolve()
exp=work/"rl-oracle-testing"/"experimentation"
def read(name):
    return [s for s in (KIT/"jobs500k"/(name+".txt")).read_text().splitlines() if s.strip()]
jobs=(read("new8_kaggle") if a.include_kaggle else [])+read("new8_remaining")
def path(line): return line.split()[0]
def cost(line): return 4 if any(t in line.split() for t in ("method=env_sparse","method=env_dense")) else 16
assert len({path(s) for s in jobs})==len(jobs)
def done(line):
    d=exp/path(line)
    try: return (d/"DONE").is_file() and json.loads((d/"result.json").read_text()).get("steps")==500000
    except (OSError,ValueError): return False
if a.plan:
    for i,line in enumerate(jobs,1): print(f"{i:02d} {path(line)} | {cost(line)} GiB reserve | {'DONE' if done(line) else 'pending'}")
    print(f"{len(jobs)} jobs; {sum(done(x) for x in jobs)} already complete")
    sys.exit(0)
if not (work/"venv/bin/python").is_file(): sys.exit("Run setup500k.sh with the same WORK first.")
# Existing runner selects physical GPU indices. Never expand a scheduler's allocation.
visible=os.environ.get("CUDA_VISIBLE_DEVICES")
if visible is not None:
    try: allowed={int(x) for x in visible.split(",")}
    except ValueError: sys.exit("CUDA_VISIBLE_DEVICES is not a numeric physical-index list. Ask cluster admin for correct mapping before running.")
    if not set(gpus)<=allowed: sys.exit("Requested GPUs are outside CUDA_VISIBLE_DEVICES allocation.")
def ram():
    m=next(int(x.split()[1])*1024 for x in P("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
    for lim,used in [("/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory.current"),("/sys/fs/cgroup/memory/memory.limit_in_bytes","/sys/fs/cgroup/memory/memory.usage_in_bytes")]:
        try:
            limit=int(P(lim).read_text()); usage=int(P(used).read_text())
            stats=dict(x.split() for x in (P(used).parent/"memory.stat").read_text().splitlines())
            cache=int(stats.get("total_inactive_file",stats.get("inactive_file","0")))
            m=min(m,max(0,limit-max(0,usage-cache)))
        except (OSError,ValueError): pass
    return m/2**30
def gpuinfo():
    s=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True)
    out={}
    for line in s.splitlines():
        fields=[x.strip() for x in line.split(",")]
        try: out[int(fields[0])]=(int(fields[1]),int(fields[2]))
        except (IndexError,ValueError): pass
    return out
if not set(gpus)<=set(gpuinfo()): sys.exit("Some requested GPU indices cannot be queried; check nvidia-smi.")
work.mkdir(parents=True,exist_ok=True)
lock=open(work/".new8_scheduler.lock","a")
try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError: sys.exit("Another new8 scheduler is already running in this WORK.")
logs=work/"new8_logs"; logs.mkdir(exist_ok=True)
budget=max(0,ram()-a.reserve_gib)
cap=min(a.max_parallel,len(gpus),max(1,len(os.sched_getaffinity(0))//2))
pending=[s for s in jobs if not done(s)]
running={}; failed=[]; draining=False
def stop(sig,frame):
    global draining
    draining=True
    print("[new8] draining active jobs; no more launches",flush=True)
signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGINT,stop)
print(f"[new8] {len(jobs)} jobs, {len(pending)} pending | GPUs {gpus} | max slots {cap} | RAM budget {budget:.1f} GiB + {a.reserve_gib} GiB headroom",flush=True)
last=0; idle_since=None
while pending or running:
    for gpu,(p,line,fh) in list(running.items()):
        if p.poll() is None: continue
        fh.close(); del running[gpu]
        if not done(line): failed.append(path(line))
        print(f"[new8] {'DONE' if done(line) else 'FAILED'} GPU {gpu} {path(line)} exit={p.returncode}",flush=True)
    if draining and not running: break
    if not draining and pending and len(running)<cap:
        info=gpuinfo()
        for gpu in gpus:
            if draining or not pending or len(running)>=cap: break
            if gpu in running or gpu not in info or info[gpu][0]<4096 or info[gpu][1]>15: continue
            reserved=sum(cost(x[1]) for x in running.values())
            line=pending[0]
            if done(line): pending.pop(0); continue
            if reserved+cost(line)>budget or ram()<a.reserve_gib+cost(line): break
            if shutil.disk_usage(work).free<10*2**30:
                print("[new8] disk free <10 GiB; no further launches",flush=True); draining=True; break
            pending.pop(0)
            name="new8job_"+path(line).split("/")[-2]+"_"+path(line).split("/")[-1]
            (KIT/"jobs500k"/(name+".txt")).write_text(line+"\n")
            fh=open(logs/(name+".log"),"a",buffering=1)
            try:
                p=subprocess.Popen([sys.executable,str(KIT/"run500k.py"),name,"--gpu",str(gpu),"--parallel","1","--limit","1"],cwd=work,env={**os.environ,"WORK":str(work)},stdout=fh,stderr=subprocess.STDOUT,start_new_session=True)
            except OSError:
                fh.close(); failed.append(path(line)); raise
            running[gpu]=(p,line,fh)
            print(f"[new8] START GPU {gpu} {path(line)} pid={p.pid}",flush=True)
    now=time.monotonic()
    if now-last>=60:
        print(f"[new8] {sum(done(s) for s in jobs)}/{len(jobs)} complete | {len(running)} active | {len(pending)} pending | {len(failed)} failed | RAM {ram():.1f} GiB",flush=True)
        for gpu,(_,line,_) in running.items():
            try:
                with (exp/path(line)/"stdout.log").open("rb") as f:
                    f.seek(max(0,f.seek(0,2)-8192))
                    rows=[x for x in f.read().decode(errors="replace").splitlines() if " eval SR " in x]
                if rows: print(f"[GPU {gpu} {path(line)}] {rows[-1]}",flush=True)
            except OSError: pass
        last=now
    if pending and not running and not draining:
        if idle_since is None: idle_since=now
        if now-idle_since>=120:
            print("[new8] no eligible slot for 120s; check RAM, disk and allocated GPU activity; rerun to resume pending jobs",flush=True); break
    else: idle_since=None
    if running or pending: time.sleep(5)
print(f"[new8] FINISHED {sum(done(s) for s in jobs)}/{len(jobs)} complete; failed={failed}; not started={len(pending)}",flush=True)
sys.exit(0 if all(done(s) for s in jobs) else 1)
