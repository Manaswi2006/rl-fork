"""Opt-in parallel 128px night queue; no training algorithm changes.

Run from repository root with the existing RL venv:
  python -B -m vlm_study.night_gpu0 --check
  python -B -u -m vlm_study.night_gpu0 --switch
The old queue is drained, its entire runs tree is copied and verified, then
the same local Qwen server is restarted. No existing DONE run is overwritten.
"""
import argparse
import fcntl
import filecmp
import itertools
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

from .queue import REPO, TASKS, METHODS, LEARNED, ram_gib, gpu_free, done

HOME = Path.home()
STORAGE = HOME / "rl-fork-qwen-lite"
RUNS = STORAGE / "runs"
ROOT = RUNS / "500000steps/full"
FLOOR = 120
STEPS = 500000
JOBS = [(m,t,s,128) for t,s,m in itertools.product(TASKS,range(3),METHODS) if m in LEARNED]
SELF = "vlm_study/night_gpu0.py"

def say(*a):
    print(*a, flush=True)

def git(*args, cwd=REPO):
    return subprocess.check_output(["git",*args],cwd=cwd,text=True).strip()

def free_disk():
    return shutil.disk_usage(STORAGE).free / 2**30

def state(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return None

def live(pid):
    return state(pid) not in (None,"Z")

def argv(pid):
    try:
        return [os.fsdecode(x) for x in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if x]
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return []

def environ(pid):
    return dict(os.fsdecode(x).split("=",1) for x in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0") if b"=" in x)

def owned():
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                if p.stat().st_uid == os.getuid():
                    yield int(p.name)
            except FileNotFoundError:
                pass

def children(pid):
    try:
        return sorted({int(x) for p in Path(f"/proc/{pid}/task").glob("*/children") for x in p.read_text().split() if live(int(x))})
    except FileNotFoundError:
        return []

def opt(a,k):
    return a[a.index(k)+1] if k in a and a.index(k)+1<len(a) else None

def locate():
    qs=[]
    for p in owned():
        a=argv(p)
        if "vlm_study.queue" in a and opt(a,"--suite")=="all" and opt(a,"--gpu")=="1":
            if opt(a,"--output") and Path(opt(a,"--output")).resolve()==RUNS.resolve():
                qs.append(p)
    if len(qs)!=1:
        raise RuntimeError(f"Expected exactly one original GPU1 all-suite queue; found {qs}. No switch.")
    q=qs[0]
    e=environ(q)
    if e.get("VLM_URL")!="http://127.0.0.1:8000/v1" or not e.get("VLM_SNAPSHOT_PATH"):
        raise RuntimeError("Unexpected original inference configuration")
    parent=int(Path(f"/proc/{q}/stat").read_text().rsplit(")",1)[1].split()[1])
    servers=[]
    for p in children(parent):
        a=argv(p)
        if a and Path(a[0]).name=="llama-server" and opt(a,"--port")=="8000":
            servers.append(p)
    if len(servers)!=1:
        raise RuntimeError(f"Expected one Qwen server owned by original launcher; found {servers}")
    v=servers[0]
    a=argv(v)
    ve=environ(v)
    if opt(a,"-c")!="32768" or opt(a,"-np")!="1" or ve.get("CUDA_VISIBLE_DEVICES")!="0":
        raise RuntimeError("Expected existing GPU0 Qwen with 32k context and one slot")
    return q,v,e,a,ve,os.readlink(f"/proc/{v}/cwd")

def rd_for(job):
    m,t,s,z=job
    return ROOT/f"{z}px"/m/f"{t}_s{s}"

def same_training_commit(old,new):
    # The only permitted tracked difference is this additive scheduler.
    if old==new:
        return True
    return not git("diff","--name-only",old,new,"--",".",f":(exclude){SELF}")

def validate(e):
    if git("status","--porcelain","--untracked-files=no"):
        raise RuntimeError("Tracked repo modifications present; refusing to mix provenance")
    head=git("rev-parse","HEAD")
    upstream=git("rev-parse","HEAD",cwd=REPO/"experimentation/upstream/CoRe")
    if git("status","--porcelain","--untracked-files=no",cwd=REPO/"experimentation/upstream/CoRe"):
        raise RuntimeError("Upstream tracked files modified")
    pending=[]
    for job in JOBS:
        rd=rd_for(job)
        if done(rd,job,STEPS):
            old=json.loads((rd/"launch.json").read_text())["manifest"]
            if not same_training_commit(old["git_commit"],head):
                raise RuntimeError(f"Training-code provenance mismatch: {rd}")
            if old["upstream_commit"]!=upstream or old["model_path"]!=e["VLM_SNAPSHOT_PATH"] or str(old["rrm_microbatch"])!="2":
                raise RuntimeError(f"Model/upstream/microbatch provenance mismatch: {rd}")
        else:
            pending.append(job)
    return head,upstream,pending

def backup_size():
    return int(subprocess.check_output(["du","-sb",str(RUNS)],text=True).split()[0])/2**30

def backup():
    need=backup_size()
    if free_disk()<FLOOR+need+1:
        raise RuntimeError(f"Backup needs up to {need:.2f} GiB plus 1 GiB margin above {FLOOR} GiB reserve; no switch")
    dest=STORAGE/"backups"/time.strftime("pre_gpu0_%Y%m%d-%H%M%S")
    dest.mkdir(parents=True,exist_ok=False)
    say("BACKUP START",dest)
    subprocess.run(["cp","-a","--reflink=auto",str(RUNS),str(dest/"runs")],check=True)
    log=REPO/"lite_queue_ctx32k.log"
    if log.exists():
        shutil.copy2(log,dest/log.name)
    # Verify every regular source file byte for byte and preserve symlinks.
    count=0
    for p in RUNS.rglob("*"):
        other=dest/"runs"/p.relative_to(RUNS)
        if p.is_symlink():
            if not other.is_symlink() or os.readlink(p)!=os.readlink(other):
                raise RuntimeError(f"Backup symlink mismatch: {p}")
        elif p.is_file():
            if not other.is_file() or not filecmp.cmp(p,other,shallow=False):
                raise RuntimeError(f"Backup content mismatch: {p}")
            count+=1
        elif p.is_dir() and not other.is_dir():
            raise RuntimeError(f"Backup directory missing: {p}")
    (dest/"VERIFIED").write_text(f"{count} files verified\n")
    if free_disk()<FLOOR:
        raise RuntimeError("Disk reserve crossed after backup; no switch")
    say("BACKUP VERIFIED",dest,count,"files")
    return dest

def resource_ok(train_gpu):
    return free_disk()>=FLOOR and ram_gib()>=3 and gpu_free(train_gpu)>=1

def status(e,train_gpu,workers):
    head,up,pending=validate(e)
    need=backup_size()
    say(f"128px: {48-len(pending)}/48 completed; {len(pending)} pending")
    say(f"RAM available {ram_gib():.1f} GiB; training GPU{train_gpu} free {gpu_free(train_gpu):.1f} GiB; disk free {free_disk():.1f} GiB; backup upper estimate {need:.2f} GiB")
    say(f"Requested workers: {workers}; Qwen remains on GPU0; 128px learned methods only")
    if free_disk()<FLOOR+need+1:
        raise RuntimeError("Insufficient backup headroom. Original queue unchanged.")
    if gpu_free(train_gpu)<5 or ram_gib()<33:
        raise RuntimeError("Insufficient training GPU/RAM headroom. Original queue unchanged.")
    return head,up,pending

def drain_and_backup(q,e):
    # Stop scheduler only, never stop its current training child. External
    # resource checks remain active while its normal checks are suspended.
    if state(q) in (None,"Z","T","t"):
        raise RuntimeError("Original scheduler not running normally")
    switched=False
    try:
        os.kill(q,signal.SIGSTOP)
        deadline=time.monotonic()+10
        while state(q) not in ("T","t"):
            if not live(q) or time.monotonic()>deadline:
                raise RuntimeError("Could not pause original scheduler")
            time.sleep(.1)
        say("Original scheduler paused; current training continues",q)
        training=[]
        for p in children(q):
            a=argv(p)
            if "vlm_study.train" in a:
                paths=[x.split("=",1)[1] for x in a if x.startswith("run_dir=")]
                if len(paths)!=1:
                    raise RuntimeError("Cannot identify current run")
                training.append(Path(paths[0]))
        while children(q):
            if free_disk()<FLOOR or ram_gib()<3 or gpu_free(1)<1:
                raise RuntimeError("Original resource floor crossed; resuming old scheduler")
            say("Waiting for original child",children(q))
            time.sleep(15)
        for p in training:
            if not (p/"DONE").is_file():
                raise RuntimeError(f"Original run did not finish successfully: {p}")
        head,up,pending=validate(e)
        backup()
        # No active child; old scheduler's TERM handler exits, launcher
        # cleans up its own Qwen. Do not signal any other user's processes.
        os.kill(q,signal.SIGTERM)
        os.kill(q,signal.SIGCONT)
        switched=True
        return head,up,pending
    finally:
        if not switched and state(q) in ("T","t"):
            os.kill(q,signal.SIGCONT)
            say("Original scheduler resumed")

def run_workers(e,head,up,pending,server,train_gpu,workers):
    # Cap per-process PyTorch allocator; exact training configuration stays
    # unchanged. The new cap and hardware are recorded per run.
    e=e.copy()
    e.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=str(train_gpu),MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",MUJOCO_EGL_DEVICE_ID=str(train_gpu),OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",TORCH_NUM_THREADS="1",PYTHONUNBUFFERED="1",
        MPLBACKEND="Agg",RL_CUDA_FRACTION="0.10",RRM_MICROBATCH="2",
        PYTHONDONTWRITEBYTECODE="1")
    with urlopen(e["VLM_URL"]+"/models",timeout=30) as f:
        models=json.load(f)
    if e["VLM_MODEL"] not in [x["id"] for x in models["data"]]:
        raise RuntimeError("Wrong model on inference endpoint")
    max_workers=min(workers,int(max(0,ram_gib()-8)//25),int(max(0,gpu_free(train_gpu)-3)//3.5))
    if pending and max_workers<1:
        raise RuntimeError("Insufficient resources after Qwen restart")
    manifest=dict(rrm_microbatch="2",rl_cuda_fraction="0.10",suite="resolution",steps=STEPS,
        jobs=JOBS,gpu=train_gpu,vlm_gpu=0,server_models=models,git_commit=head,upstream_commit=up,
        model_path=e["VLM_SNAPSHOT_PATH"],scheduler="night_parallel",requested_workers=workers,
        admitted_workers=max_workers)
    (ROOT/f"queue_night_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(manifest,indent=2))
    say("NIGHT QUEUE",len(pending),"pending; admitted workers:",max_workers)
    active={}
    failures=[]
    next_start=0
    try:
        while pending or active:
            for proc,(job,rd) in list(active.items()):
                rc=proc.poll()
                if rc is None:
                    continue
                del active[proc]
                if rc==0 and done(rd,job,STEPS):
                    say("DONE",rd)
                else:
                    failures.append(str(rd))
                    say("FAILED",rd,"exit",rc,"; no new launches")
            if not active and (failures or not pending):
                break
            if server.poll() is not None or not resource_ok(train_gpu):
                raise RuntimeError("Inference stopped or resource floor crossed")
            if pending and not failures and len(active)<max_workers and time.monotonic()>=next_start:
                if ram_gib()>=33 and gpu_free(train_gpu)>=4:
                    job=pending.pop(0)
                    m,t,s,z=job
                    rd=rd_for(job)
                    if rd.exists():
                        if (rd/"DONE").exists():
                            raise RuntimeError(f"Unexpected concurrent DONE: {rd}")
                        rd.rename(rd.with_name(rd.name+".failed."+time.strftime("%Y%m%d-%H%M%S")))
                    rd.mkdir(parents=True)
                    method,ext,frm=METHODS[m]
                    overrides=dict(method=method,ext_name=ext,frm_mode=frm,env=TASKS[t],
                        seed=s,image_size=z,run_dir=str(rd),run_id=f"{m}_{t}_s{s}_{z}",num_train_steps=STEPS)
                    cmd=[sys.executable,"-u","-m","vlm_study.train",*[f"{k}={v}" for k,v in overrides.items()]]
                    (rd/"launch.json").write_text(json.dumps(dict(command=cmd,manifest=manifest),indent=2))
                    with (rd/"stdout.log").open("w") as log:
                        proc=subprocess.Popen(cmd,cwd=REPO,env=e,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    active[proc]=(job,rd)
                    # Stagger workers so initial allocations can settle.
                    next_start=time.monotonic()+90
                    say("START",rd,"pid",proc.pid,"active",len(active))
                elif not active:
                    raise RuntimeError("Cannot admit a worker")
            time.sleep(10)
    finally:
        for proc in active:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for proc in active:
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
    if failures:
        raise RuntimeError("Queue stopped after failure: "+", ".join(failures))
    say("128px QUEUE COMPLETE")

def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check",action="store_true")
    g.add_argument("--switch",action="store_true")
    p.add_argument("--train-gpu",type=int,choices=[0,1],default=1,help="GPU1 preserves the existing architecture; Qwen always uses GPU0")
    p.add_argument("--workers",type=int,choices=range(1,5),default=4)
    a=p.parse_args()
    q,v,e,cmd,ve,cwd=locate()
    status(e,a.train_gpu,a.workers)
    if a.check:
        say("Preflight passed; no processes changed and no backup created yet.")
        return
    with (STORAGE/"night_handoff.lock").open("a") as handoff:
        fcntl.flock(handoff,fcntl.LOCK_EX|fcntl.LOCK_NB)
        q,v,e,cmd,ve,cwd=locate()
        status(e,a.train_gpu,a.workers)
        head,up,pending=drain_and_backup(q,e)
        if not pending:
            say("All 128px runs already complete.")
            return
        # Wait for the original launcher to close Qwen and release its lock.
        with (STORAGE/"launcher.lock").open("a") as lock:
            for _ in range(120):
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    if not live(q) and not live(v):
                        break
                    fcntl.flock(lock,fcntl.LOCK_UN)
                except BlockingIOError:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError("Original launcher still active; not launching duplicate server")
            logpath=STORAGE/"logs"/f"llama_night_{time.strftime('%Y%m%d-%H%M%S')}.log"
            with logpath.open("w") as log:
                server=subprocess.Popen(cmd,cwd=cwd,env=ve,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    for _ in range(180):
                        if server.poll() is not None:
                            raise RuntimeError(f"Qwen restart failed; see {logpath}")
                        try:
                            with urlopen(e["VLM_URL"]+"/models",timeout=3):
                                break
                        except OSError:
                            time.sleep(5)
                    else:
                        raise RuntimeError("Qwen startup timed out")
                    run_workers(e,head,up,pending,server,a.train_gpu,a.workers)
                finally:
                    if server.poll() is None:
                        server.terminate()
                        try:
                            server.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            server.kill()
                            server.wait()

if __name__=="__main__":
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    main()
