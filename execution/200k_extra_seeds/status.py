#!/usr/bin/env python3
"""Print the status of each unique 200k fill-in run (no GPU required)."""
import os, json
from pathlib import Path
kit=Path(__file__).resolve().parent
work=Path(os.environ.get("WORK", "/kaggle/working/rl200k_fill" if Path("/kaggle/working").is_dir() else str(Path.home()/"rl200k_fill")))
exp=work/"rl-oracle-testing/experimentation"
for name in ("all","optional_seed5"):
    print("\n"+name)
    completed=0
    lines=(kit/"jobs"/(name+".txt")).read_text().splitlines()
    for line in lines:
        if not line.strip(): continue
        rd=exp/line.split()[0]
        status="NOT STARTED"; sr=""
        try:
            r=json.loads((rd/"result.json").read_text())
            if (rd/"DONE").is_file() and r.get("steps")==200000:
                status="DONE"; sr=f"final SR={r['final_success_rate']:.1f}%"; completed+=1
        except (OSError, ValueError, KeyError): pass
        if status!="DONE" and (rd/"stdout.log").is_file():
            progress=[l for l in (rd/"stdout.log").read_text(errors="replace").splitlines() if "eval SR" in l]
            status="PARTIAL / check process"; sr=progress[-1] if progress else "no eval yet"
        print(f"{rd.parent.name:16} {rd.name:10} {status:24} {sr}")
    print(f"Completed {completed}/{len(lines)}")
