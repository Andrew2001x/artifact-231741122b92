"""Complete any missing official repeats after the main tmux workers have exited."""
import os
import subprocess
import sys

from run_case import RESULTS, ROOT, write_json
from matched_schedule import MATCHED_STEPS
from run_matched import VARIANTS
from run_operators import cases


def missing():
    jobs=[("native","DDPM2",1,1,1,1,5,r,"") for r in range(3)]
    jobs.extend(("matched",v,28,28,1,1,MATCHED_STEPS,r,"formal-paired") for r in range(3) for v in VARIANTS)
    jobs.extend((op,v,h,w,c,cols,1,r,"") for r in range(3) for op,variants,h,w,c,cols in cases() for v in variants)
    out=[]
    for job in jobs:
        op,v,h,w,c,cols,steps,r,tag=job
        label=f"{op}-{v}-{h}x{w}x{c}-c{cols}-s{steps}-r{r}"+(("-"+tag) if tag else "")
        if not (RESULTS/"runs"/label/"complete.json").is_file(): out.append(job)
    return out


if __name__=="__main__":
    for _ in range(2):
        pending=missing()
        if not pending: break
        for op,v,h,w,c,cols,steps,rep,tag in pending:
            cfg=dict(os.environ,OPENBLAS_NUM_THREADS="1")
            port=42069
            if op=="matched":
                cfg.update(FDM_DEALER_CORES="40-47",FDM_ONLINE_LOCK_PORT="42069")
                port=42139
            cmd=[sys.executable,"-u",str(ROOT/"tools/cipher/run_case.py"),op,v,"--h",str(h),"--w",str(w),
                 "--c",str(c),"--cols",str(cols),"--steps",str(steps),"--rep",str(rep),"--port",str(port)]
            if tag: cmd+=["--tag",tag]
            subprocess.run(cmd,env=cfg)
    left=missing()
    write_json(RESULTS/"control/unfinished.json",left)
    sys.exit(bool(left))
