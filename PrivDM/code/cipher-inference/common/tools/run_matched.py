"""Measure complete five-step DDIM requests with fresh keys for every model and repeat."""
import argparse
from pathlib import Path
from matched_schedule import MATCHED_STEPS
from run_case import RESULTS, run, write_json

VARIANTS = ["FSSDM","G01","L4g08","A32d2_decoder"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--gate",action="store_true")
    p.add_argument("--port",type=int,default=42069)
    args=p.parse_args()
    path=RESULTS/"control/matched-validation-five.json"
    if args.gate:
        results=[]
        for name in VARIANTS:
            result=run(("matched",name,28,28,1,1,1,0),"validation-five",args.port)
            results.append({key:result.get(key) for key in ("variant","status","path","actual_steps","max_abs_lsb","error")})
            write_json(path,results)
    else:
        import subprocess, sys
        jobs=[(VARIANTS[(i+rep)%len(VARIANTS)],rep) for rep in range(3) for i in range(len(VARIANTS))]
        for retry in range(3):
            remaining=[]
            for name,rep in jobs:
                cmd=[sys.executable,"-u",str(Path(__file__).with_name("run_case.py")),
                     "matched",name,"--h","28","--w","28","--steps",str(MATCHED_STEPS),"--rep",str(rep),
                     "--tag","formal-paired","--port",str(args.port)]
                if subprocess.run(cmd).returncode: remaining.append([name,rep])
            write_json(RESULTS/"control/matched-five-pending.json",remaining)
            if not remaining: break
            jobs=remaining
        else:
            raise SystemExit("Unfinished configurations are recorded in matched-five-pending.json")
