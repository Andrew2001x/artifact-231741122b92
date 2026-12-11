"""Display actual experiment progress in the attachable server tmux window."""
import csv
import json
from pathlib import Path
import sys
import time

OUT=Path(__file__).resolve().parents[2]/"results/cipher"

while True:
    try:
        state=json.loads((OUT/"progress.json").read_text())
        with (OUT/"end_to_end.csv").open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        print("\033[H\033[2J",end="")
        print("SHARK / FSSDM       "+state["updated"])
        print("Formal requests   %d/%d" % (state["formal_end_to_end_complete"],state["formal_end_to_end_requested"]))
        print("Formal operators  %d/%d" % (state["formal_operators_complete"],state["formal_operators_requested"]))
        print()
        for r in rows:
            phase=r["cost_state"]
            if phase not in ("offline","online","waiting_online"): continue
            work=OUT/r["run_dir"]
            msg=f"{r['implementation']:14s} {r['steps_requested']:>2s} steps  rep {r['rep']}  {phase}"
            if phase=="offline" and (work/"server.dat").is_file() and (work/"client.dat").is_file():
                size=sum((work/(p+".dat")).stat().st_size for p in ("server","client"))/(1<<30)
                msg+=f"  keys written {size:.2f} GiB"
            if phase=="online" and (work/"client.log").exists():
                steps=[s for s in (work/"client.log").read_text(errors="replace").splitlines() if s.startswith("step")]
                if steps: msg+="  "+steps[-1]
            print(msg)
        print()
        print("Measured requests                    duplex MiB       client s")
        valid=[r for r in rows if r["cost_state"]=="measured"]
        for r in valid[-6:]:
            print(f"{r['implementation']:15s}  {r['steps_observed']:>2s} steps  "
                  f" {int(r['comm_B'])/(1<<20):12,.2f} {float(r['client_latency_ms'])/1000:13,.2f}")
        print("\nResults: results/cipher/summary.md",flush=True)
        if state["complete"] or state.get("queue_finished"): break
    except (OSError,ValueError) as err:
        print(err,file=sys.stderr,flush=True)
    time.sleep(15)
