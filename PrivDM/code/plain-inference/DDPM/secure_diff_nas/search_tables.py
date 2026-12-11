"""Join the measured search records to the traced costs, keeping absent scores explicit."""
import csv
import json
from pathlib import Path
from .io import read,table
from .boundary import graph_boundary
from .layer import expand


def render(cfg):
    root=Path(cfg["run_dir"])
    arch=read(root/"architecture_registry.json")
    teacher=next(a for a in arch if a["name"]=="A32d2_all")
    palette=read(root/"layer_schedule.json")["palette"]
    dynamic=read(root/"layer_schedule.json")["schedule"]
    trained={r["name"]:r for r in read(root/"architecture"/"validated.json")}
    schedule_depth={}
    records=[]
    def add(phase, row, topology, schedule, counts, budget, duration=None):
        key=(topology["name"],json.dumps(schedule,sort_keys=True))
        if key not in schedule_depth:
            item={**topology,"schedule":schedule,"counts":counts}
            schedule_depth[key]=graph_boundary(cfg,item)["serial_gate_layer_upper_bound"]
        events=read(root/"architecture"/topology["name"]/"profile.json")["operator_instances"]
        res=sum(k.endswith("/act_out") for k in events)
        att=sum(v["family"]=="softmax" for v in events.values())
        scored={field:row.get(field,"NA") for field in ("n","fid_std","kid","class_acc","eps_teacher_mse")}
        records.append({"phase":phase,"candidate":row["name"],"parameters":topology["parameters"],
                        "dense_scalar_product_terms_20_steps":topology["dense_dot_terms"],
                        "dense_flop_proxy_2_per_term":2*topology["dense_dot_terms"],
                        "residual_blocks":res,"attention_blocks":att,**counts,
                        "critical_gate_layer_upper_bound":schedule_depth[key],"nonlinear_gate_score":sum(counts.values()),
                        "search_budget":budget,"timed_gpu_allocation_hours":duration/3600 if duration is not None else "NA",
                        "timing_scope":"sampled smoke plus pilot" if phase=="global pilot" else ("student update loop" if duration else "NA"),
                        **scored})
    with (root/"global_scores.csv").open() as f:
        for r in csv.DictReader(f):
            meta=read(root/"global"/r["name"]/"run.json")
            duration=(meta["smoke_runtime_s"]+meta["pilot_runtime_s"]) if r["phase"]=="pilot" else None
            add("global "+r["phase"],r,teacher,[meta["policy"]]*cfg["steps"],{k:int(r[k]) for k in ("Lf","Lr","Lc")},81,duration)
    valid={r["name"]:r for r in read(root/"layer"/"validation_results.json")}
    for line in (root/"layer_search_history.jsonl").read_text().splitlines():
        r=json.loads(line)
        add("layer "+r["strategy"],valid.get(r["name"],r),teacher,expand(r["grid"],palette,cfg["steps"]),r["counts"],48)
    for a in arch:
        r=trained.get(a["name"],a)
        training=root/"architecture"/a["name"]/"training.json"
        add("architecture",r,a,dynamic,a["counts"],48,read(training)["elapsed_s"] if training.exists() else None)
    table(root/"search_summary.csv",records)
