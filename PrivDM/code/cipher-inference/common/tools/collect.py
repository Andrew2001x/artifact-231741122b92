"""Rebuild the two measurement tables from raw server receipts and role logs."""
import csv
import json
from pathlib import Path
import re

import numpy as np
from matched_schedule import MATCHED_STEPS

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'models.json').is_file()) / 'code/plain-inference/DDPM'
OUT=ROOT/"results/cipher"
COMMON=["cost_state","status","q24_check","purpose","rep","seed","offline_s","key_server_B","key_client_B","comm_B","server_tx_B",
        "server_rx_B","client_tx_B","client_rx_B","server_protocol_ms","client_protocol_ms","protocol_ms",
        "client_latency_ms","server_wall_ms","server_key_read_ms","client_key_read_ms","binary_sha256",
        "input_sha256","key_storage","dealer_exit","server_exit","client_exit","error","run_dir"]
END=["implementation","sampler","steps_requested","steps_observed","schedule_steps","timesteps","previous",
     "frozen_policy_indices","class_label","checkpoint_sha256","prediction_error_lsb",
     "final_error_lsb","verification","reported_process_comm_B"]
OP=["operator","implementation","h","w","c","normalization_columns","calls","elements","client_ms_per_element",
    "max_abs_lsb","max_abs_error","tolerance_lsb","max_row_sum_error","two_endpoint_check"]


def write(name,fields,rows):
    path=OUT/name
    tmp=path.with_suffix(".csv.tmp")
    with tmp.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def native_steps(path):
    if not path.exists(): return None
    return len(re.findall(r"^step\d+(?: t=\d+ previous=\d+)?\s*$",path.read_text(errors="replace"),re.MULTILINE))


def smoke():
    folder=OUT/"native-smoke-1"
    if not (folder/"exit_code").exists(): return []
    config=json.loads((folder/"config.json").read_text())
    sizes=dict(line.split() for line in (folder/"key_sizes.txt").read_text().splitlines())
    row=dict(status="complete" if (folder/"exit_code").read_text().strip()=="0" else "failed",
             cost_state="upstream_profile_only",key_storage="ordinary local files",q24_check="not requested",
             implementation="DDPM2",purpose="smoke",rep=0,seed=20260304,sampler="upstream DDPM",
             steps_requested=config["runtime"]["steps"],steps_observed=native_steps(folder/"client.log"),
             offline_s=(folder/"dealer_wall_s.txt").read_text().strip(),key_server_B=sizes["server.dat"],
             key_client_B=sizes["client.dat"],verification="original client JPEG; connectivity check",
             run_dir="native-smoke-1")
    for role in ("server","client"):
        src=(folder/(role+".log")).read_text()
        match=re.search(r"^\[PROFILE_TIMER_TABLE\] end-to-end,([\d.]+),",src,re.MULTILINE)
        if match: row[role+"_protocol_ms"]=float(match[1])
        if role=="client":
            m=re.search(r"^\[PROFILE\] total_comm: .*\((\d+) bytes\)",src,re.MULTILINE)
            if m: row["reported_process_comm_B"]=int(m[1])
    if "server_protocol_ms" in row and "client_protocol_ms" in row:
        row["protocol_ms"]=max(row["server_protocol_ms"],row["client_protocol_ms"])
    return [row]


def refresh():
    ends,ops=smoke(),[]
    for path in sorted((OUT/"runs").glob("*/attempt-*/record.json")):
        r=json.loads(path.read_text())
        v=r.get("server",{}); k=r.get("client",{})
        category=r["kind"]
        row={key:r.get(key) for key in COMMON}
        measured=bool(v and k and r.get("dealer_exit")==r.get("server_exit")==r.get("client_exit")==0
                      and v["tx"]==k["rx"] and v["rx"]==k["tx"] and r.get("comm_B") is not None)
        numeric_error_only=r.get("error","").startswith(("Q24 output differs","authenticated DDIM output differs",
                                                         "calibration differs from reference"))
        if measured and (r["status"]=="complete" or numeric_error_only):
            row["cost_state"]="measured"
        elif r["status"] in ("offline","online","waiting_online","preparing"):
            row["cost_state"]=("waiting_online" if r["status"]=="online" and not (path.parent/"server.log").exists()
                               else r["status"])
        elif r["status"]=="superseded": row["cost_state"]="superseded"
        else: row["cost_state"]="failed"
        row["q24_check"]=("equal" if r["max_abs_lsb"]==0 else "different") if "max_abs_lsb" in r else "not requested"
        row["key_storage"]=r.get("key_storage","ordinary local files")
        row.update(implementation=r["variant"],purpose=r.get("tag") or "formal",run_dir=r["path"],
                   server_tx_B=v.get("tx"),server_rx_B=v.get("rx"),client_tx_B=k.get("tx"),client_rx_B=k.get("rx"),
                   server_wall_ms=v.get("wall_ms"),server_protocol_ms=v.get("protocol_ms"),
                   client_protocol_ms=k.get("protocol_ms"),client_latency_ms=r.get("latency_ms"),
                   server_key_read_ms=v.get("key_read_ms"),client_key_read_ms=k.get("key_read_ms"))
        if row["purpose"]=="formal-paired": row["purpose"]="formal"
        if category=="matched" and r["steps"] not in (1,MATCHED_STEPS):
            row["purpose"]="historical"
        if category in ("matched","native"):
            row.update(sampler="upstream DDPM" if category=="native" else "cosine DDIM",
                       steps_requested=r["steps"],steps_observed=native_steps(path.parent/"client.log"),
                       checkpoint_sha256=r.get("checkpoint_sha256"),prediction_error_lsb=r.get("prediction_error_lsb"),
                       final_error_lsb=r.get("final_error_lsb"),
                       verification=("published graph; JPEG and step count" if category=="native" else
                                     "authenticated reconstruction and actual DDIM steps"))
            if row["steps_observed"] is None:
                row["steps_observed"]=r.get("actual_steps")
            if category=="matched":
                config=json.loads((path.parent/"matched.json").read_text())
                for field in ("schedule_steps","timesteps","previous","frozen_policy_indices","class_label"):
                    row[field]=config.get(field)
            ends.append(row)
        else:
            for field in ("h","w","c","max_abs_lsb","max_abs_error","tolerance_lsb","max_row_sum_error"):
                row[field]=r.get(field)
            n=r["h"]*r["w"]*r["c"]
            row.update(operator=category,normalization_columns=r["cols"],elements=n,calls=1 if v else None,
                       client_ms_per_element=r["latency_ms"]/n if v else None,
                       two_endpoint_check=(v["tx"]==k["rx"] and v["rx"]==k["tx"]) if v and k else None)
            if category=="softmax" and r["status"] in ("complete","failed") and row["max_row_sum_error"] is None:
                output=path.parent/"output.i64"
                if output.exists():
                    a=np.fromfile(output,dtype="<i8").reshape(r["h"],r["w"])
                    row["max_row_sum_error"]=max(abs(sum(map(int,rw))-(1<<24)) for rw in a)/(1<<24)
            ops.append(row)
    write("end_to_end.csv",END+COMMON,ends)
    write("operators.csv",OP+COMMON,ops)
    return ends,ops


if __name__=="__main__":
    ends,ops=refresh()
    from cost_report import summarize
    summarize(OUT,ends,ops)
    print("end_to_end",len(ends),"operator and calibration",len(ops),flush=True)
