"""Recompute the official-test aggregates and validate the associated raw arrays."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8",newline="") as f: return list(csv.DictReader(f))


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()


def verify():
    mf=read(DATA/"frozen_manifest.json"); digest=sha(DATA/"frozen_manifest.json")
    assert mf["kind"]=="validation_frozen_before_test"
    assert digest==read(DATA/"test_access.json")["manifest_sha256"]==read(DATA/"P6"/"stage_status.json")["manifest_sha256"]
    for field,rel in (("p3_sha256","P3/stage_status.json"),("p4_sha256","layer_schedule.json"),("p5_sha256","P5/stage_status.json"),
                      ("coeff_sha256","operator_coefficients.json")):
        assert sha(DATA/rel)==mf[field]
    assert sha(ROOT/"secure_diff_nas/configs/later_selection.json")==mf["selection_rules"]
    assert sorted(mf["final_seeds"])==[42,43,44] and mf["final_n"]==10000 and len(mf["models"])==4
    final=rows(DATA/"final_metrics.csv")
    assert len(final)==12 and len({(r["model_id"],r["seed"]) for r in final})==12
    aggregate={r["model_id"]:r for r in rows(DATA/"final_summary.csv")}
    raw_digests={}
    labels=None
    for key,item in mf["models"].items():
        records=[]
        for seed in mf["final_seeds"]:
            base=DATA/"final"/key
            path=base/f"seed{seed}.npz"
            run=read(base/f"seed{seed}.run.json");scores=read(base/f"seed{seed}.metrics.json")
            assert run["manifest_sha256"]==digest and run["seed"]==seed and run["model"]==key
            assert scores["n"]==run["n"]==10000 and run["paired_n"]==32
            with np.load(path) as p:
                im=p["images"];ys=p["labels"];steps=p["timesteps"]
                assert im.shape==(10000,28,28) and im.dtype==np.float32
                assert np.isfinite(im).all() and im.min()>=0 and im.max()<=1
                assert np.array_equal(p["reference_indices"],np.arange(10000))
                assert len(np.unique(ys))==10 and np.array_equal(steps,np.arange(951,0,-50))
                assert int(p["seed"])==seed
                if labels is None: labels=ys.copy()
                assert np.array_equal(labels,ys)
                exact=np.load(DATA/"final"/"paired"/f"teacher{seed}.npy")
                assert np.isclose(np.mean((im[:32]-exact)**2),run["mse_paired"],rtol=1e-6)
            raw_digests[path.relative_to(DATA).as_posix()]=sha(path)
            records.append({**run,**scores})
            record=next(rr for rr in final if rr["model_id"]==key and int(rr["seed"])==seed)
            for col,num in {**run,**scores}.items():
                if isinstance(num,(int,float)): assert np.isclose(float(record[col]),num,atol=1e-12,rtol=1e-12)
        for col,raw in aggregate[key].items():
            if col.endswith("_mean") or col.endswith("_sd"):
                field,stat=col.rsplit("_",1)
                vals=[r[field] for r in records]
                calculated=np.mean(vals) if stat=="mean" else np.std(vals,ddof=1)
                assert np.isclose(calculated,float(raw),atol=1e-12,rtol=1e-12),(key,col,calculated,raw)
        assert int(aggregate[key]["nonlinear_gate_score"])==sum(item["counts"].values())
    mrows=rows(DATA/"matched_adaptation"/"results.csv")
    assert len(mrows)==12 and len({(r["graph"],r["routing"],r["training_seed"]) for r in mrows})==12
    for cell in rows(DATA/"matched_adaptation"/"summary.csv"):
        rr=[v for v in mrows if v["graph"]==cell["graph"] and v["routing"]==cell["routing"]]
        assert sorted(int(v["training_seed"]) for v in rr)==[2342,2343,2344]
        assert all(int(v["updates"])==300 and int(v["n"])==2000 for v in rr)
        for k in ("fid_std","kid","class_acc"):
            vv=[float(v[k]) for v in rr]
            assert np.isclose(float(cell[k+"_mean"]),np.mean(vv)) and np.isclose(float(cell[k+"_sd"]),np.std(vv,ddof=1))
    assert len(rows(DATA/"precision_check.csv"))==8
    assert len(rows(DATA/"search_summary.csv"))==89+96+48
    for split in ("pilot","validation","calibration"):
        with np.load(DATA/"split_indices.npz") as p:
            assert all(not np.intersect1d(p[split],p[k]).size for k in p.files if k!=split)
    return {"status":"verified","frozen_sha256":digest,"official_runs":12,"generated_test_images":120000,
            "unique_test_models":4,"matched_validation_training_cells":12,"raw_sample_sha256":raw_digests}


if __name__=="__main__":
    result=verify()
    (DATA/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(result["status"],result["official_runs"],"runs,",result["generated_test_images"],"official-test samples")
