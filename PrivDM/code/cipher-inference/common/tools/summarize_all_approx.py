"""Check paired five-step measurements and aggregate the frozen comparison."""
import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev
import sys

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'models.json').is_file()) / 'code/plain-inference/DDPM'
sys.path.insert(0, str(ROOT))
from secure_diff_nas.io import read, save, sha, table
from matched_schedule import PREVIOUS, TIMESTEPS

OUT = ROOT / "results/all_approx"
CIPHER = ROOT / "results/cipher"
METRICS = ("fid", "kid", "class_acc")


def plaintext(frozen):
    model = frozen["model"]
    name = model["name"]
    seeds = frozen["test_seeds"]
    selected_validation=ROOT/Path(model["checkpoint"]).parent/"validation.npz"
    baseline_validation=OUT/"controls/native5/validation.npz"
    with np.load(ROOT/"results/cipher_refinement/FSSDM.npz") as prior, np.load(baseline_validation) as base:
        np.testing.assert_array_equal(base["images"],prior["images"])
        with np.load(selected_validation) as student:
            for k in ("reference_indices","labels","timesteps","previous_timesteps","seed"):
                np.testing.assert_array_equal(base[k],student[k])
            assert int(student["seed"])==343 and student["images"].shape==(2000,28,28)
    assert sha(selected_validation)==read(selected_validation.with_suffix(".classes.json"))["npz_sha256"]
    groups = [("native5", 0), ("native_control", model["seed"]),
              *((name, seed) for seed in frozen["training_seeds"])]
    rows = []
    shared_ids = shared_labels = None
    for group, seed in groups:
        if group == "native5":
            folder = OUT / "test/native5"
            weights_hash = model["teacher_sha256"]
        else:
            folder = OUT / "test" / group / f"seed{seed}"
            stage = Path(model["checkpoint"]).parent.name
            trial = OUT / "students" / group / f"seed{seed}" / stage
            config = read(trial / "configuration.json")
            weights_hash = config["checkpoint_sha256"]
            assert config["updates"] == model["updates"] and config["seed"] == seed
            assert config["warm_updates"] == model["warm_updates"] and config["image_updates"] == model["image_updates"]
            assert sha(trial/"checkpoint.npz") == weights_hash
            if group == name:
                assert config["policy"] == model["policy"] and config["drop"] == model["drop"]
                if seed == model["seed"]:
                    assert weights_hash == model["checkpoint_sha256"]
        for noise in seeds:
            path = folder/f"noise{noise}.npz"
            score = read(path.with_suffix(".metrics.json"))
            counts = read(path.with_suffix(".classes.json"))
            assert counts["npz_sha256"] == sha(path)
            assert score["n"] == counts["total"] == sum(counts["count_by_class"]) == 10000
            assert sum(counts["correct_by_class"]) == counts["correct"]
            assert counts["correct"]/10000 == score["class_acc"]
            with np.load(path,allow_pickle=False) as arrays:
                ids, labels = arrays["reference_indices"], arrays["labels"]
                assert int(arrays["seed"]) == noise
                np.testing.assert_array_equal(ids,np.arange(10000))
                np.testing.assert_array_equal(arrays["timesteps"],TIMESTEPS)
                np.testing.assert_array_equal(arrays["previous_timesteps"],PREVIOUS)
                images = arrays["images"]
                assert images.shape == (10000,28,28) and images.dtype == np.float32 and np.isfinite(images).all()
                if shared_ids is None:
                    shared_ids, shared_labels = ids.copy(), labels.copy()
                np.testing.assert_array_equal(shared_ids,ids)
                np.testing.assert_array_equal(shared_labels,labels)
                np.testing.assert_array_equal(np.bincount(labels,minlength=10),counts["count_by_class"])
            rows.append(dict(model=group,training_seed=seed,noise_seed=noise,n=score["n"],
                             fid=score["fid_std"],kid=score["kid"],class_acc=score["class_acc"],
                             correct=counts["correct"],checkpoint_sha256=weights_hash,
                             image_archive_sha256=counts["npz_sha256"]))
    by_seed = []
    for g, seed in groups:
        matches = [r for r in rows if r["model"]==g and r["training_seed"]==seed]
        sums = {k:mean(r[k] for r in matches) for k in METRICS}
        stds = {k+"_sd":stdev(r[k] for r in matches) for k in METRICS}
        by_seed.append(dict(model=g,training_seed=seed,**sums,**stds))
    controls = {r["noise_seed"]:r for r in rows if r["model"]=="native5"}
    pairs = [{**{k:r[k] for k in ("training_seed","noise_seed")},
              **{k+"_difference":r[k]-controls[r["noise_seed"]][k] for k in METRICS}}
             for r in rows if r["model"]==name]
    table(OUT/"test_runs.csv",rows)
    table(OUT/"test_means.csv",by_seed)
    table(OUT/"paired_quality.csv",pairs)
    selection_speed = read(OUT/"final_validation_speed.json")
    assert sha(OUT/"final_validation_speed.json") == frozen["speed_sha256"]
    assert selection_speed["digests"][name] == model["checkpoint_sha256"]
    assert selection_speed["digests"]["native5"] == model["teacher_sha256"]
    assert selection_speed["summary"][name] == frozen["speed"]
    speed = read(OUT/"checked_speed.json")
    assert speed["other_gpu_processes_at_boundaries"]==[0]*31
    assert speed["digests"][name] == model["checkpoint_sha256"]
    assert speed["digests"]["native5"] == model["teacher_sha256"]
    assert speed["digests"]["native_control"]==next(r["checkpoint_sha256"] for r in rows if r["model"]=="native_control")
    for g in ("native5",name,"native_control"):
        single = [r["elapsed_s"] for r in speed["runs"] if r["name"]==g and r["batch"]==1 and r["n"]==1]
        passes = [r["elapsed_s"] for r in speed["runs"] if r["name"]==g and r["batch"]==32 and r["n"]==2000]
        assert len(single)==12 and len(passes)==3
        measured = speed["summary"][g]
        assert abs(measured["single_ms"]-1000*median(single)) < 1e-9
        assert abs(measured["batch32_images_s"]-2000/median(passes)) < 1e-8
    summary = dict(means=by_seed,tests_per_configuration=len(seeds),samples_per_run=10000,
                   speed=speed["summary"],validation_selection_speed=selection_speed["summary"],
                   baseline_validation_matches_previous_pixels=True,
                   speed_sha256=sha(OUT/"checked_speed.json"),
                   total_quality_pairs=len(pairs),
                   quality_pairs_passing=sum(all([r["fid_difference"]<0,r["kid_difference"]<0,
                                                  r["class_acc_difference"]>0]) for r in pairs))
    save(OUT/"plaintext_summary.json",summary)
    return summary


def ciphertext(frozen):
    model = frozen["model"]
    route = read(OUT/"route_audit.json")
    assert route["checkpoint_sha256"] == model["checkpoint_sha256"]
    new_policy = [model["policy"][k] for k in ("silu","exp","recip","norm")]*4
    assert "native" not in new_policy
    rows, keys = [], set()
    for rep in range(3):
        common = []
        for variant in ("FSSDM","AllApprox5"):
            native = variant=="FSSDM"
            case = f"matched-{variant}-28x28x1-c1-s5-r{rep}-all-approx-v1"
            r = read(CIPHER/"runs"/case/"complete.json")
            work = CIPHER/r["path"]
            m = read(work/"matched.json")
            assert r["variant"]==m["model"]==variant and r["tag"]=="all-approx-v1"
            assert r["rep"]==rep and r["seed"]==20260304+rep and r["class_label"]==rep+1
            assert r["status"]=="complete" and r["cost_measured"] and r["steps"]==r["actual_steps"]==5
            assert r["fixed_fraction_bits"]==24 and all(r[p+"_exit"]==0 for p in ("dealer","server","client"))
            assert r["server"]["rx"]==r["client"]["tx"] and r["server"]["tx"]==r["client"]["rx"]
            assert r["comm_B"]==r["client"]["rx"]+r["client"]["tx"]
            assert r["input_sha256"]==sha(work/"input.i64") and (work/"output.i64").stat().st_size==784*8
            assert tuple(r["timesteps"])==TIMESTEPS and tuple(r["previous"])==PREVIOUS
            expected_hash = model["teacher_sha256"] if native else model["checkpoint_sha256"]
            assert r["checkpoint_sha256"]==m["checkpoint_sha256"]==expected_hash
            assert r["residual_blocks"]==(17 if native else 6*model["depth"]+5)
            depth = 2 if native else model["depth"]
            full = {"mid_0",*(f"downs_{depth+1+i}" for i in range(depth)),
                           *(f"ups_{depth+2+i}" for i in range(depth+1))}
            assert set(r["attention"])==full-(set() if native else set(model["drop"]))
            assert len(r["key_streams"])==2
            for stream, size in zip(r["key_streams"],(r["key_server_B"],r["key_client_B"])):
                assert stream["verified"] and stream["logical_B"]==stream["replayed_B"]==size
                assert stream["sha256"] not in keys
                keys.add(stream["sha256"])
            lines = (work/"matched-policy.txt").read_text().splitlines()
            assert len(lines)==6 and lines[0]=="5"
            parsed = [line.split() for line in lines[1:]]
            assert all(z[6:22]==(["native"]*16 if native else new_policy) for z in parsed)
            common.append((r["input_sha256"],sha(work/"label.i64"),r["binary_sha256"],r["affinity"],
                          r["key_storage"],r["sha_config"],[z[:6] for z in parsed]))
            rows.append(dict(model=variant,rep=rep,noise_seed=r["seed"],label=r["class_label"],
                     offline_s=r["offline_s"],keys_GiB=(r["key_server_B"]+r["key_client_B"])/2**30,
                     traffic_MiB=r["comm_B"]/2**20,client_s=r["latency_ms"]/1000,protocol_s=r["protocol_ms"]/1000,
                     key_server_B=r["key_server_B"],key_client_B=r["key_client_B"],comm_B=r["comm_B"],
                     checkpoint_sha256=r["checkpoint_sha256"],input_sha256=r["input_sha256"],
                     binary_sha256=r["binary_sha256"],policy_sha256=sha(work/"matched-policy.txt"),
                     output_sha256=sha(work/"output.i64")))
        if common[0]!=common[1]:
            raise ValueError(f"inputs or protocol settings differ in pair {rep}")
    fields=("offline_s","keys_GiB","traffic_MiB","client_s","protocol_s")
    summary={n:{k:median(r[k] for r in rows if r["model"]==n) for k in fields}
             for n in ("FSSDM","AllApprox5")}
    pairs=[{k:100*(1-b[k]/a[k]) for k in fields} for a,b in zip(rows[::2],rows[1::2])]
    summary["median_paired_reductions_percent"]={k:median(r[k] for r in pairs) for k in fields}
    summary["pairs"]=pairs
    summary["all_cost_pairs_lower"]=all(min(r[k] for k in fields)>0 for r in pairs)
    table(OUT/"secure_runs.csv",rows)
    save(OUT/"secure_summary.json",summary)
    return summary


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=["plain","secure","both"])
    a=p.parse_args()
    manifest=read(OUT/"frozen.json")
    if a.part in ("plain","both"):
        print(json.dumps(plaintext(manifest),indent=2))
    if a.part in ("secure","both"):
        print(json.dumps(ciphertext(manifest),indent=2))
