"""Validate the matched inputs and reduce the supplemental five-step experiment."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'models.json').is_file()) / 'code/plain-inference/DDPM'
sys.path.insert(0, str(ROOT))
from secure_diff_nas.backend_refinement import PARENT, VARIANT, encoder_decoder_gate
from secure_diff_nas.io import read, save, sha, table
from secure_diff_nas.operators import SILU, EXP, RECIP, NORM
from matched_schedule import MATCHED_STEPS, PREVIOUS, TIMESTEPS

DATA = ROOT / "results"
OUT = DATA / "cipher_refinement"
MODELS = ("FSSDM", PARENT, VARIANT)
REGIONS = ("encoder", "middle", "decoder", "boundary")
FAMILIES = ("silu", "exp", "recip", "norm")


def policies():
    manifest = read(DATA / "frozen_manifest.json")
    parent = next(m for m in manifest["models"].values() if m["name"] == PARENT)
    schedule = parent["schedule"]
    original = [schedule[i * len(schedule) // MATCHED_STEPS] for i in range(MATCHED_STEPS)]
    native = {region: dict.fromkeys(FAMILIES, "native") for region in REGIONS}
    return parent, {"FSSDM": [native] * MATCHED_STEPS, PARENT: original,
                    VARIANT: encoder_decoder_gate(original)}


def secure_runs(parent, routes):
    folder = DATA / "cipher"
    result = []
    for rep in range(3):
        matched = []
        for name in MODELS:
            tag = "refinement" if name == VARIANT else "formal-paired"
            case = f"matched-{name}-28x28x1-c1-s5-r{rep}-{tag}"
            r = read(folder / "runs" / case / "complete.json")
            work = folder / r["path"]
            m = read(work / "matched.json")
            assert m["model"] == r["variant"] == name and r["rep"] == rep and r["tag"] == tag
            assert r["status"] == "complete" and r["cost_measured"] and r["actual_steps"] == 5
            assert all(r[k+"_exit"] == 0 for k in ("dealer","server","client"))
            assert (work/"output.i64").stat().st_size == 784*8
            assert r["server"]["tx"] == r["client"]["rx"] and r["server"]["rx"] == r["client"]["tx"]
            assert r["comm_B"] == r["client"]["rx"] + r["client"]["tx"]
            for stream, size in zip(r["key_streams"], (r["key_server_B"],r["key_client_B"])):
                assert stream["verified"] and stream["logical_B"] == stream["replayed_B"] == size
            assert len(r["key_streams"]) == 2
            assert tuple(r["timesteps"]) == TIMESTEPS and tuple(r["previous"]) == PREVIOUS
            assert r["frozen_policy_indices"] == [0,4,8,12,16]
            assert r["input_sha256"] == sha(work/"input.i64") and r["class_label"] == rep+1
            assert r["seed"] == 20260304+rep and m["sample_index"] == 0
            assert r["residual_blocks"] == 17 and r["fixed_fraction_bits"] == 24
            if name != "FSSDM":
                assert r["checkpoint_sha256"] == parent["checkpoint_sha256"]
                assert set(r["attention"]) == {"downs_3","downs_4","mid_0"}
            else:
                assert set(r["attention"]) == {"downs_3","downs_4","mid_0","ups_4","ups_5","ups_6"}
            lines = (work/"matched-policy.txt").read_text().splitlines()
            assert len(lines) == 6 and lines[0] == "5"
            coefficients = []
            for policy, line in zip(routes[name],lines[1:]):
                fields = line.split()
                assert fields[6:22] == [policy[region][k] for region in REGIONS for k in FAMILIES]
                coefficients.append(fields[:6] + fields[22:])
            matched.append((r["input_sha256"],sha(work/"label.i64"),r["binary_sha256"],r["sha_config"],
                            r["affinity"],r["key_storage"],coefficients))
            result.append(dict(implementation=name,rep=rep,seed=r["seed"],class_label=r["class_label"],
                               checkpoint_sha256=r["checkpoint_sha256"],input_sha256=r["input_sha256"],
                               binary_sha256=r["binary_sha256"],policy_sha256=sha(work/"matched-policy.txt"),
                               timesteps=json.dumps(r["timesteps"]),previous=json.dumps(r["previous"]),
                               offline_s=r["offline_s"],key_server_B=r["key_server_B"],key_client_B=r["key_client_B"],
                               comm_B=r["comm_B"],server_tx_B=r["server"]["tx"],client_tx_B=r["client"]["tx"],
                               protocol_ms=r["protocol_ms"],client_latency_ms=r["latency_ms"]))
        assert matched[0] == matched[1] == matched[2], f"unmatched protocol, resource or input settings in repeat {rep}"
    return result


def cost_by_shape(routes):
    profile = read(DATA / "architecture" / PARENT / "profile.json")["operator_instances"]
    with (DATA/"cipher/operators.csv").open(encoding="utf-8-sig", newline="") as fp:
        rows = [r for r in csv.DictReader(fp) if r["operator"] == "silu" and r["purpose"] == "formal"
                and r["cost_state"] == "measured" and r["implementation"] in ("s_secant","s_gate")]
    costs = {}
    for r in rows:
        key = (r["implementation"], *(int(r[k]) for k in ("h","w","c")))
        value = int(r["key_server_B"])+int(r["key_client_B"]), int(r["comm_B"])
        if key in costs and costs[key] != value:
            raise ValueError("inconsistent per-shape byte accounting")
        costs[key] = value
    counts = {PARENT: Counter(), VARIANT: Counter()}
    calls = Counter()
    key_delta = traffic_delta = 0
    for original, revised in zip(routes[PARENT], routes[VARIANT]):
        for event in profile.values():
            if event["family"] != "silu":
                continue
            region = event["stage"]
            before, after = original[region]["silu"], revised[region]["silu"]
            counts[PARENT][before] += 1
            counts[VARIANT][after] += 1
            if before == after:
                continue
            assert (before,after) == ("s_secant","s_gate") and region in ("encoder","decoder")
            dims = tuple(event["shape"][1:])
            if len(dims) == 1:
                dims = (1,1,dims[0])
            old, new = costs[(before,*dims)], costs[(after,*dims)]
            key_delta += new[0] - old[0]
            traffic_delta += new[1] - old[1]
            calls[region] += 1
    return dict(counts=counts,replacements=calls,predicted_key_delta_B=key_delta,
                predicted_comm_delta_B=traffic_delta)


def plain_results(routes):
    timing = read(OUT / "plain_timing.json")
    assert timing["gpu"] and timing["n"] == 2000 and timing["seed"] == 343
    assert tuple(timing["timesteps"]) == TIMESTEPS and tuple(timing["previous"]) == PREVIOUS
    assert timing["manifest_sha256"] == sha(DATA/"frozen_manifest.json")
    with np.load(DATA/"split_indices.npz") as splits:
        ids = splits["validation"]
    with np.load(DATA/"step_sweep/steps5.npz") as previous_run:
        historical = previous_run["images"]
    assert hashlib.sha256(ids.tobytes()).hexdigest() == timing["validation_indices_sha256"]
    labels = None
    result = []
    for name in MODELS:
        score = read(OUT/f"{name}.metrics.json")
        assert score["n"] == timing["n"]
        with np.load(OUT/f"{name}.npz") as pack:
            np.testing.assert_array_equal(pack["reference_indices"], ids)
            np.testing.assert_array_equal(pack["timesteps"], TIMESTEPS)
            np.testing.assert_array_equal(pack["previous_timesteps"], PREVIOUS)
            if name == "FSSDM":
                expected = np.full((5,len(REGIONS),len(FAMILIES)),-1,dtype=np.int32)
            else:
                options = (SILU,EXP,RECIP,NORM)
                expected = np.array([[[choices.index(step[region][family]) for family,choices in zip(FAMILIES,options)]
                                      for region in REGIONS] for step in routes[name]],dtype=np.int32)
            np.testing.assert_array_equal(pack["codes"], expected)
            assert int(pack["seed"]) == timing["seed"]
            if labels is None:
                labels = pack["labels"]
            np.testing.assert_array_equal(pack["labels"], labels)
            assert hashlib.sha256(pack["labels"].tobytes()).hexdigest() == timing["labels_sha256"]
            assert pack["images"].dtype == np.float32 and pack["images"].shape == (len(ids),28,28)
            assert hashlib.sha256(pack["images"].tobytes()).hexdigest() == timing["models"][name]["images_sha256"]
            if name == PARENT:
                np.testing.assert_array_equal(pack["images"], historical)
        runs = [r for r in timing["runs"] if r["model"] == name]
        singles = [r for r in runs if r["batch"] == r["n"] == 1]
        full = [r for r in runs if r["batch"] == 32 and r["n"] == len(ids)]
        assert sorted(r["rep"] for r in singles) == list(range(12))
        assert sorted(r["rep"] for r in full) == list(range(3))
        ms = [r["elapsed_s"]*1000 for r in singles]
        elapsed = median(r["elapsed_s"] for r in full)
        result.append(dict(model=name,n=len(ids),seed=timing["seed"],fid=score["fid_std"],
                           kid=score["kid"],class_acc=score["class_acc"],single_ms=median(ms),
                           single_min_ms=min(ms),single_max_ms=max(ms),batch32_elapsed_s=elapsed,
                           batch32_images_per_s=len(ids)/elapsed))
    return result


def secure_summary(rows):
    summary = {}
    for model in MODELS:
        group = [r for r in rows if r["implementation"] == model]
        measures = dict(keys_GiB=[(r["key_server_B"]+r["key_client_B"])/2**30 for r in group],
                        offline_s=[r["offline_s"] for r in group],traffic_MiB=[r["comm_B"]/2**20 for r in group],
                        client_s=[r["client_latency_ms"]/1000 for r in group],protocol_s=[r["protocol_ms"]/1000 for r in group],
                        offline_plus_client_s=[r["offline_s"]+r["client_latency_ms"]/1000 for r in group])
        summary[model] = {k:dict(median=median(v),min=min(v),max=max(v),by_repeat=v) for k,v in measures.items()}
    deltas = {}
    for control in MODELS[:2]:
        deltas[control] = {k:median(100*(v/b-1) for v,b in zip(summary[VARIANT][k]["by_repeat"],
                                                               summary[control][k]["by_repeat"]))
                           for k in summary[VARIANT]}
    return summary, deltas


def main():
    parent, routes = policies()
    plain = plain_results(routes)
    secure = secure_runs(parent, routes)
    measure, change = secure_summary(secure)
    table(OUT/"secure_runs.csv", secure)
    table(OUT/"plain_summary.csv", plain)
    save(OUT/"summary.json", dict(routing=cost_by_shape(routes),secure=measure,
                                  paired_percent_change=change,plaintext=plain))


if __name__ == "__main__":
    main()
