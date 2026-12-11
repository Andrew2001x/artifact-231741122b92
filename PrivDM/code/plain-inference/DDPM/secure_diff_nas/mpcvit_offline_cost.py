"""Calibrate the offline dealer-time and key-byte estimates from SHARK measurements."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from .io import read, save, sha
from .mpcvit_config import ARCHIVE, OUT
from .site_space import AUDIT, OUT as SITE, measured, uniform


MODEL_FILE = OUT / "offline-cost-model.json"
VERSION = "offline-time-key-v1"
FIELDS = ("offline_s", "key_B", "comm_B")
GIB = 2**30


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def operator_prices(with_online=False):
    old = read(SITE / "cost-table.json")
    historical = defaultdict(list)
    for r in csv_rows(Path("results/cipher/operators.csv")):
        if (r["purpose"], r["cost_state"], r["status"], r["calls"]) != ("formal", "measured", "complete", "1"):
            continue
        variant = r["implementation"]
        if r["operator"] == "softmax" and variant.startswith("r_"):
            variant = "e_secant-" + variant
        key = "|".join((r["operator"], variant, r["h"], r["w"], r["c"]))
        historical[key].append(r)

    prices = {}
    for key, entry in old.items():
        if entry["source"] == "operators_summary.csv":
            samples = historical[key]
        elif entry["source"] == "site-v1":
            samples = []
            for attempt in entry["receipts"]:
                receipt = read(SITE / "cipher" / Path(attempt).parent / "complete.json")
                circuit = "|".join(str(receipt[f]) for f in ("kind", "variant", "h", "w", "c"))
                if (receipt["path"] != attempt or circuit != key or receipt["tag"] != "site-v1"
                        or receipt["steps"] != 1 or not receipt["cost_measured"] or receipt["status"] != "complete"):
                    raise ValueError(f"Invalid SHARK operator receipt for {key}")
                samples.append(receipt)
        else:
            raise ValueError(f"Unknown SHARK measurement source for {key}")

        samples = sorted(samples, key=lambda s: int(s["rep"]))
        if [int(s["rep"]) for s in samples] != [0, 1, 2] or entry["n"] != 3:
            raise ValueError(f"Expected three distinct repetitions for {key}")
        times = [float(s["offline_s"]) for s in samples]
        keys = [int(s["key_server_B"]) + int(s["key_client_B"]) for s in samples]
        traffic = [int(s["comm_B"]) for s in samples]
        if (not np.all(np.isfinite(times)) or min(times) <= 0
                or median(keys) != entry["key_B"] or median(traffic) != entry["comm_B"]):
            raise ValueError(f"Invalid offline cost or inconsistent byte counts for {key}")
        prices[key] = dict(offline_s=median(times), key_B=median(keys), comm_B=median(traffic),
                           offline_s_repetitions=times, source=entry["source"])
        if with_online:
            online=[float(s["latency_ms"] if "latency_ms" in s else s["client_latency_ms"])/1000
                    for s in samples]
            if not np.isfinite(online).all() or min(online)<=0:
                raise ValueError(f"Invalid client online time for {key}")
            prices[key]["online_s"]=median(online)
    return prices


def fit_time(features, seconds):
    """Nonnegative least squares in two dimensions, anchored at the measured control."""
    if np.linalg.matrix_rank(features) != 2:
        raise ValueError("Route measurements cannot identify both timing coefficients")
    fit = np.linalg.lstsq(features, seconds, rcond=None)[0]
    if np.all(fit >= 0):
        return fit
    # A constrained optimum then lies on one of the two axes (including zero).
    axes = np.diag(np.maximum(0., (features.T @ seconds) / (features**2).sum(axis=0)))
    return min(axes, key=lambda weights: np.linalg.norm(features @ weights - seconds))


def request_rows(folder, id_column):
    groups = defaultdict(list)
    for row in csv_rows(folder / "secure-runs.csv"):
        groups[row[id_column]].append(row)
    for name, rows in groups.items():
        if sorted(int(r["rep"]) for r in rows) != [0, 1, 2]:
            raise ValueError(f"Invalid complete-request repetitions for {name}")
        if any(not np.isfinite(float(r["offline_s"])) or float(r["offline_s"]) <= 0 for r in rows):
            raise ValueError(f"Invalid complete-request dealer time for {name}")
    return groups


def medians(rows):
    return np.array([median(float(r[f]) for r in rows) for f in FIELDS])


def model_changes(raw, coefficients):
    seconds = coefficients[0] * raw[0] + coefficients[1] * (raw[1] / GIB)
    return seconds, raw[1], raw[2]


def build_calibration():
    prices = operator_prices()
    sites = read(AUDIT)["sites"]
    pairs = read(SITE / "space.json")["pairs"]
    ref = uniform("uniform", pairs)
    base_ops = measured(ref, pairs, prices, sites, FIELDS)
    old_runs = request_rows(SITE, "name")
    old_control = read(SITE / "selection.json")["uniform_control"]
    old_medians = medians(old_runs["SiteNAS-" + old_control])
    features, targets, route_ids = [], [], []
    for name, runs in sorted(old_runs.items()):
        if not name.startswith("SiteNAS-") or name == "SiteNAS-" + old_control:
            continue
        key = name.split("-", 1)[1]
        action = read(SITE / "refits" / key / "candidate.json")["action"]
        raw = measured(action, pairs, prices, sites, FIELDS) - base_ops
        actual = medians(runs) - old_medians
        if raw[1] != actual[1]:
            raise ValueError(f"Operator table disagrees with request key size for {key}")
        features.append((raw[0], raw[1] / GIB))
        targets.append(actual[0])
        route_ids.append(key)
    features, targets = np.array(features), np.array(targets)
    coefficients = fit_time(features, targets)
    cross_validation = []
    for i, key in enumerate(route_ids):
        keep = np.arange(len(route_ids)) != i
        pred = float(features[i] @ fit_time(features[keep], targets[keep]))
        cross_validation.append(dict(id=key, measured_delta_s=targets[i], predicted_delta_s=pred,
                                     absolute_error_s=abs(pred - targets[i])))

    lock = read(ARCHIVE / "freeze.json")
    archived = request_rows(ARCHIVE, "id")
    archived_control = read(ARCHIVE / "refits" / lock["uniform"] / "candidate.json")["actions"]
    if archived_control != [ref] * 5:
        raise ValueError("Archived time and key budgets use a different route")
    anchor = medians(archived[lock["uniform"]])
    actions = lock["models"][lock["selected"]]["actions"]
    raw = sum(measured(a, pairs, prices, sites, FIELDS) / 5 for a in actions) - base_ops
    predicted = anchor + model_changes(raw, coefficients)
    actual = medians(archived[lock["selected"]])
    if actual[1] != predicted[1]:
        raise ValueError("Key estimate disagrees with the held-out five-step route")
    errors = [v["absolute_error_s"] for v in cross_validation]
    sources = [AUDIT, SITE / "space.json", SITE / "cost-table.json", Path("results/cipher/operators.csv"),
               SITE / "secure-runs.csv", ARCHIVE / "secure-runs.csv", ARCHIVE / "freeze.json"]
    return dict(version=VERSION, fields=list(FIELDS), operator_prices=prices,
                anchor=dict(zip(FIELDS, anchor)), uniform_id=lock["uniform"],
                coefficient_operator_seconds=coefficients[0], coefficient_seconds_per_GiB=coefficients[1],
                calibration_route_ids=route_ids, leave_one_route_out=cross_validation,
                calibration_mae_s=float(np.mean(errors)), calibration_max_error_s=max(errors),
                held_out=dict(id=lock["selected"], measured=dict(zip(FIELDS, actual)),
                              predicted=dict(zip(FIELDS, predicted))),
                source_sha256={str(p.as_posix()): sha(p) for p in sources})


def prepare():
    if not MODEL_FILE.is_file():
        save(MODEL_FILE, build_calibration())
    result = read(MODEL_FILE)
    if result["version"] != VERSION or result["fields"] != list(FIELDS):
        raise ValueError(f"Unexpected cost model in {MODEL_FILE}")
    return result


if __name__ == "__main__":
    model = prepare()
    print(f"{MODEL_FILE}: {len(model['operator_prices'])} measured circuits, "
          f"leave-one-route-out MAE {model['calibration_mae_s']:.3f} s")
