"""Compare the released and frozen Softmax circuits on the archived Q24 calibration rows."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secure_diff_nas.ledger import operator_cost, reference
from tools.cipher import fixed


def main():
    data = ROOT / "results"
    final = data / "all_approx"
    policy = json.loads((final / "frozen.json").read_text(encoding="utf-8"))["model"]["policy"]
    width = 196
    with np.load(data / "calibration_activations.npz") as archive:
        arrays = (archive[k] for k in archive.files if k.endswith("/softmax"))
        logits = np.concatenate([a for a in arrays if a.shape[-1] == width])
    target = softmax(logits.astype(np.float64), axis=-1)
    encoded = fixed.enc(logits)
    frozen_pair = (policy["exp"], policy["recip"])
    circuits = [
        ("FSSDM", "native", "native", reference("softmax", 1, width)),
        ("Frozen student", *frozen_pair, operator_cost("softmax", frozen_pair, 1, width, 1e-6, 256).vector()),
    ]
    measurements = []
    for name, exp, reciprocal, counts in circuits:
        probabilities = fixed.OPS.decode(fixed.softmax(encoded, reciprocal, exp))
        if probabilities.shape != target.shape or not np.isfinite(probabilities).all():
            raise ValueError(f"Invalid Q24 output for {name}")
        row_errors = np.abs(probabilities.sum(axis=-1) - 1)
        worst_row = int(row_errors.argmax())
        scores = encoded[worst_row]
        weights = fixed.exponential(scores - scores.max(), exp)
        measurements.append(dict(model=name, exponential=exp, reciprocal=reciprocal,
                                 mae=float(np.abs(probabilities - target).mean()),
                                 row_sum_max=float(row_errors[worst_row]), row_sum_median=float(np.median(row_errors)),
                                 worst_row_index=worst_row, worst_row_weight_sum=float(fixed.OPS.decode(weights).sum()),
                                 products=counts[0], shifts=counts[1], comparisons=counts[2]))
    report = dict(case="teacher_calibration_b196", precision="fx24", rows=len(logits), width=width,
                  q24_input_sha256=hashlib.sha256(encoded.astype("<i8").tobytes()).hexdigest(),
                  target="FP64 Softmax of the original teacher logits", measurements=measurements)
    out = final / "attention_operator_comparison.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)


if __name__ == "__main__":
    main()
