"""Run each observed tensor shape once per paired replicate on the three SHARK roles."""
import argparse
import json
from pathlib import Path

def cases(profile_path=Path(__file__).resolve().parents[2] / "results/profile.json"):
    profile = json.loads(profile_path.read_text())["events"]
    shapes = {}
    for event in profile.values():
        shape = tuple(event["shape"][1:])
        shapes.setdefault(event["family"], set()).add(shape)
    rows = []
    for shape in sorted(shapes["silu"]):
        h, w, c = (1, 1, shape[0]) if len(shape) == 1 else shape
        rows.append(("silu", ("native", "s_secant", "s_gate"), h, w, c, 1))
    for h, w in sorted(shapes["softmax"]):
        rows.extend([("exp", ("native", "e_secant", "e_pow4"), h, w, 1, w),
                     ("recip", ("native", "r_secant", "r_residual"), h, 1, 1, w),
                     ("softmax", ("native", "r_secant", "r_residual", "e_pow4-r_secant"), h, w, 1, w)])
    for h, w, c in sorted(shapes["groupnorm"]):
        for op in ("norm", "norm_affine"):
            rows.append((op, ("native", "g_secant", "g_quadratic"), h, w, c, 1))
    return rows


if __name__ == "__main__":
    from run_case import ROOT, run, write_json

    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=42069)
    p.add_argument("--gate", action="store_true", help="One reference check per implementation and tensor shape")
    a = p.parse_args()
    # Numerical checks are diagnostics. The formal runs measure successful role
    # completion and bilateral byte counts regardless of Q24 agreement.
    out = ROOT / "results/cipher/control/operator-validation.json"
    rows = cases()
    if a.gate:
        report = []
        for op, variants, h, w, c, cols in rows:
            for v in variants:
                r = run((op, v, h, w, c, cols, 1, 0), "validation", a.port)
                report.append(dict(op=op, variant=v, shape=[h,w,c], cols=cols,
                                   status=r["status"], path=r["path"]))
                write_json(out, report)
    else:
        for rep in range(3):
            for op, variants, h, w, c, cols in rows:
                for k in range(len(variants)):
                    v = variants[(k + rep) % len(variants)]
                    run((op, v, h, w, c, cols, 1, rep), "", a.port)
