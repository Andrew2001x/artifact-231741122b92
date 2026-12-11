"""Build an instrumented translation unit from the pinned, unchanged FSSDM source."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'models.json').is_file()) / 'code/plain-inference/DDPM'
sys.path.insert(0,str(ROOT))
SOURCE = ROOT / "upstream/FSSDM/code/cipher-inference/DDPM2/benchmarks/ddpm.cpp"
DIGEST = "49d8e07dba632800f100dc8ff42e6c3d96350e10dfcf157f021f1ce9764aa80e"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected upstream source around {old!r}")
    return source.replace(old, new)


def generate(dest):
    dest.mkdir(parents=True, exist_ok=True)
    raw = SOURCE.read_bytes().replace(b"\r\n", b"\n")
    # The release is also distributed verbatim with CRLF in some checkouts.
    if DIGEST not in {hashlib.sha256(b).hexdigest() for b in (raw, raw.replace(b"\n", b"\r\n"))}:
        raise ValueError("The supplied DDPM2 snapshot differs from the verified release")
    source = raw.decode()
    source = replace_once(source, "static void start_total_eval_profile()",
                          '#include "measure.hpp"\n\nstatic void start_total_eval_profile()')
    source = replace_once(source, "static int reciprocal_norm_iters_from_softmax_cols",
                          '#include "tables.hpp"\n\nstatic int reciprocal_norm_iters_from_softmax_cols')
    source = replace_once(source, "const auto cfg = make_secure_norm_approx_config();",
                          "const auto cfg = make_secure_norm_approx_config(study_matched_norm ? study_norm_epsilon : kNormEps);")
    source = replace_once(source, "auto inv_std = approx_inv_std_from_var(var_eps, f, cfg, max_inv_std);",
                          "auto inv_std = study_norm_table ? study_table(var_eps, *study_norm_table) "
                          ": approx_inv_std_from_var(var_eps, f, cfg, max_inv_std);")
    source=replace_once(source,'auto inv_std = scale_public(r, rsqrt_scale_from_shift(fp_bits));',
                        'auto inv_std = study_correct_norm_scale ? mul_qf(r, scale) : scale_public(r, rsqrt_scale_from_shift(fp_bits));')
    source = replace_once(source, "    share_model(model);",
                          "    study_start();\n    share_model(model);")
    reveal = "auto out_plain = profiled_auth_reveal_to_owner_authenticated(sample, CLIENT, OP_RECONSTRUCT);"
    source = replace_once(source, reveal, reveal + '\n    study_finish("request");')
    source = replace_once(source, "int main(int argc, char **argv)", "int released_ddpm_main(int argc, char **argv)")
    (dest / "ddpm-instrumented.inc").write_text(source)
    cfg={}
    if os.environ.get('FDM_CONFIG'):
        from secure_diff_nas.cli import config
        cfg=config(Path(os.environ['FDM_CONFIG']))
    specs = json.loads((ROOT / cfg.get('operator_coefficients','results/operator_coefficients.json')).read_text())
    selected = ["s_secant", "e_secant", "e_bucket", "g_gain", "g_secant", "g_quadratic"]
    selected += [f"{name}_{cols}" for cols in cfg.get('row_lengths',(49,196)) for name in ("r_secant", "r_bucket", "r_residual")]
    specs["s_even"] = {"knots": [], "coeff": [[specs["s_even"]["c0"], specs["s_even"]["c2"]]]}
    specs["e_cubic"] = {"knots": specs["e_cubic"]["anchors"], "coeff": [specs["e_cubic"]["weights"]]}
    selected.extend(("s_even", "e_cubic"))
    with (dest / "tables.inc").open("w") as out:
        for name in selected:
            spec = specs[name]
            knots = ", ".join(map(repr, spec["knots"]))
            coeffs = ",\n".join("{" + ", ".join(map(repr, row)) + "}" for row in spec["coeff"])
            out.write('{"%s", {{%s}, {%s}}},\n' % (name, knots, coeffs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    generate(parser.parse_args().build)
