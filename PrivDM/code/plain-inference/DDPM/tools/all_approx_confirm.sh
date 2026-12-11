#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -n ${TMUX:-} ]]
taskset -pc 16-23 "$$" >/dev/null
export CUDA_VISIBLE_DEVICES="$2" XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$PWD/.jax_cache"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD"
gen="$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python"
score="$HOME/miniconda3/envs/sf/bin/python"
root=results/all_approx
case "$1" in
  select) exec "$gen" tools/select_all_approx.py ;;
  warm-control) exec "$gen" -m secure_diff_nas.all_approx train native_control --seed 2342 --stops 3000 ;;
esac
while [[ ! -s "$root/frozen.json" ]]; do sleep 5; done
read -r model warm image < <("$gen" -c 'import json; m=json.load(open("results/all_approx/frozen.json"))["model"]; print(m["name"],m.get("warm_updates",m["updates"]),m.get("image_updates",0))')
mode=$1
if [[ $mode == score ]]; then
    files=()
    for noise in 1343 1344 1345; do
        files+=("$root/test/native5/noise$noise.npz" "$root/test/native_control/seed2342/noise$noise.npz")
        for init in 2342 2343 2344; do files+=("$root/test/$model/seed$init/noise$noise.npz"); done
    done
    exec "$score" -m secure_diff_nas.all_approx_score test --wait "${files[@]}"
fi
seed=${3:-2342}
if [[ $mode == baseline ]]; then
    model=native5
    out="$root/test/$model"
    opt=()
else
    if [[ $mode == control ]]; then model=native_control; fi
    base="$root/students/$model/seed$seed"
    if [[ ! -s "$base/u$warm/configuration.json" ]]; then
        "$gen" -m secure_diff_nas.all_approx train "$model" --seed "$seed" --stops "$warm"
    fi
    weights="$base/u$warm/checkpoint.npz"
    if (( image > 0 )); then
        if [[ ! -s "$base/image$warm-$image/configuration.json" ]]; then
            "$gen" -m secure_diff_nas.all_approx_image_fit "$model" --seed "$seed" --warm "$warm" --stops "$image"
        fi
        weights="$base/image$warm-$image/checkpoint.npz"
    fi
    out="$root/test/$model/seed$seed"
    opt=(--weights "$weights")
fi
for noise in 1343 1344 1345; do
    file="$out/noise$noise.npz"
    if [[ ! -s $file ]]; then
        "$gen" -m secure_diff_nas.all_approx sample "$model" test "$file" --seed "$noise" "${opt[@]}"
    fi
done
