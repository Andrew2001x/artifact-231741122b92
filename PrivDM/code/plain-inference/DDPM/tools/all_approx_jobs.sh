#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -n ${TMUX:-} ]]
taskset -pc 16-23 "$$" >/dev/null
export CUDA_VISIBLE_DEVICES="$2" XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$PWD/.jax_cache"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
generator="$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python"
metrics="$HOME/miniconda3/envs/sf/bin/python"
out=results/all_approx
case "$1" in
  teacher)
    "$generator" -m secure_diff_nas.all_approx cache
    for model in native5 native50; do
      for split in pilot validation; do
        file="$out/controls/$model/$split.npz"
        "$generator" -m secure_diff_nas.all_approx sample "$model" "$split" "$file"
        "$metrics" -m secure_diff_nas.metrics score --split "$split" --images "$file"
      done
    done
    ;;
  train)
    while [[ ! -s "$out/teacher50-states.json" ]]; do sleep 5; done
    "$generator" -m secure_diff_nas.all_approx train "$3" --seed "${4:-2342}" --stops 400 1200 3000
    ;;
  image)
    "$generator" -m secure_diff_nas.all_approx_image_fit "$3" --seed "${4:-2342}" --stops "${@:5}"
    ;;
  score)
    shift 2
    for n in 400 1200 3000; do
      for name in "$@"; do
        for split in pilot validation; do
          file="$out/students/$name/seed2342/u$n/$split.npz"
          while [[ ! -s "$file" ]]; do sleep 5; done
          if [[ ! -s "${file%.npz}.metrics.json" ]]; then
            "$metrics" -m secure_diff_nas.metrics score --split "$split" --images "$file"
          fi
        done
      done
    done
    ;;
esac
