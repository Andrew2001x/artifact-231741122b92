#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run_dir="${FDM_RUN_DIR:-results}"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 JAX_COMPILATION_CACHE_DIR="$PWD/.jax_cache"
jaxpy="${FDM_GENERATOR_PYTHON:-$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python}"
metricpy="${FDM_METRICS_PYTHON:-$HOME/miniconda3/envs/sf/bin/python}"
"$jaxpy" -m secure_diff_nas.phase p3-validate
CUDA_VISIBLE_DEVICES=1 "$metricpy" -m secure_diff_nas.metrics batch --images "$run_dir/global/G*/validation.npz" --split validation
"$jaxpy" -m secure_diff_nas.phase p3-freeze
