#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run_dir="${FDM_RUN_DIR:-results}"
root=$PWD
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$root/.jax_cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
py="${FDM_GENERATOR_PYTHON:-$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python}"
mkdir -p "$run_dir"/logs
if [[ ! -f "$run_dir"/hybrid_diagnostics.json ]]; then
  CUDA_VISIBLE_DEVICES=0 "$py" -m secure_diff_nas.search --diagnostics 2>&1 | tee -a "$run_dir"/logs/P3-diagnostics.log
fi
gpus=(0 2 3)
pids=()
for i in "${!gpus[@]}"; do
  CUDA_VISIBLE_DEVICES="${gpus[i]}" "$py" -m secure_diff_nas.search --workers "${#gpus[@]}" --shard "$i" >"$run_dir/logs/P3-shard-$i.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"
