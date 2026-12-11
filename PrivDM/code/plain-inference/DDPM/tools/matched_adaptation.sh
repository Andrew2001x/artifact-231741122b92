#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$PWD/.jax_cache"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=3 PYTHONUNBUFFERED=1
py="${FDM_GENERATOR_PYTHON:-$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python}"
metrics="${FDM_METRICS_PYTHON:-$HOME/miniconda3/envs/sf/bin/python}"
[[ -n "${TMUX:-}" ]] || { echo 'Run this job in tmux'; exit 2; }
"$py" -m secure_diff_nas.matched_adaptation plan
pids=(); gpus=(0 1 2 3 4)
for gpu in "${gpus[@]}"; do
  CUDA_VISIBLE_DEVICES="$gpu" "$py" -m secure_diff_nas.matched_adaptation run --shard "$gpu" --workers 5 >"results/logs/matched-$gpu.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
[[ "$status" == 0 ]] || exit "$status"
CUDA_VISIBLE_DEVICES=1 "$metrics" -m secure_diff_nas.metrics batch --images 'results/matched_adaptation/*/validation.npz' --split validation
"$py" -m secure_diff_nas.matched_adaptation summarize
