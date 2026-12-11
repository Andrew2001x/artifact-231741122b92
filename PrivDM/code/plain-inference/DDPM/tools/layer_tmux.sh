#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmux_bin="${FDM_TMUX:-$(command -v tmux || echo bin/tmux)}"
run_dir="${FDM_RUN_DIR:-results}"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$PWD/.jax_cache"
jaxpy="${FDM_GENERATOR_PYTHON:-$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python}"
metricpy="${FDM_METRICS_PYTHON:-$HOME/miniconda3/envs/sf/bin/python}"
while [[ ! -f "$run_dir"/P3/stage_status.json ]]; do
  alive=$("$tmux_bin" display-message -p -t fdm:Validation '#{pane_dead}' 2>/dev/null || true)
  [[ "$alive" == 0 ]] || { echo "P3 has no frozen control"; exit 2; }
  sleep 8
done
"$jaxpy" -m secure_diff_nas.phase p4-search
CUDA_VISIBLE_DEVICES=1 "$metricpy" -m secure_diff_nas.metrics batch --images "$run_dir/layer/L*/pilot.npz" --split pilot
"$jaxpy" -m secure_diff_nas.phase p4-validate
CUDA_VISIBLE_DEVICES=1 "$metricpy" -m secure_diff_nas.metrics batch --images "$run_dir/layer/L*/validation.npz" --split validation
"$jaxpy" -m secure_diff_nas.phase p4-freeze
