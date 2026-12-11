#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmux_bin="${FDM_TMUX:-$(command -v tmux || echo bin/tmux)}"
run_dir="${FDM_RUN_DIR:-results}"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$PWD/.jax_cache"
py="${FDM_GENERATOR_PYTHON:-$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python}"
metrics="${FDM_METRICS_PYTHON:-$HOME/miniconda3/envs/sf/bin/python}"
while [[ ! -f "$run_dir"/frozen_manifest.json ]]; do
  alive=$("$tmux_bin" display-message -p -t fdm:Freeze '#{pane_dead}' 2>/dev/null || true)
  [[ "$alive" == 0 ]] || { echo "Explicit frozen manifest required"; exit 2; }
  sleep 8
done
"$py" -m secure_diff_nas.phase get-test
gpus=(0 2 3)
pids=()
for i in "${!gpus[@]}"; do
  CUDA_VISIBLE_DEVICES="${gpus[i]}" "$py" -m secure_diff_nas.phase generate-final --index "$i" --workers "${#gpus[@]}" >>"$run_dir/logs/P6-sample-$i.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
[[ "$status" == 0 ]] || exit "$status"
CUDA_VISIBLE_DEVICES=1 "$metrics" -m secure_diff_nas.metrics batch --images "$run_dir/final/*/seed*.npz" --split test --source &
metric_pid=$!
CUDA_VISIBLE_DEVICES=0 "$py" -m secure_diff_nas.phase sweep
wait "$metric_pid"
CUDA_VISIBLE_DEVICES=1 "$metrics" -m secure_diff_nas.metrics batch --images "$run_dir/step_sweep/steps*.npz" --split validation
"$py" -m secure_diff_nas.cli report --config "${FDM_CONFIG:-secure_diff_nas/configs/mnist_final.yaml}"
"$py" -m secure_diff_nas.cli export --config "${FDM_CONFIG:-secure_diff_nas/configs/mnist_final.yaml}"
