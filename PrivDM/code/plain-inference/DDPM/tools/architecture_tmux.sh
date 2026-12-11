#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmux_bin="${FDM_TMUX:-$(command -v tmux || echo bin/tmux)}"
run_dir="${FDM_RUN_DIR:-results}"
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$PWD/.jax_cache"
py="${FDM_GENERATOR_PYTHON:-$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python}"
metrics="${FDM_METRICS_PYTHON:-$HOME/miniconda3/envs/sf/bin/python}"
while [[ ! -f "$run_dir"/P4/stage_status.json ]]; do
  alive=$("$tmux_bin" display-message -p -t fdm:P4 '#{pane_dead}' 2>/dev/null || true)
  [[ "$alive" == 0 ]] || { echo "P4 has no frozen schedule"; exit 2; }
  sleep 8
done
if [[ ! -f "$run_dir"/architecture/train_shortlist.json ]]; then
  JAX_PLATFORMS=cpu "$py" -m secure_diff_nas.phase p5-enumerate
fi
gpus=(0 2 3)
pids=()
for i in "${!gpus[@]}"; do
  CUDA_VISIBLE_DEVICES="${gpus[i]}" "$py" -m secure_diff_nas.phase p5-train --index "$i" >"$run_dir/logs/P5-train-$i.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
[[ "$status" == 0 ]] || exit "$status"
CUDA_VISIBLE_DEVICES=1 "$metrics" -m secure_diff_nas.metrics batch --images "$run_dir/architecture/A*/validation.npz" --split validation
for phase in pre_adaptation post_adaptation; do
  CUDA_VISIBLE_DEVICES=1 "$metrics" -m secure_diff_nas.metrics batch --images "$run_dir/architecture/A*/$phase.npz" --split calibration
done
"$py" -m secure_diff_nas.phase p5-freeze
