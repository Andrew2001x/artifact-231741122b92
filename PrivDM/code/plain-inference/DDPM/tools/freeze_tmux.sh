#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmux_bin="${FDM_TMUX:-$(command -v tmux || echo bin/tmux)}"
run_dir="${FDM_RUN_DIR:-results}"
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$PWD/.jax_cache"
py="${FDM_GENERATOR_PYTHON:-$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python}"
metrics="${FDM_METRICS_PYTHON:-$HOME/miniconda3/envs/sf/bin/python}"
while [[ ! -f "$run_dir"/P5/stage_status.json ]]; do
  alive=$("$tmux_bin" display-message -p -t fdm:P5 '#{pane_dead}' 2>/dev/null || true)
  [[ "$alive" == 0 ]] || { echo "P5 results required"; exit 2; }
  sleep 8
done
[[ ! -s "$run_dir"/frozen_manifest.json ]] || exit 0
"$py" -m secure_diff_nas.phase ablation-plan
pids=()
for i in 0 1; do
  CUDA_VISIBLE_DEVICES=$((2*i)) "$py" -m secure_diff_nas.phase ablation-train --index "$i" >"$run_dir/logs/ablation-train-$i.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
[[ "$status" == 0 ]] || exit "$status"
if compgen -G "$run_dir/arch_ablation/architecture_*/validation.npz" >/dev/null; then
  CUDA_VISIBLE_DEVICES=1 "$metrics" -m secure_diff_nas.metrics batch --images "$run_dir/arch_ablation/architecture_*/validation.npz" --split validation
fi
"$py" -m secure_diff_nas.phase freeze-final
