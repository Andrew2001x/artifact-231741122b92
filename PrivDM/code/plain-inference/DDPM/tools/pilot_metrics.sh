#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmux_bin="${FDM_TMUX:-$(command -v tmux || echo bin/tmux)}"
run_dir="${FDM_RUN_DIR:-results}"
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
py="${FDM_METRICS_PYTHON:-$HOME/miniconda3/envs/sf/bin/python}"
if [[ ! -s "$run_dir"/classifier.pt || ! -s "$run_dir"/classifier.json ]]; then
  "$py" -m secure_diff_nas.metrics classifier
fi
while true; do
  "$py" -m secure_diff_nas.metrics batch --images "$run_dir/global/G*/pilot.npz" --split pilot
  done_count=$(find "$run_dir"/global -name run.json | wc -l)
  pending=$(find "$run_dir"/global -name pilot.npz | wc -l)
  scored=$(find "$run_dir"/global -name pilot.metrics.json | wc -l)
  if [[ "$done_count" -eq 81 && "$pending" -eq "$scored" ]]; then break; fi
  if [[ "$("$tmux_bin" display-message -p -t fdm:P3 '#{pane_dead}')" == 1 && "$done_count" -lt 81 ]]; then
    echo "Sampling exited after $done_count terminal records" >&2
    exit 2
  fi
  sleep 10
done
