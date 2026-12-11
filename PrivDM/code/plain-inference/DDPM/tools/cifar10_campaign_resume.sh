#!/usr/bin/env bash
set -Eeuo pipefail
cd .
state="$PWD/results/cifar10_joint_fss_v1"
exec 8>"$state/pipeline/continuation.lock"
flock -n 8 || exit 0
exec > >(tee -a "$state/pipeline/teacher-continue.log") 2>&1
export FDM_CONFIG="$state/deployment-runtime.yaml"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# Avoid the GPU repeatedly associated with runtime faults, retaining four RTX 3090 workers.
export FDM_EXCLUDE_GPUS=0
echo "[$(date -Is)] Resume campaign after compiler-lowering repair; reuse completed assets and frozen budgets."
if [[ "${FDM_TIMESTEP_REPAIR_PREFLIGHT:-0}" == 1 ]]; then
  py="$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python"
  export XLA_FLAGS="$($py -c 'from secure_diff_nas.cifar10_campaign import COMPILER_FLAGS; print(COMPILER_FLAGS)')"
  CUDA_VISIBLE_DEVICES=0 "$py" -u implement-stage/check_timestep_gradient.py
  echo "[$(date -Is)] Start actual timestep rank-0 160-update smoke before resuming the full queue."
  CUDA_VISIBLE_DEVICES=0 FDM_SEARCH_SHARING=timestep FDM_SEARCH_UPDATES=160 \
    "$py" -u -m secure_diff_nas.cifar10_search search --rank 0 \
    >> "$state/pipeline/logs/timestep-search-0-160.log" 2>&1
fi
"$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python" -u -m secure_diff_nas.cifar10_campaign \
  --config "$FDM_CONFIG" --metrics-python "$HOME/miniconda3/envs/sf/bin/python"
