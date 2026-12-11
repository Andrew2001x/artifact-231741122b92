#!/usr/bin/env bash
set -Eeuo pipefail
cd .
step="${1:?checkpoint update count is required}"
[[ "$step" =~ ^[0-9]+$ ]] || exit 2
export FDM_CONFIG="$PWD/secure_diff_nas/configs/cifar10_search.yaml"
export CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
py="$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python"
metrics="$HOME/miniconda3/envs/sf/bin/python"
state="$PWD/results/cifar10_joint_fss_v1"
exec 9>"$state/pipeline/checkpoint-eval-$step.lock"
flock -n 9 || exit 0
exec > >(tee -a "$state/pipeline/checkpoint-eval-$step.log") 2>&1
test -f "$state/teacher/ema-$step.npz"
"$py" -u -m secure_diff_nas.cifar10_teacher_gate sample --step "$step"
"$metrics" -u -m secure_diff_nas.cifar10_teacher_gate score --step "$step"
