#!/usr/bin/env bash
set -Eeuo pipefail
cd .
export FDM_CONFIG="$PWD/secure_diff_nas/configs/cifar10_search.yaml"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
metrics="$HOME/miniconda3/envs/sf/bin/python"
state="$PWD/results/cifar10_joint_fss_v1"
exec > >(tee -a "$state/pipeline/early-quality-50000-recovery.log") 2>&1
(
  exec 8>"$state/pipeline/classifier.lock"
  flock 8
  if [[ ! -f "$state/classifier.json" ]]; then
    CUDA_VISIBLE_DEVICES=1 "$metrics" -u -m secure_diff_nas.metrics classifier --config "$FDM_CONFIG"
  fi
)
while [[ ! -f "$state/teacher/gate-50000/images.npz" ]]; do sleep 20; done
CUDA_VISIBLE_DEVICES=2 "$metrics" -u -m secure_diff_nas.cifar10_teacher_gate score --step 50000
