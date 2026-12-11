#!/usr/bin/env bash
set -Eeuo pipefail
cd .
export FDM_CONFIG="$PWD/secure_diff_nas/configs/cifar10_search.yaml"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
py="$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python"
metrics="$HOME/miniconda3/envs/sf/bin/python"
state="$PWD/results/cifar10_joint_fss_v1"
mkdir -p "$state/pipeline/logs"
exec 9>"$state/pipeline/early-quality-50000.lock"
flock -n 9 || exit 0
exec > >(tee -a "$state/pipeline/early-quality-50000.log") 2>&1
echo "$(date -Is) start: EMA checkpoint 50000, 10000 samples, 50 DDIM steps"
(
  exec 8>"$state/pipeline/classifier.lock"
  flock 8
  if [[ ! -f "$state/classifier.json" ]]; then
    CUDA_VISIBLE_DEVICES=1 "$metrics" -u -m secure_diff_nas.metrics classifier --config "$FDM_CONFIG"
  fi
) > "$state/pipeline/logs/early-classifier.log" 2>&1 &
classifier_pid=$!
CUDA_VISIBLE_DEVICES=2 "$py" -u -m secure_diff_nas.cifar10_teacher_gate sample --step 50000 \
  > "$state/pipeline/logs/early-sample-50000.log" 2>&1 &
sample_pid=$!
wait "$sample_pid"
echo "$(date -Is) completed image generation"
wait "$classifier_pid"
echo "$(date -Is) completed independent classifier training"
CUDA_VISIBLE_DEVICES=2 "$metrics" -u -m secure_diff_nas.cifar10_teacher_gate score --step 50000 \
  2>&1 | tee "$state/pipeline/logs/early-score-50000.log"
echo "$(date -Is) completed teacher/gate-50000/quality.json"
