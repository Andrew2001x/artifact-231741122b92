#!/usr/bin/env bash
set -Eeuo pipefail
cd .
export CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
"$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python" -u tools/cifar10_condition_replay.py \
  > results/cifar10_joint_fss_v1/pipeline/condition-replay-50000.log 2>&1
