#!/usr/bin/env bash
set -Eeuo pipefail
cd .
export FDM_CONFIG="$PWD/secure_diff_nas/configs/cifar10_search.yaml"
export CUDA_VISIBLE_DEVICES=3 XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
used="$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits)"
if (( used >= 500 )); then echo 'timing deferred: GPU 3 is occupied'; exit 0; fi
"$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python" -u -m tools.cifar10_distill_timing \
  > results/cifar10_joint_fss_v1/pipeline/distillation-timing.log 2>&1
