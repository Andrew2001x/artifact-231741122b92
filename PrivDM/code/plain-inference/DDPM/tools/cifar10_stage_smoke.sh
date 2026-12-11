#!/usr/bin/env bash
set -Eeuo pipefail
cd .
mkdir -p implement-stage
export FDM_CONFIG="$PWD/secure_diff_nas/configs/cifar10_search.yaml"
export CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
"$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python" -u -m secure_diff_nas.cifar10_stage_smoke \
  --output implement-stage/cifar10-stage-smoke.json > implement-stage/cifar10-stage-smoke.log 2>&1
