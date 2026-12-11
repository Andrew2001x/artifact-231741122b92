#!/usr/bin/env bash
set -Eeuo pipefail
cd .
export FDM_CONFIG="$PWD/secure_diff_nas/configs/cifar10_search.yaml"
export CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
mkdir -p implement-stage
"$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python" -u -m tools.cifar10_search_kernel_check \
  > implement-stage/cifar10-search-kernel-check.log 2>&1
