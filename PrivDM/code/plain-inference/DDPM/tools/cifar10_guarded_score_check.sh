#!/usr/bin/env bash
set -Eeuo pipefail
cd .
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
"$HOME/miniconda3/envs/sf/bin/python" -u tools/cifar10_guarded_score_check.py \
  > results/cifar10_joint_fss_v1/pipeline/guarded-score-check.log 2>&1
