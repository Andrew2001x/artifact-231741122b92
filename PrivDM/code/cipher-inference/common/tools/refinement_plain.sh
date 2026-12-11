#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../plain-inference/DDPM"
[[ -n ${TMUX:-} ]] || { echo 'Start this worker inside tmux.' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="${FDM_PLAIN_GPU:-4}" XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$PWD/.jax_cache" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
generator="${FDM_GENERATOR_PYTHON:-$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python}"
metrics="${FDM_METRICS_PYTHON:-$HOME/miniconda3/envs/sf/bin/python}"
taskset -c 16-21 "$generator" -u -m secure_diff_nas.refinement_plain
for model in FSSDM A32d2_decoder A32d2_encdec_gate; do
    taskset -c 16-21 "$metrics" -u -m secure_diff_nas.metrics score \
        --split validation --images "results/cipher_refinement/$model.npz"
done
