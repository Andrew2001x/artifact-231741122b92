#!/usr/bin/env bash
set -Eeuo pipefail
cd .
export PATH="$HOME/miniconda3/envs/ddpmsimflax_clean/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16
export FDM_BUILD_DIR="$PWD/build/cipher-cifar10-secure" FDM_USE_BUILT_SHARK=1
export FDM_CIPHER_BINARY="$FDM_BUILD_DIR/benchmark-fdm"
export FDM_DIAGNOSTIC_TAG=cifar-private-rng-v3
state="$PWD/results/cifar10_joint_fss_v1/pipeline"
exec 9>"$state/capacity-controller.lock"
flock -n 9 || exit 0
exec > >(tee -a "$state/adapt-resume.log") 2>&1
python -m compileall -q secure_diff_nas tools/cipher/cifar10_capacity.py
if [[ ! -f "$PWD/results/cifar10_joint_fss_v1/secure/backend-manifest.json" ]]; then
  if [[ ! -x "$FDM_CIPHER_BINARY" ]]; then bash tools/cipher/build_cifar10.sh; fi
  bash tools/cifar10_primitive_diagnostics.sh
  python tools/cipher/cifar10_capacity.py
fi
python -m secure_diff_nas.cifar10_m0 secure-capacity --output "$state/secure-capacity.json"
flock "$state/teacher.lock" python -m secure_diff_nas.cifar10_train --seed 3341 --steps 90000 --micro 8
