#!/usr/bin/env bash
set -Eeuo pipefail
cd .
export PATH="$HOME/miniconda3/envs/ddpmsimflax_clean/bin:$PATH"
export FDM_BUILD_DIR="$PWD/build/cipher-cifar10-secure"
bash tools/cipher/build_cifar10.sh
export FDM_CIPHER_BINARY="$FDM_BUILD_DIR/benchmark-fdm"
export FDM_DIAGNOSTIC_TAG=cifar-private-rng-v3
bash tools/cifar10_primitive_diagnostics.sh
export FDM_CIPHER_RESULTS="$PWD/results/cifar10_joint_fss_v1/diagnostics-fixed"
if python tools/cipher/run_case.py calibrate tamper --h 1 --w 8 --c 1 --tag cifar-private-rng-v3 --port 43469; then
  echo 'ERROR: intentionally corrupted authenticated share was accepted'
  exit 1
fi
