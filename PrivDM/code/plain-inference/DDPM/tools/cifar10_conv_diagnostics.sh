#!/usr/bin/env bash
set -Eeuo pipefail
cd .
export PATH="$HOME/miniconda3/envs/ddpmsimflax_clean/bin:$PATH"
export FDM_BUILD_DIR="$PWD/build/cipher-cifar10-diagnostics"
bash tools/cipher/build_cifar10.sh
export FDM_CIPHER_BINARY="$FDM_BUILD_DIR/benchmark-fdm"
export FDM_CIPHER_RESULTS="$PWD/results/cifar10_joint_fss_v1/diagnostics-fixed"
for kind in conv3 conv3_down; do
  python tools/cipher/run_case.py calibrate "$kind" --h 4 --w 4 --c 2 --tag cifar-conv3-v1 --port 43569
done
