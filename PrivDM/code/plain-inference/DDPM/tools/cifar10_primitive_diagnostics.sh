#!/usr/bin/env bash
set -Eeuo pipefail
cd .
export FDM_CIPHER_BINARY="${FDM_CIPHER_BINARY:-$PWD/build/cipher-cifar10-fixed/benchmark-fdm}"
export FDM_CIPHER_RESULTS="${FDM_CIPHER_RESULTS:-$PWD/results/cifar10_joint_fss_v1/diagnostics-fixed}"
tag="${FDM_DIAGNOSTIC_TAG:-cifar-low64-shift-v2}"
py="$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python"
for kind in identity scaled product nonnegative square fraction; do
  "$py" tools/cipher/run_case.py calibrate "$kind" --h 1 --w 8 --c 1 --tag "$tag" --port 43469
done
"$py" tools/cipher/run_case.py calibrate matmul --h 1 --w 4 --c 4 --tag "$tag-linear" --port 43469
"$py" tools/cipher/run_case.py calibrate conv --h 2 --w 2 --c 2 --tag "$tag-linear" --port 43469
