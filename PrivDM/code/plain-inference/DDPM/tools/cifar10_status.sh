#!/usr/bin/env bash
set -Eeuo pipefail
cd .
exec "$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python" -u -m secure_diff_nas.cifar10_status --watch
