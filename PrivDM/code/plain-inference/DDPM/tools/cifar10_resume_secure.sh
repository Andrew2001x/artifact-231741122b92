#!/usr/bin/env bash
set -Eeuo pipefail
cd .
# V4 is retained solely as a numerical diagnostic; final acceptance uses V5.
while [[ -d /proc/1035596 ]]; do sleep 30; done
exec bash tools/cifar10_adapt_resume.sh
