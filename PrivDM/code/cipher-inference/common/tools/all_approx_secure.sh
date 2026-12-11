#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../plain-inference/DDPM"
[[ -n ${TMUX:-} ]]
export FDM_BUILD_DIR="$PWD/build/cipher-all-approx" FDM_DEALER_CORES=40-47
export FDM_CIPHER_BINARY="$FDM_BUILD_DIR/benchmark-fdm" FDM_ONLINE_LOCK_PORT=42069 OPENBLAS_NUM_THREADS=1
py="$HOME/miniconda3/envs/sf/bin/python"
if [[ ! -x "$FDM_CIPHER_BINARY" ]]; then bash tools/cipher/build.sh; fi
run() {
    "$py" -u tools/cipher/run_case.py matched "$1" --h 28 --w 28 --steps 5 --rep "$2" \
        --tag all-approx-v1 --port 42139
}
for rep in 0 1 2; do
    if [[ $rep != 1 ]]; then run FSSDM "$rep"; fi
    while [[ ! -e results/all_approx/frozen.json ]]; do sleep 15; done
    run AllApprox5 "$rep"
    if [[ $rep == 1 ]]; then run FSSDM "$rep"; fi
done
