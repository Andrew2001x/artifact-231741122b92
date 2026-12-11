#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../plain-inference/DDPM"
[[ -n ${TMUX:-} ]] || { echo 'Start this worker inside tmux.' >&2; exit 2; }
export FDM_DEALER_CORES=40-47 FDM_ONLINE_LOCK_PORT=42069 OPENBLAS_NUM_THREADS=1
py="${FDM_METRICS_PYTHON:-$HOME/miniconda3/envs/sf/bin/python}"
for rep in 0 1 2; do
    "$py" -u tools/cipher/run_case.py matched A32d2_encdec_gate \
        --h 28 --w 28 --steps 5 --rep "$rep" --tag refinement --port 42139
done
