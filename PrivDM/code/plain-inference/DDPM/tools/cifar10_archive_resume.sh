#!/usr/bin/env bash
set -Eeuo pipefail
cd .
marker=results/cifar10_joint_fss_v1/pipeline/archive-alignment-restart.done
if [[ -f "$marker" ]]; then exit 0; fi
while [[ ! -f results/cifar10_joint_fss_v1/secure/capacity-v5-1/complete.json ]]; do sleep 5; done
# Let the single-step request close and delete its one-use archive; the next
# request can reuse its immutable fixture if initialization has already begun.
sleep 5
./bin/tmux send-keys -t fdm-cifar10-v1:secure-capacity-live.1 C-c
sleep 5
./bin/tmux respawn-pane -k -t fdm-cifar10-v1:secure-capacity-live.1 \
  'env FDM_CAPACITY_PORT=43669 FDM_DEALER_CORES=40-47 bash tools/cifar10_adapt_resume.sh'
touch "$marker"
