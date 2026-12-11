#!/usr/bin/env bash
# Start or resume the official five-step matched runs in the experiment session.
set -euo pipefail
cd "$(dirname "$0")/../../../plain-inference/DDPM"
mkdir -p results/cipher/control
if [[ ${1:-} == --worker ]]; then
    exec >>results/cipher/control/matched-five.log 2>&1
    export FDM_DEALER_CORES=40-47 FDM_ONLINE_LOCK_PORT=42069 OPENBLAS_NUM_THREADS=1
    JAX_PLATFORMS=cpu "$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python" tools/cipher/export_weights.py --sampler-only
    exec "$HOME/miniconda3/envs/sf/bin/python" -u tools/cipher/run_matched.py --port 42139
fi
session=fdm-cipher
window=matched-five
exec 9>>results/cipher/control/matched-five-launch.lock
flock -x 9
pane=$(./bin/tmux list-panes -s -t "$session" -F '#{window_name} #{pane_id}' | awk -v window="$window" '$1 == window {print $2; exit}')
if [[ -z "$pane" ]]; then
    ./bin/tmux new-window -d -t "$session" -n "$window" -c "$PWD" 'exec bash tools/cipher/advance_queue.sh --worker'
elif [[ $(./bin/tmux display-message -p -t "$pane" '#{pane_dead}') == 1 ]]; then
    ./bin/tmux respawn-pane -t "$pane" -c "$PWD" 'exec bash tools/cipher/advance_queue.sh --worker'
fi
