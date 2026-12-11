#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../plain-inference/DDPM"
py="$HOME/miniconda3/envs/sf/bin/python"
control=results/cipher/control
for ((;;)); do
    "$py" tools/cipher/collect.py >> "$control/report.log"
    active=0
    for name in native-five formal-ops matched-five operator-check matched-check; do
        state=$(./bin/tmux display-message -p -t "fdm-cipher:$name" '#{pane_dead}')
        if [[ "$state" != 1 ]]; then active=1; fi
    done
    if (( active==0 )); then break; fi
    sleep 45
done
status=0
"$py" -u tools/cipher/recover.py > "$control/recovery.log" 2>&1 || status=$?
date -Is > "$control/finished-at.txt"
"$py" tools/cipher/collect.py
exit "$status"
