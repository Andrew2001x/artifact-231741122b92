#!/usr/bin/env bash
set -Eeuo pipefail
cd .
export FDM_CONFIG="$PWD/secure_diff_nas/configs/cifar10_search.yaml"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
py="$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python"
metrics="$HOME/miniconda3/envs/sf/bin/python"
state="$PWD/results/cifar10_joint_fss_v1"
mkdir -p "$state/pipeline/logs"
exec 8>"$state/pipeline/continuation.lock"
flock -n 8 || exit 0
exec > >(tee -a "$state/pipeline/teacher-continue.log") 2>&1
export CUDA_VISIBLE_DEVICES=0
"$py" -m secure_diff_nas.cifar10_m0 secure-capacity --output "$state/pipeline/secure-capacity.json"
target="$("$py" -c 'from pathlib import Path; import os; from secure_diff_nas.cli import config; print(config(Path(os.environ["FDM_CONFIG"]))["teacher_freeze_step"])')"
flock "$state/pipeline/teacher.lock" "$py" -m secure_diff_nas.cifar10_train --steps "$target" --micro 8
if [[ ! -f "$state/classifier.pt" || ! -f "$state/classifier.json" ]]; then
  CUDA_VISIBLE_DEVICES=1 "$metrics" -m secure_diff_nas.metrics classifier --config "$FDM_CONFIG"
fi
# Join an already running checkpoint evaluation instead of generating duplicates.
exec 7>"$state/pipeline/checkpoint-eval-$target.lock"
flock 7
if [[ ! -f "$state/teacher/gate-$target/quality.json" ]]; then
  "$py" -m secure_diff_nas.cifar10_teacher_gate sample --step "$target"
  "$metrics" -m secure_diff_nas.cifar10_teacher_gate score --step "$target"
fi
"$py" -m secure_diff_nas.cifar10_teacher_gate freeze --step "$target"
flock -u 7
test -f "$state/teacher/teacher_t0.json"
for count in 4096 32768; do
  "$py" -m secure_diff_nas.cifar10_student configure --count "$count"
  "$py" -m secure_diff_nas.cifar10_student cache --config "$state/student-runtime-$count.yaml"
done
"$py" -m secure_diff_nas.cifar10_student distill --config "$state/student-runtime-32768.yaml" --updates 50000
if [[ ! -f "$state/student-s0/gate-50000/quality.json" ]]; then
  "$py" -m secure_diff_nas.cifar10_teacher_gate sample --step 50000 --student
  "$metrics" -m secure_diff_nas.cifar10_teacher_gate score --step 50000 --student
fi
# User revision: preserve measured S0 quality; no teacher-relative quality cutoff.
"$py" -m secure_diff_nas.cifar10_teacher_gate continue-student --step 50000 --student
export FDM_CONFIG="$state/deployment-runtime.yaml"
"$py" -m secure_diff_nas.cli operators --config "$FDM_CONFIG"
export FDM_BUILD_DIR="$PWD/build/cipher-cifar10-candidates" FDM_USE_BUILT_SHARK=1
export PATH="$HOME/miniconda3/envs/ddpmsimflax_clean/bin:$PATH"
bash tools/cipher/build_cifar10.sh
if [[ ! -f "$state/operator-gate.json" ]]; then
  "$py" tools/cipher/cifar10_operator_gate.py
else
  "$py" -c 'import os; from pathlib import Path; from secure_diff_nas.io import read,sha; root=Path(os.environ["FDM_CONFIG"]).parent; gate=read(root/"operator-gate.json"); digest=sha("build/cipher-cifar10-candidates/benchmark-fdm"); assert gate["status"]=="pass" and gate["requests"] and all(r["binary_sha256"]==digest and r["q24_equal"] for r in gate["requests"]); print("reusing completed operator gate; historical repetitions retained")'
fi
export FDM_CONFIG="$state/deployment-runtime.yaml"
"$py" tools/cipher/cifar10_request.py --config "$FDM_CONFIG" --checkpoint "$state/student-s0/weights.npz" --output "$state/cost-anchor-fssdm.json"
"$py" -m secure_diff_nas.cifar10_cost_model prepare --config "$FDM_CONFIG"
for policy in uniform cheap; do
  "$py" tools/cipher/cifar10_request.py --config "$FDM_CONFIG" --checkpoint "$state/student-s0/weights.npz" \
    --policy "$state/$policy-policy.json" --output "$state/cost-anchor-$policy.json"
done
"$py" -m secure_diff_nas.cifar10_cost_model freeze --config "$FDM_CONFIG"
"$py" -m secure_diff_nas.cifar10_campaign --config "$FDM_CONFIG" --metrics-python "$metrics"
