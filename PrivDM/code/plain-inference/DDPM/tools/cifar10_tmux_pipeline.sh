#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${FDM_ROOT:-.}"
CONFIG="${FDM_CIFAR_CONFIG:-secure_diff_nas/configs/cifar10_search.yaml}"
PYTHON="${FDM_JAX_PYTHON:-$HOME/miniconda3/envs/ddpmsimflax_clean/bin/python}"
RUN="$ROOT/results/cifar10_joint_fss_v1"
STATE="$RUN/pipeline"
SMOKE_ONLY=0
if [[ "${1:-}" == "--smoke-only" ]]; then SMOKE_ONLY=1; fi

cd "$ROOT"
mkdir -p "$STATE/logs"
exec > >(tee -a "$STATE/pipeline.log") 2>&1

CURRENT="startup"
finish() {
  code=$?
  if [[ $code -eq 0 ]]; then status="complete"; else status="failed"; fi
  "$PYTHON" -c 'import json,os,sys,time; from pathlib import Path; p=Path(sys.argv[1]); p.write_text(json.dumps({"status":sys.argv[2],"stage":sys.argv[3],"exit_code":int(sys.argv[4]),"updated":time.strftime("%FT%T%z")},indent=2)+"\n")' "$STATE/status.json" "$status" "$CURRENT" "$code"
  exit "$code"
}
trap finish EXIT

stage() {
  CURRENT="$1"; shift
  echo "[$(date -Is)] START $CURRENT"
  "$@" 2>&1 | tee "$STATE/logs/$CURRENT.log"
  echo "[$(date -Is)] PASS  $CURRENT"
}

stage m0_environment "$PYTHON" -c 'import jax,flax,optax,requests; print("jax",jax.__version__,"devices",jax.devices())'
stage m0_dataset_download "$PYTHON" tools/prepare_cifar10.py --asset-dir assets
stage m0_schedule "$PYTHON" -m secure_diff_nas.diffusion_schedule --config "$CONFIG"
stage m0_dataset_contract "$PYTHON" -m secure_diff_nas.cifar10_test data --config "$CONFIG" --output "$STATE/data.json"
stage m0_static_contract "$PYTHON" -m secure_diff_nas.cifar10_test contract --config "$CONFIG" --output "$STATE/contract.json"
stage m0_formal_forward_backward env CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false "$PYTHON" -m secure_diff_nas.cifar10_m0 architecture --config "$CONFIG" --output "$STATE/architecture.json"

if [[ $SMOKE_ONLY -eq 1 ]]; then
  CURRENT="smoke_complete"
  exit 0
fi

stage m0_128_image_overfit env CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false "$PYTHON" -m secure_diff_nas.cifar10_m0 overfit --config "$CONFIG" --output "$STATE/overfit.json" --updates 64 --batch 16
stage m0_secure_capacity_and_m1_teacher bash tools/cifar10_adapt_resume.sh
stage m1_quality_through_m7 bash tools/cifar10_teacher_continue.sh
# Another controller may already own these stages; its output, not lock exit,
# is the completion evidence.
while [[ ! -f "$RUN/pipeline/campaign-complete.json" ]]; do sleep 30; done
CURRENT="m7_campaign_complete"
