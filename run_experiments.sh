#!/usr/bin/env bash
set -euo pipefail

# Edit seeds and shared settings here.
SEEDS=(12345 123456 1234567)
REAL_SEEDS=(12345 12343 12342)
STEPS=200
PATCH=512
OVERLAP=0.25
BETA_V=10
PYTHON="${PYTHON:-python}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATASET="${1:-rigid}"
METHOD="${2:-uqinr}"
MODE="${3:-run}"
if [[ "$MODE" != run && "$MODE" != --dry-run ]]; then
  echo 'Usage: bash run_experiments.sh DATASET METHOD [--dry-run]' >&2; exit 2
fi

case "$DATASET" in
  rigid) DATA="$ROOT/data/motion_blur_exp" ;;
  elastic) DATA="$ROOT/data/elastic" ;;
  focal) DATA="$ROOT/data/focal" ;;
  mixed) DATA="$ROOT/data/mix" ;;
  real)
    DATA="$ROOT/data/20260617_IRP_Over and Underfocus TEM for cavities"
    SEEDS=("${REAL_SEEDS[@]}"); STEPS=500; PATCH=256 ;;
  *) echo 'Dataset: rigid | elastic | focal | mixed | real' >&2; exit 2 ;;
esac

PRED_START=0.1
PRED_END=1
BETA=1
SAHI=()
case "$METHOD" in
  geometric) PRED_START=0; PRED_END=0 ;;
  consistency) BETA=0 ;;
  entropy) ;;
  uqinr) SAHI=(--alignment_use_sahi) ;;
  *) echo 'Method: geometric | consistency | entropy | uqinr' >&2; exit 2 ;;
esac

cd "$ROOT/src"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset PYTHONPATH
for SEED in "${SEEDS[@]}"; do
  OUT="$ROOT/outputs/${DATASET}_${METHOD}/seed_${SEED}_$(date -u +%Y%m%dT%H%M%SZ)"
  COMMON=(
    --test_dir "$DATA/composite_misaligned/test"
    --model_path "$ROOT/weights/best_model_sim_1024_swin_256.pth"
    --imgsz 1024 --output_size 256 --seed "$SEED"
    --alignment_method prediction_consistency
    --alignment_steps "$STEPS" --alignment_lr 0.0001
    --alignment_smooth_start 0.02 --alignment_reg_weight 0.1 --alignment_fold_weight 200
    --alignment_model_under "$ROOT/weights/best_model_under_1024_swin_256.pth"
    --alignment_model_over "$ROOT/weights/best_model_over_1024_swin_256.pth"
    --alignment_beta "$BETA" --alignment_tau 0.02
    --alignment_lambda_img_start 1 --alignment_lambda_img_end 0.1
    --alignment_lambda_pred_start "$PRED_START" --alignment_lambda_pred_end "$PRED_END"
    --alignment_patch_size "$PATCH" --alignment_overlap_ratio "$OVERLAP" --alignment_beta_v "$BETA_V"
    "${SAHI[@]}"
  )
  if [[ "$DATASET" == focal ]]; then
    CMD=("$PYTHON" eval_focal.py "${COMMON[@]}" --save_quiver --output_dir "$OUT")
  else
    CMD=("$PYTHON" eval.py "${COMMON[@]}" --save_metrics --save_warp_grid --save_vis_dir "$OUT")
  fi
  printf '%q ' "${CMD[@]}"; printf '\n'
  if [[ "$MODE" != --dry-run ]]; then
    mkdir -p "$(dirname -- "$OUT")"
    mkdir "$OUT"
    printf '%q ' "${CMD[@]}" > "$OUT/command.txt"; printf '\n' >> "$OUT/command.txt"
    "${CMD[@]}" 2>&1 | tee "$OUT/console.log"
  fi
done
