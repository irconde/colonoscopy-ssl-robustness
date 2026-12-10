#!/usr/bin/env bash
# MAE ViT-B/16 pretraining with the arguments of the released checkpoints
# (docs/revision/mae_runs.md): 400 epochs, batch 128 x accum_iter 2 (effective 256), blr = lr = 1e-3,
# min_lr 0, warm-up 40 epochs, weight decay 0.05, mask ratio 0.75, input 224, pixel loss without
# per-patch normalisation, AMP, TF32 on, single GPU.
#
# Usage: scripts/pretrain/launch_mae.sh CORPUS_ROOT SEED OUT_DIR [GPU] [EPOCHS]
#   CORPUS_ROOT  ImageFolder root with one level of subdirectories (e.g. <root>/images/*.jpg)
#   SEED         training seed (0 and 1 for the released runs)
#   OUT_DIR      run directory; checkpoints go to OUT_DIR/ckpts/ckpts, TensorBoard to OUT_DIR/tb
#   GPU          CUDA device index (default 0)
#   EPOCHS       total epochs of the schedule (default 400; shorter values change the schedule and
#                are only meant for checks)
# Environment: MAE pretraining environment (torch 2.4.1, timm 0.3.2), package installed with `pip install -e .`.
# Pass RESUME=<checkpoint> to resume an interrupted run; NORM_PIX=1 adds --norm_pix_loss (per-patch
# normalised pixel targets), the only change of the norm-pix runs. ACCUM, BLR and LR override the
# gradient accumulation (per-step batch stays 128) and the learning rates; the recipe runs of Phase 3
# (docs/revision/phase3_plan.md, section 7) use NORM_PIX=1 ACCUM=6 BLR=1.5e-4 LR=4.5e-4 (SSL4GIE arguments).
# SAVE_EPOCHS, KEEP_LAST and KEEP_EVERY override --save-freq-epochs (10), --keep-last (5) and
# --keep-every-n-epochs (50); they change which checkpoints stay on disk, not the training. The s2 runs
# (scripts/run_s2_pretrain.sh) use SAVE_EPOCHS=100 KEEP_LAST=1 KEEP_EVERY=100: checkpoints 99, 199, 299, 399.
set -euo pipefail
if [ "$#" -lt 3 ]; then
  sed -n '2,15p' "$0"; exit 2
fi
CORPUS_ROOT=$1; SEED=$2; OUT_DIR=$3; GPU=${4:-0}; EPOCHS=${5:-400}
PYTHON=${PYTHON:-python}
mkdir -p "$OUT_DIR"
export CUDA_VISIBLE_DEVICES=$GPU CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
EXTRA="--accum_iter ${ACCUM:-2} --warmup_epochs 40 --blr ${BLR:-1e-3} --lr ${LR:-0.001} --min_lr 0.0 --weight_decay 0.05"
EXTRA="$EXTRA --mask_ratio 0.75 --input_size 224 --seed $SEED --num_workers 8 --pin_mem --precision amp"
EXTRA="$EXTRA --save-freq-epochs ${SAVE_EPOCHS:-10} --save-freq-mins 15 --keep-last ${KEEP_LAST:-5} --keep-every-n-epochs ${KEEP_EVERY:-50}"
EXTRA="$EXTRA --device cuda --world_size 1 --local_rank -1 --dist_url env:// --start_epoch 0"
if [ -n "${RESUME:-}" ]; then EXTRA="$EXTRA --resume $RESUME"; fi
if [ "${NORM_PIX:-0}" = 1 ]; then EXTRA="$EXTRA --norm_pix_loss"; fi
exec "$PYTHON" -m colonoscopy_ssl_robustness.models.mae.run_mae_pretraining \
  --data-root "$CORPUS_ROOT" --output-dir "$OUT_DIR/ckpts" --log-dir "$OUT_DIR" \
  --batch-size 128 --epochs "$EPOCHS" --extra-args "$EXTRA"
