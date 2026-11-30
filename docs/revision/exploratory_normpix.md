# Exploratory experiment: MAE pretraining with normalised pixel targets

**Status: post hoc and exploratory.** Written after the primary analysis of the cross-validation grid
and before any norm-pix run; not part of the registered plan (`docs/revision/analysis_plan.md`,
tag analysis-plan-v1). No outcome of this experiment is a confirmatory claim.

## Motivation

In the primary analysis the MAE encoders pretrained for the revision (SSL-Colon s0/s1 and
SSL-ImNet-99k s0/s1, pixel loss without per-patch normalisation) showed the largest occlusion AUROC
degradation in the geo regime (about 0.06 and 0.03), also when the occluding block avoids the polyp,
while the SSL4GIE MAE (HyperKvasir, normalised pixel targets) and the official ImageNet MAE
(normalised pixel targets) degraded by 0.007 or less. The SSL4GIE encoder differs from SSL-Colon in
several respects (norm_pix_loss, effective batch 768, blr 1.5e-4, data cleaning); this experiment
changes one of them.

## Design

- Manipulated variable: `--norm_pix_loss` (normalised per-patch pixel targets). Nothing else changes.
- Runs: `mae_hyperkvasir_np` (corpus `data/mae_lists/hyperkvasir_unlabeled.txt`) and
  `mae_imagenet99k_np` (corpus `data/mae_lists/imagenet_99k_seed99417.txt`), both seed 0, with the
  arguments of SSL-Colon s0 and SSL-ImNet-99k s0 (`docs/revision/mae_runs.md`): ViT-B/16 MAE,
  400 epochs, warm-up 40, batch 128 x accum_iter 2, blr = lr = 1e-3, min_lr 0, weight decay 0.05,
  mask ratio 0.75, AMP, TF32, same code and environment (`scripts/pretrain/launch_mae.sh` with
  NORM_PIX=1).
- Known confound kept on purpose: lr 1e-3 is not the learning rate used with normalised targets in
  the MAE paper (blr 1.5e-4 at batch 4096); it is held fixed to isolate the loss target.
- Downstream: the geo cross-validation grid for the two new encoders (all 15 cells, the same nested
  learning-rate selection, best-validation-loss and best-validation-AUROC checkpoints, robustness
  battery), configs `ssl_colon_np` and `ssl_imnet_99k_np`.

## Hypothesis and tests

H-np: normalised pixel targets reduce the geo occlusion AUROC degradation for both corpora.

On the 15 geo cells, with the corrected repeated k-fold t-test of the primary analysis (variance x
(1/15 + 40/120), 14 df, two-sided), reported with unadjusted p-values and labelled exploratory:

1. ssl_colon_np vs ssl_colon_s0, occlusion (and blur);
2. ssl_imnet_99k_np vs ssl_imnet_99k_s0, occlusion (and blur);
3. domain contrast within norm-pix: ssl_colon_np vs ssl_imnet_99k_np, occlusion and blur (with TOST
   at +/- 0.02 and the Bayesian correlated t-test, as in the primary analysis).

A single pretraining seed per condition is available, so run-to-run variation is taken from the
s0/s1 differences of the primary analysis.
