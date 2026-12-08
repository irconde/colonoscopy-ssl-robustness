# Fine-tuning protocol sensitivity analysis (deviation 17)

Status: post hoc. Written on 2026-12-06, after all primary, secondary and Phase 3 results were known,
in response to a comment from a colleague who reviewed the revised manuscript (not one of the
journal's reviewers), and committed before any run of this analysis was launched. It does
not replace or modify `analysis_plan.md` or `phase3_plan.md`. The primary analysis remains the one
reported as primary.

## Motivation

The colleague raised four points about the shared fine-tuning protocol: (1) no layer-wise learning-rate
decay, drop path, mixup or CutMix, unlike the MAE fine-tuning recipe; (2) the candidate learning rates
{2.5e-4, 5e-4, 1e-3} are truncated, because the lowest rate was selected in most cells for several
encoders (Additional file 1, learning-rate selection table); (3) the selected checkpoint sometimes comes
from the warmup epochs; (4) the AugReg supervised weights were trained with inputs normalized by mean
and standard deviation 0.5, while the pipeline normalizes every encoder with the ImageNet statistics.
Point (3) is already covered by the pre-specified best-validation-AUROC checkpoint. This analysis
addresses points (1), (2) and (4) for the primary contrasts.

## Design

Regime geo, the 15 cells (3 partitions x 5 test folds) and training seeds of the primary grid. Encoders
of the primary contrasts only: SUP-IN1k, SSL-ImNet-99k s0 and s1, SSL-Colon s0 and s1.

Arm S-a, grid extension. The primary protocol with two more candidate rates, 1e-4 and 5e-5. Selection by
the lowest validation loss among the five rates, ties to the smaller rate (`scripts/best_val_loss.py`).
The three primary candidate runs are reused. SUP-IN1k, SSL-ImNet-99k s0 and SSL-Colon s0 select their own
rate; each s1 run uses the rate selected for the s0 run of its corpus in the same cell, as in the primary
grid. Where the selected run is the primary selected run, the primary evaluations are reused.

Arm S-b, standard protocol. Layer-wise learning-rate decay 0.65 (rate of layer l = base rate x
0.65^(13 - l), with the patch embedding, class token and position embedding as layer 0, block i as layer
i + 1, and the final norm and head at the base rate), drop path 0.1 (stochastic depth, rising linearly
over the 12 blocks), and, for SUP-IN1k only, inputs mapped exactly to the statistics of its AugReg
pretraining, (x - 0.5) / 0.5 (model key `sup_in1k_n05`). Candidate base rates 1e-4, 2.5e-4 and 5e-4,
selection and rate reuse as in S-a. Weight decay (0.05 on every parameter), optimizer, schedule, batch
size, early stopping, checkpoint selection, thresholds and augmentation are as in the primary protocol.

Not changed in either arm: mixup, CutMix, label smoothing, RandAugment and random erasing stay off.
CutMix pastes image regions and random erasing blanks them, which overlaps the occlusion perturbations
that the geo regime keeps out of training. Mixup and CutMix also assign area-weighted labels, which do
not describe whether a frame contains a polyp.

Boundary rule, applied once per arm after all cells are finished: if a self-selecting encoder selects
the lowest or the highest candidate rate in at least 10 of the 15 cells, one further rate beyond that
end (S-a: 2.5e-5; S-b: 5e-5 below or 1e-3 above) is trained for that encoder in every cell and the
selection is repeated. The rule and its outcome are reported.

Evaluation: the Phase 2 and Phase 3 SUN perturbation packs of each cell, with the weights of the lowest
validation loss (frozen validation threshold) and, as in the primary analysis, of the highest
validation AUROC.

## Analysis

`scripts/sensitivity_protocol_analysis.py`, for each arm and both checkpoints: the domain contrasts
SSL-Colon versus SSL-ImNet-99k and SSL-Colon versus SUP-IN1k for every pairing of pretraining runs, with
the tests of the primary analysis (corrected repeated k-fold t-test and two one-sided tests at a margin of
0.02 AUROC, Holm correction over the 4 occlusion and blur tests and over the 8 extended-family tests of
each run combination, an outcome claimed only when every pairing reaches it). The script also recomputes
the primary grid with the same code as a reference. Selected rates and epochs are reported per encoder.

Reporting rule: every arm is reported in Additional file 1, whatever its outcome. The conclusions are
called robust to the fine-tuning protocol if, in every arm and for both checkpoints, (i) no pairing shows
significantly less degradation for SSL-Colon than for its control after Holm correction, and (ii) the
claimed outcome of each primary contrast (occlusion and blur, both controls) is unchanged. Any change of
claimed outcome is stated in the Results text of the article, not only in Additional file 1.

## Execution

`scripts/run_sensitivity_protocol.sh` (ARM=sa or ARM=sb, two workers, one per GPU); outputs under
`checkpoints/classification/cv_sensitivity/<arm>/`. Candidate checkpoints are saved without optimizer
state (`save_optimizer_state: false`) and runs are never resumed. The code options default to the
primary protocol (`layer_decay` unset, `drop_path` 0, `input_norm` imagenet), so primary runs are
unaffected.

## Viewport mask (added 2026-12-06, before launch)

After this plan was written, and before any of its runs, a separate check found that SUN positive and
negative frames carry different black viewport corners, which the fine-tuned models use (deviation 19).
The geo grid was retrained with a common viewport mask (`--viewport-mask`, deviation 19). This analysis
is run with the same mask, so that both arms are compared with the masked primary grid: every training
and evaluation of both arms passes `VIEWPORT_MASK`. The masked grid kept only the selected rate of each
cell, so arm S-a trains all five candidate rates (2.5e-4, 5e-4, 1e-3, 1e-4, 5e-5) itself instead of
reusing primary candidates. Selection, the boundary rule, the tests and the reporting rule are unchanged.
The reference for both arms in `sensitivity_protocol_analysis.py` (`--primary`) is the masked grid.


## Inherited learning rate (added 2026-12-06, before launch)

A second colleague comment noted that each s1 run reuses the rate selected for its s0 run, so part of
the reported difference between the two runs of a corpus and recipe could come from a rate that suits
s0 but not s1. No s1 run was trained at another rate, so the effect cannot be measured on s1 directly.
A diagnostic, evaluation only and on the unmasked primary grid, measures how much the degradation of
one pretraining run moves when only its fine-tuning rate changes: the non-selected candidate
checkpoints of SSL-ImNet-99k-rcp s0, SSL-ImNet-99k s0, SSL-Colon s0 and SSL-Colon-rcp s0 (best
validation loss weights) are evaluated on the Phase 2 and Phase 3 SUN packs of their cell
(`scripts/run_lr_candidate_check.sh`, `scripts/lr_candidate_check.py`). For each encoder and family it
reports the mean over the 15 cells of the difference in degradation between rates and between each rate
and the selected run. These within-run differences are compared descriptively with the differences
between pretraining runs. No test and no claim is attached to them.

s1 self-selection in S-a, run after the main batch (added 2026-12-08). The masked S-a batch trained all
five candidate rates for the s0 runs but kept the inherited rate for the s1 runs. Afterwards each s1 run
(SSL-ImNet-99k s1, SSL-Colon s1) is also trained at the other four S-a rates in every cell and selects its
own rate by the lowest validation loss, ties to the smaller rate, exactly as s0 does
(`S1_SELF=1 ARM=sa scripts/run_sensitivity_protocol.sh`, output arm `sa_s1self`). The run at the
inherited rate is the S-a run, linked and not retrained, and so are its evaluations when it is selected.
`scripts/sensitivity_protocol_analysis.py --arm sa_s1self=... --fallback sa_s1self=sa` repeats the
contrasts with these s1 runs and the S-a s0 and SUP-IN1k runs, and reports the s1 selection counts next
to those of s0. The comparison with S-a measures how much the inherited rate contributes to the
difference between the two pretraining runs of a corpus. It is descriptive and changes no claim.

s1 self-selection for the SSL4GIE-recipe runs, unmasked primary grid (added 2026-12-08). The largest
difference between the two pretraining runs of a corpus and recipe is SSL-ImNet-99k-rcp s0 - s1 under
bc_ext (0.046, 2.3 times the equivalence margin), measured on the unmasked primary grid. There each rcp s1
run also trains at the two primary candidate rates it did not use, with the training call of
`run_cv_grid.sh`, and selects its own rate by the lowest validation loss
(`scripts/run_rcp_s1self.sh`, output `checkpoints/classification/cv_rcp_s1self`); the run at the inherited
rate is the primary run, linked. `scripts/rcp_s1self_analysis.py` reports the s1 selection, the s0 - s1
differences in mean degradation per family with the inherited and the self-selected s1 runs, and the H3-B1
domain contrasts of `recipe_analysis.py` with either set. It is descriptive and changes no claim.
