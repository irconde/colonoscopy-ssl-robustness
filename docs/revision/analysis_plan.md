# Analysis plan for the revision (registered before any cross-validation run)

Registered as the local tag `analysis-plan-v1`. Any later change is recorded as a dated deviation
below this plan, never by editing it.

## 1. Design

- Data: SUN, recording-grouped 5-fold cross-validation repeated over 3 partitions
  (`data_packs/sun_cv5_r{0,1,2}_f{0..4}`, partition seeds 47, 29, 13; training seed of repetition r
  equal to its partition seed). Cases of the same colonoscopy recording, positive or negative, are
  always in the same fold (`docs/revision/sun_patient_overlap.md`). Every fold has 20 positive and
  20 negative cases (33 frames each); per pack, test = 1 fold, validation = 1 fold, training = 3
  folds, so n_test / n_train = 40 / 120 cases.
- Encoders: SUP-IN1k, SUP-IN21k, SSL-ImNet (official MAE), SSL-ImNet-99k (runs s0, s1),
  SSL-Colon (runs s0, s1), SSL-Colon-SSL4GIE (`docs/revision/mae_runs.md`,
  `docs/revision/sup_in1k_weights.md`).
- Regimes: `geo` (training augmentation without photometric transforms; primary) and `full` (the
  submitted augmentation; secondary).
- Cell = (regime, repetition, fold); 15 cells per regime and encoder.

## 2. Model selection

- Learning rate (geo): per cell, among {2.5e-4, 5e-4, 1e-3}, the rate with the lowest validation
  loss at the selected epoch; ties to the smaller rate. Selected per cell for SUP-IN1k, SSL-ImNet,
  SSL-ImNet-99k s0 and SSL-Colon s0; SSL-Colon s1 and SSL-Colon-SSL4GIE reuse the rate of SSL-Colon s0,
  SSL-ImNet-99k s1 that of SSL-ImNet-99k s0, SUP-IN21k that of SUP-IN1k. In `full` every encoder
  reuses its geo rate of the same cell. Candidate runs never see the test split.
- Epoch: early stopping on validation loss (patience 8, min_delta 1e-4, at least 3 epochs), as
  submitted; the evaluated weights are those of the best validation-loss epoch.
- Thresholds: F1-optimal (primary) and Youden (sensitivity) on the validation split at the evaluated
  epoch, searched over all unique validation scores, frozen for every test condition.

## 3. Primary endpoint

Severity-averaged AUROC degradation in `geo`: for a perturbation family, clean AUROC minus perturbed
AUROC, averaged over the family's severities, on the test fold of a cell. Two families: occlusion
(occ_a0p05, occ_a0p10, occ_a0p20) and blur (sigma 0.5, 1.0, 1.5, 2.0).

## 4. Primary contrasts and decision

- Contrasts: SSL-Colon vs SSL-ImNet-99k and SSL-Colon vs SUP-IN1k (degradation of SSL-Colon minus
  degradation of the comparator), for each of the two families: 4 tests, Holm-adjusted together.
- Per contrast, the 15 paired per-cell differences d_c (same cell, same test cases) are analysed with
  the corrected repeated k-fold t-test (Nadeau and Bengio; Bouckaert and Frank): mean d, variance
  s^2 x (1/15 + 40/120), 14 degrees of freedom.
- Equivalence margin: +/- 0.02 AUROC. Two one-sided tests (TOST) at the margin with the same corrected
  variance.
- Outcome per contrast: superiority (two-sided corrected t-test significant after Holm, direction
  favouring SSL-Colon, i.e. smaller degradation), equivalence (TOST significant after Holm), or
  inconclusive (neither).
- Pretraining-run pairing: SSL-Colon vs SSL-ImNet-99k is computed for the 4 pairings of runs
  (s0/s1 x s0/s1), SSL-Colon vs SUP-IN1k for the 2 SSL-Colon runs. An outcome is claimed only if
  every pairing reaches it; the run-to-run differences (s0 vs s1 of the same encoder) are reported.
- Reported alongside: Bayesian correlated t-test (Corani and Benavoli) with the margin as region of
  practical equivalence (posterior probabilities of the three regions).
- Not used: Friedman/Wilcoxon procedures over datasets (Demšar), bootstrap over training seeds.

## 5. Descriptive intervals

Case-clustered bootstrap within each repetition: clusters are recordings (positive cases and
negative source videos of one recording resample together), 2,000 replicates, percentile intervals,
averaged over repetitions. These intervals cover test-sampling variance only and are not used for
the decision.

## 6. Secondary analyses

- Absolute F1, recall and AUROC per perturbation condition at the frozen validation threshold.
- Effective robustness: per encoder, linear fit of perturbed vs clean AUROC across cells; offsets
  between encoders.
- The `full` regime with the same contrasts (no decision).
- Occlusion stratified by polyp coverage (fraction of the ground-truth box covered, `polyp_coverage`)
  and the polyp-avoiding occlusion conditions (occ_avoid_*).
- Early-stopping sensitivity: the regression check showed that early stopping on validation loss
  often selects epochs 1-3 for the ImageNet encoders (`docs/revision/regression_p5.md`). Every run
  also keeps the checkpoint with the best validation AUROC; it is evaluated with its own validation
  thresholds on the same robustness battery, and the primary contrasts are repeated on it. Both best
  epochs are reported per run.
- The remaining encoders (SUP-IN21k, SSL-ImNet, SSL-Colon-SSL4GIE) are reported descriptively.

## 7. Software

Training and evaluation: `scripts/run_cv_grid.sh` on branch revision/phase2 of this repository; packs
built with polyp-db-analysis (branch revision/phase2), commits recorded in each pack manifest.
