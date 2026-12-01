# Phase 3 analysis plan (registered before any Phase 3 evaluation or pretraining)

Registered as the local tag `phase3-plan-v1`. Later changes are appended as dated deviations to
`docs/revision/deviations.md` (section "Phase 3"), never by editing this file. The Phase 2 plan
(`analysis_plan.md`, tag `analysis-plan-v1`) and its deviations 1-7 remain in force where this plan does
not say otherwise.

State of knowledge at registration (2026-12-01): the Phase 2 primary analysis, the exploratory norm-pix
experiment and the frozen-encoder probe have been seen (`phase2_results.md`). No model has been
evaluated on any Phase 3 condition, on the alternative occluders or on PolypGen, and no Phase 3
pretraining has started. The occlusion decomposition (section 5) re-analyses Phase 2 outputs whose
descriptive coverage and false-positive summaries are already known; it is labelled accordingly.

Labels used in the results: **[C]** confirmatory (registered hypothesis with a decision rule),
**[S]** registered secondary (no decision), **[E]** exploratory.

## 1. Encoders, checkpoints and cells

- Existing encoders: SUP-IN1k (`sup_in1k`), SUP-IN21k (`sup_imnet`), SSL-ImNet (`ssl_imnet`),
  SSL-ImNet-99k s0/s1, SSL-Colon s0/s1, SSL-Colon-SSL4GIE, and the norm-pix encoders
  `ssl_colon_np`, `ssl_imnet_99k_np`.
- New encoders (section 7, only if the pretraining is approved): `ssl_colon_rcp_s0`, `ssl_colon_rcp_s1`,
  `ssl_imnet_99k_rcp_s0`, `ssl_imnet_99k_rcp_s1`.
- Checkpoints: the fine-tuned weights selected in Phase 2 for every cell (selected learning rate,
  best-validation-loss epoch), with the frozen validation thresholds of Phase 2. No fine-tuning is
  repeated for existing encoders. The best-validation-AUROC checkpoints are evaluated as a sensitivity
  analysis, with their own Phase 2 thresholds.
- Cells: geo regime, 3 repetitions x 5 folds (primary); full regime for the eight encoders that have it
  (secondary). The norm-pix and new encoders exist in geo only.

## 2. Conditions (SUN Phase 3 perturbation pack)

One pack per cell, `sun_cv5_r{r}_f{k}_perturb3`, built from the Phase 2 perturbation pack of the same
cell (same test frames). Every perturbation is applied after the resize to 224 x 224, as in Phase 2.
Per-row seeds follow the Phase 2 rule HMAC_SHA256(47, f"{frame_id}:{perturbation_id}"); random
parameters are drawn at pack build time and stored in the pack.

| ID | Family | Definition | In `full` augmentation range? |
|---|---|---|---|
| clean, blur_sigma_1p0, jpeg_q_50, occ_a0p10 | anchors | rows copied from the Phase 2 pack (same seed, same box) | as Phase 2 |
| blur_sigma_3p0, blur_sigma_4p0 | blur_ext | PIL GaussianBlur, radius 3, 4 | no (training sigma <= 2.0) |
| bc_b0p4_c0p4, bc_b0p4_c0p6, bc_b0p6_c0p4 | bc_ext | PIL Brightness then Contrast factors | no (training brightness >= 0.6, contrast >= 0.5) |
| motion_l09, motion_l15, motion_l25 | motion | linear kernel of length L px through the centre of an L x L grid, angle ~ U[0, 180) deg (stored), bilinear splatting of 4L samples, normalised; per-channel convolution, reflect padding | no (not in any augmentation) |
| bc_b0p6_c1p0 | component only (no family) | brightness 0.6, contrast unchanged | yes |
| cmp_blur1p0_jpeg50 | compound | blur sigma 1.0, then JPEG Q50 | blur yes, JPEG no |
| cmp_b0p6_jpeg50 | compound | brightness 0.6 (contrast unchanged), then JPEG Q50 | brightness yes, JPEG no |
| cmp_blur1p0_occ0p10 | compound | blur sigma 1.0, then the black box of occ_a0p10 of the same frame | blur yes, occlusion no |
| occfill_mean_a{0p05,0p10,0p20} | occ_mean | box of occ_a{...} of the same frame, filled with the per-channel mean of the resized frame | no |
| occfill_mucosa_a{0p05,0p10,0p20} | occ_mucosa | box of occ_a{...} of the same frame, filled with a same-size crop of a negative frame of the cell's training split (frame and crop position drawn from the row seed, stored) | no |

In `geo` no photometric condition is in the training range. Occlusion is in neither range;
`RandomRotation(180)` fills corners with black in both regimes (Phase 2 audit F9), which is noted.
Compound conditions and alternative occluders reuse the Phase 2 box of the same frame, so each is
paired frame by frame with its components (Phase 2 outputs) and with the black block.

Determinism gate: the four anchor conditions must reproduce the Phase 2 per-frame scores of the same
checkpoint (max absolute difference of probabilities <= 1e-5, AUROC equal to 1e-6). If any cell fails,
the analysis stops until the cause is found and logged as a deviation.

## 3. Endpoint and tests (unchanged from Phase 2)

- Endpoint: condition-averaged AUROC degradation of a family, clean AUROC minus the mean perturbed AUROC
  over the family's conditions, per cell, test fold of the cell.
- Corrected repeated k-fold t-test on the 15 paired per-cell differences (variance x (1/15 + 40/120),
  14 df), TOST at +/- 0.02, Bayesian correlated t-test with the margin as ROPE.
- Outcomes: superiority, equivalence, inferiority (deviation 4), inconclusive. Holm families are stated
  per hypothesis set; superiority and TOST p-values are adjusted separately, as in Phase 2.

## 4. Hypothesis sets on the new families (geo)

New families: F = {blur_ext, bc_ext, motion, compound}.

**H3-D [C] Domain contrasts on the new families.** SSL-Colon vs SSL-ImNet-99k (4 run pairings) and
SSL-Colon vs SUP-IN1k (2 pairings), for each family in F: 8 tests per combination of runs, Holm within
each combination (as deviation 3). An outcome is claimed only if every pairing reaches it. Prediction,
from Phase 2: no superiority of SSL-Colon in any family.

**H3-R [C] Recipe (norm-pix loss) on the new families.** ssl_colon_np - ssl_colon_s0 and
ssl_imnet_99k_np - ssl_imnet_99k_s0, each family in F: 8 tests, one Holm family. An outcome is claimed
for a family only if both corpora reach it. Prediction: superiority of norm-pix for `compound` (it
contains occlusion); no directional prediction for blur_ext, bc_ext and motion. Caveat: one pretraining
run per norm-pix encoder; the s0/s1 run-to-run differences of the same families are reported next to
each effect, and the comparison with s1 is reported as a check.

**H3-E [C, conditional on one run per encoder] Domain within the norm-pix recipe.** ssl_colon_np vs
ssl_imnet_99k_np, each family in F: 4 tests, one Holm family. Prediction: equivalence at +/- 0.02 in all
four. Section 7 replaces this single-run test with a two-seed test if the pretraining runs.

**H3-O [C] Occluder content.** Is the occlusion fragility specific to the black block? For each encoder
in {ssl_colon_s0, ssl_colon_s1, ssl_imnet_99k_s0, ssl_imnet_99k_s1, ssl_colon_np, ssl_imnet_99k_np,
ssl_imnet, ssl_colon_ssl4gie, sup_in1k, sup_imnet}: d = degradation(occ_mean) - degradation(occlusion,
black), and the same for occ_mucosa (20 tests, one Holm family). Prediction: for the four pixel-loss
MAE runs of the revision, superiority of both alternative fills (smaller degradation than black); for
the others, no prediction. Also reported [S]: the Phase 2 domain contrasts repeated with occ_mean and
occ_mucosa as the occlusion family (same Holm and pairing rules as the Phase 2 primary), and the
false-positive rate of negatives at the frozen threshold for each fill.

## 5. Occlusion by polyp coverage and the context decomposition (revision plan 3.2)

Data: Phase 2 outputs of `occlusion` and `occlusion_avoid` (geo; full as [S]). The descriptive coverage
and false-positive summaries of Phase 2 are known; this section is therefore [S] except where marked.

- **Strata** (plan 3.2): coverage 0, (0, 0.5], (0.5, 1]. Recall retention per stratum and severity =
  recall of the stratum's positive frames under occlusion / recall of the same frames clean, pooled per
  repetition, mean over repetitions, recording-clustered bootstrap (2,000 replicates). F1 retention with
  positives of coverage > 0.5 excluded from both the perturbed and the clean set. Polyp box area
  (fraction of the frame) is reported per stratum, because larger polyps fall in higher strata.
- **Sequential AUROC decomposition** [C for the decision rule below, on outputs already produced].
  Per cell and severity, with A(P, N) the AUROC of positive scores P against negative scores N,
  restricted to positive frames that have an occlusion_avoid row:
  total = A(Pc, Nc) - A(Po, No) = N_eff + C_eff + T_eff, where
  N_eff = A(Pc, Nc) - A(Pc, No) (negatives occluded),
  C_eff = A(Pc, No) - A(Pa, No) (polyp context occluded, box outside the polyp),
  T_eff = A(Pa, No) - A(Po, No) (box placed at random, so it may cover the polyp).
  c = clean, o = occlusion, a = occlusion_avoid; No are the negatives of the `occlusion` condition.
  Each component is averaged over severities and tested per encoder against 0 with the corrected
  t-test, TOST at +/- 0.02 (Holm over encoders, per component). Decision per encoder: "context-driven"
  if N_eff + C_eff is significantly above 0 and T_eff is equivalent to 0; "target-driven" if T_eff is
  significantly above 0 and N_eff + C_eff is equivalent to 0; otherwise "mixed or inconclusive".
  The skipped occlusion_avoid frames (no room outside the box) are counted per cell; the total over the
  retained positives is reported next to the full-set degradation of Phase 2.

## 6. External test on PolypGen [S]

- Pack: `polypgen_clean_test_extended` (polyp-db-analysis build, 4,628 frames, 1,254 positive,
  3,374 negative). Clusters for the bootstrap: centre (C1-C6) for centre frames, sequence for the
  negative sequences (13 clusters). Prevalence differs from SUN (0.27 vs 0.50), so AUROC and AP are the
  endpoints; F1 at the frozen SUN validation threshold is reported as secondary.
- Conditions: clean, blur (sigma 0.5-2.0), occlusion (5, 10, 20%, black), occ_mean (5, 10, 20%), with
  boxes drawn by the Phase 2 geometry from the HMAC seed of each row. No polyp boxes are used.
- Every geo checkpoint (15 per encoder) is evaluated on the whole pack. Reported per encoder: mean over
  cells of clean AUROC and family degradations, with two intervals: the range over cells (training
  variance) and the cluster bootstrap of the cell-averaged value (test-sampling variance; 13 clusters,
  so the interval is wide). The SUN contrasts are repeated descriptively. No decision is taken on
  PolypGen: the test set is shared by all cells, so the corrected t-test does not apply, and 13 clusters
  cannot support a confirmatory claim.

## 7. Controlled recipe experiment (runs only after Iván's approval)

Question: is the remaining gap between the norm-pix encoders (occlusion degradation 0.016-0.019) and
SSL4GIE / the official MAE (<= 0.007) an effect of the optimisation recipe, and does domain still not
matter under the recipe that gives robust encoders?

- Recipe `rcp`: the stored SSL4GIE arguments, i.e. norm_pix_loss, effective batch 768 (128 x accum_iter 6
  on one GPU), blr 1.5e-4 (lr 4.5e-4), min_lr 0, warm-up 40, 400 epochs, weight decay 0.05, mask ratio
  0.75, AMP. Everything else as the Phase 2 runs (code, environment, cleaned corpus).
- Runs: HyperKvasir seeds 0 and 1; ImageNet-99k subset seed 99417 with training seed 0, subset seed 29
  with training seed 1 (as s0/s1).
- Downstream: the geo grid of Phase 2 (15 cells, nested learning-rate selection, both checkpoints,
  robustness battery of Phase 2 and Phase 3, PolypGen).
- **H3-B1 [C] Domain under the recipe.** ssl_colon_rcp vs ssl_imnet_99k_rcp, families occlusion and blur
  (primary) and the families of section 4 (secondary), 4 run pairings, Holm within each pairing over
  occlusion and blur. Prediction: equivalence at +/- 0.02 in every pairing for occlusion and blur.
- **H3-B2 [C] The recipe closes the gap.** ssl_colon_rcp_s{0,1} vs ssl_colon_ssl4gie, occlusion: TOST at
  +/- 0.02, both runs. Equivalence in both means the residual gap is explained by the optimisation
  recipe and not by the artefact cleaning of our corpus or by multi-GPU training.
- **H3-B3 [S] Optimisation effect at fixed loss.** ssl_colon_rcp_s0 - ssl_colon_np and
  ssl_imnet_99k_rcp_s0 - ssl_imnet_99k_np, occlusion and blur; this changes batch and learning rate
  together and does not separate them.
- The official-MAE gap (1.28M images, 1,600 epochs) is not closed; it is stated as a limitation.

## 8. Registered secondary analyses [S]

- `full` regime: H3-D contrasts on the new families, no decision; degradation inside vs outside the
  augmentation range (blur 2.0 vs 3.0 and 4.0; bc 0.6 vs 0.4) per encoder and regime.
- Absolute AUROC, positive-class recall and F1 at the frozen threshold per condition; effective
  robustness per new family (offset from a common linear fit of perturbed vs clean AUROC).
- Compound additivity: I = deg(compound) - deg(A) - deg(B) per cell, with A and B the single-component
  conditions (the anchors blur_sigma_1p0, jpeg_q_50, occ_a0p10 and the component bc_b0p6_c1p0),
  corrected t-interval per encoder.
- Sensitivity: H3-D and H3-R on the best-validation-AUROC checkpoints.

## 9. Exploratory [E]

- Frozen-encoder probe (Phase 2 script) on the Phase 3 conditions.
- Anything not listed above.

## 10. Software

Packs: polyp-db-analysis, branch revision/phase3. Rendering, evaluation and analysis:
colonoscopy-ssl-robustness, branch revision/phase3 (`scripts/run_phase3_eval.sh`,
`scripts/phase3_analysis.py`). Commits are recorded in each pack manifest and in the launch record.
