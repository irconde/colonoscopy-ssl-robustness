# Deviations from and clarifications of the analysis plan (analysis-plan-v1)

Each entry: date, what, why. Entries are appended, never edited.

1. **2026-11-29, launcher scheduling (no effect on results).** The batch was restarted 25 minutes after
   launch with whole (repetition, fold) cells assigned to each worker (commit c860bf7) because the
   second GPU was idle while waiting for selected learning rates. One interrupted robustness
   evaluation (geo r0 f0 ssl_imnet_99k_s0) was deleted and re-run; all fine-tuning runs were kept.
   Recorded in `checkpoints/classification/cv/launch_record.txt`.
2. **2026-11-30, test evaluation of the selected run.** The plan does not state how the selected run
   is evaluated on the test fold. The clean condition of its robustness evaluation (same test frames,
   best-validation-loss weights, frozen validation threshold) is used as its test evaluation; the
   learning-rate candidates never score the test split.
3. **2026-11-30, Holm family.** The plan adjusts "2 contrasts x 2 families" with Holm. With several
   pretraining runs, the four tests are formed per combination of one SSL-Colon run and one
   SSL-ImNet-99k run: (Colon_s vs 99k_t, Colon_s vs SUP-IN1k) x (occlusion, blur); Holm is applied
   within each of the four combinations, and an outcome is claimed only if every pairing reaches it.
4. **2026-11-30, a fourth outcome label.** The plan lists superiority, equivalence and inconclusive.
   A Holm-significant difference favouring the control would otherwise be labelled inconclusive; it
   is labelled "inferiority" instead. It did not occur in the primary analysis.
5. **2026-11-30, SSL4GIE contrasts (secondary).** Holm is applied within the four SSL4GIE tests of each
   combination, separately from the primary tests.
6. **2026-11-30, absolute recall and F1.** The per-condition recall and F1 stored by the robustness
   evaluation are class-averaged. The secondary tables recompute positive-class recall and F1 from the
   per-frame predictions at the frozen validation threshold, pooled per repetition.
7. **2026-11-30, frozen-encoder probe.** Not in the plan; reported as exploratory. Its feature
   extraction was deferred until the GPUs were free after the exploratory norm-pix pretraining.

## Phase 3 (plan: `docs/revision/phase3_plan.md`, tag phase3-plan-v1)

8. **2026-12-01, mucosa donor crops (clarification, before any evaluation).** The plan draws the donor
   frame and crop position of `occfill_mucosa` from the row seed. Negative SUN frames have a black
   border, so a crop could be partly black and reproduce the black block. The pack builder redraws
   (same RNG) while more than 1% of the crop has all channels below 20; at most 3 draws were needed in
   any cell. Donors are negative frames of the cell's training split (checked by
   `scripts/check_phase3_packs.py`), so no test or validation frame is used as filler.
9. **2026-12-01, PolypGen pack provenance (clarification).** `data_packs/polypgen_clean_test_extended`
   is the PolypGen clean test pack built for the submission (polyp-db-analysis d78ed76, staged in the
   v3 pack workspace), copied byte for byte; images are read from the SSL4POLYP data folder (not
   modified).
10. **2026-12-03, result files kept out of the public repository (history rewritten).** At the author's
    request, the result reports and tables (`phase2_results.md`, `phase3_results.md`,
    `docs/revision/phase2/`, `docs/revision/phase3/`, `docs/revision/figures/`) are kept in an internal
    repository and removed from the history of branches revision/phase2 and revision/phase3 (commits after
    the tag analysis-plan-v1, which is unchanged, as are a75726e, c860bf7 and 55de110). Commits that
    only added results were dropped; author and commit dates are unchanged. Rewritten hashes referenced
    in launch records: phase3-plan-v1 098eae9 -> 7c5158c (registration commit, date
    2026-12-01T12:22:08Z unchanged), Phase 3 evaluation launch 3d8ce5b -> 8aa41ca, recipe experiment
    launch e0ecc1c -> 1fccf65, recipe checkpoints b4dba2a -> edbe406, norm-pix checkpoints
    4f111ad -> 764f8f4. No code, configuration or registered plan changed.
11. **2026-12-03, AUROC retention computed per cell.** `scripts/secondary_outputs.py` computed AUROC
    retention as the ratio of the mean pooled AUROC (predictions of the five folds of each repetition
    pooled, mean over repetitions) to the mean pooled clean AUROC. It now computes the ratio of perturbed
    to clean AUROC within each cell and averages it over the 15 cells, the unit of the primary endpoint
    and of the corrected repeated k-fold test. Retention is a secondary, descriptive measure; no
    registered test changes. Recall retention by polyp-coverage stratum stays pooled per repetition
    (phase3_plan.md, section on strata), because a single cell holds few polyp recordings per stratum.
12. **2026-12-03, status of the Phase 3 plan (clarification).** `phase3_plan.md` was committed (tag
    `phase3-plan-v1`) on 2026-12-01 at 12:22 UTC, before the Phase 3 evaluation (12:36 UTC) and the recipe
    pretraining (12:47 UTC) were launched, but it was first pushed to the public repository on 2026-12-03,
    after those evaluations. Its date rests on the commit timestamp only, and the commit was rewritten on
    2026-12-03 (entry 10). The plan is therefore a plan specified in advance, not a public pre-registration;
    the words "registered" in `phase3_plan.md` refer to the local commit and tag. `analysis_plan.md`
    (tag analysis-plan-v1) was pushed before the cross-validation runs were launched.
13. **2026-12-04, audit notes kept out of the public repository.** At the author's request,
    `v2_test_weights.md` (weights and thresholds behind the submitted SUN test results) and
    `regression_p5.md` (regression check of the revision code against the submitted runs, cited in
    section 6 of `analysis_plan.md`) are removed from the current tree because they contain metric tables.
    They remain in the history of branches revision/phase2 and revision/phase3 and in the internal
    repository. No code, configuration or registered plan changes.
14. **2026-12-05, decomposition decision rule reported as secondary.** Section 5 of `phase3_plan.md`
    labels the decision rule of the sequential AUROC decomposition (context-driven, target-driven, or
    mixed or inconclusive) as confirmatory "on outputs already produced". The rule was written after the
    Phase 2 `occlusion` and `occlusion_avoid` outputs existed and after their descriptive coverage and
    false-positive summaries were known, so the manuscript and Additional file 1 report it as a
    pre-specified secondary analysis. The computation and its result (every encoder mixed or
    inconclusive) are unchanged. No code, configuration or registered plan changes.
15. **2026-12-05, absolute metrics per family (section 8 of `phase3_plan.md`).** The plan lists absolute
    AUROC, positive-class recall and F1 at the frozen threshold per condition. The manuscript and
    Additional file 1 report them per family, averaged over the conditions of the family, as the mean
    over the 15 cells, consistent with the clean results. `phase3_analysis.py` pools the predictions of
    the five folds of each repetition before computing AUROC, which mixes the score scales of five
    models and gives lower values (by up to 0.167). Recall is identical under both definitions.
    Per-condition values are available from the authors. No code, configuration or registered plan
    changes.
16. **2026-12-06, external test on PolypGen not reported (section 6 of `phase3_plan.md`).** Section 6 was
    included in the plan in error: the study asks about robustness to synthetic acquisition perturbations, and an
    external test of clean performance at other centres and with other equipment is outside that question. No
    reviewer requested it. The evaluation (section 6, extended to the recipe runs in section 7) had already been
    run when the error was identified, so the decision not to report it in the article or in Additional file 1
    was taken with the results known. The results are available from the authors. The code, configurations and
    pack descriptors remain in the repository (`config/exp/cv_polypgen.yaml`, `scripts/phase3_analysis.py`,
    `scripts/recipe_analysis.py`). The plan gave 13 bootstrap clusters; the code used 24 (six centres and 18
    negative sequences). PolypGen frames were also part of the near-duplicate check (`scripts/dataset_overlap.py`)
    and of its calibration; Additional file 1 reports that check for SUN only. No registered plan changes.
17. **2026-12-06, fine-tuning protocol sensitivity analysis (post hoc, raised in internal review).** A
    colleague who reviewed the revised manuscript (not one of the journal's reviewers) questioned the
    shared fine-tuning protocol: no layer-wise learning-rate decay, drop path,
    mixup or CutMix, a candidate learning-rate grid whose lowest value was selected in most cells for
    several encoders, checkpoints selected during the warmup, and ImageNet input statistics for the AugReg
    supervised weights, which were trained with mean and standard deviation 0.5. A sensitivity analysis of
    the primary contrasts was specified in `sensitivity_protocol.md` after all results were known and
    committed before it was launched: arm S-a extends the grid to 1e-4 and 5e-5 under the primary
    protocol, and arm S-b uses layer-wise decay 0.65, drop path 0.1 and the AugReg input statistics for
    SUP-IN1k. Code: optional `layer_decay`, `drop_path`, `save_optimizer_state` and model `input_norm`
    settings whose defaults reproduce the primary protocol, model config `sup_in1k_n05`, the launcher
    `scripts/run_sensitivity_protocol.sh` and `scripts/sensitivity_protocol_analysis.py`; the generated
    experiment configurations list the new model key. No registered plan changes.

18. **2026-12-06, SSL-Colon-SSL4GIE at the fine-tuning rate of SSL-Colon-rcp s0 (post hoc sensitivity
    analysis, raised in internal review).** A colleague who reviewed the revised manuscript (not one of the
    journal's reviewers) noted that SSL-Colon-SSL4GIE reuses the rate selected for SSL-Colon s0 (baseline
    recipe), as `analysis_plan.md` (section 2) fixed before the SSL4GIE-recipe runs existed, whereas H3-B2
    (`phase3_plan.md`, section 7) uses it as the reference for SSL-Colon-rcp s0 and s1. The two rates differ
    in 6 of the 15 geo cells. H3-B2 is repeated as a sensitivity analysis with SSL-Colon-SSL4GIE refitted in
    those cells at the rate of SSL-Colon-rcp s0, as each s1 run takes the rate of the s0 run of its corpus
    and recipe. It runs on the common-viewport-mask grid of deviation 19 (`--viewport-mask`), whose
    per-cell rates equal those of the primary grid, and compares with that grid's outputs. The analysis was
    specified after all results were known and committed before it was launched. Code:
    `scripts/run_ssl4gie_rcp_rate.sh` and `scripts/ssl4gie_rcp_rate_analysis.py`. The primary analysis and
    the registered plans are unchanged.

19. **2026-12-06, viewport-mask sensitivity analysis (post hoc, raised in review).** Review of the
    preprocessing found that the SUN frames carry no letterbox padding but that the endoscope's
    octagonal viewport mask depends on the class: at the 224 x 224 model input the black corner area is
    0.0523 of the image in positive frames and 0.0182 in negative frames, with no overlap (black fraction
    alone separates the classes with AUROC 1.0 in every split). Positive and negative frames were exported
    separately in the SUN distribution, and the difference holds within the same colonoscopy recording.
    An evaluation-only test of the Phase 2 geo checkpoints showed that the fine-tuned classifiers use it:
    giving every frame the same corners raised the false-positive rate on negatives of every
    self-supervised encoder. A sensitivity analysis re-fine-tunes the geo grid with the corner viewport
    standardised to a common mask M (`M_224.npy`, SHA-256
    c320b6d83964efec600002d97b46460d7f8edbb327fa108a9fda079ea0c3e54b; the union over all 14,058 pack
    frames of the border-connected pixels with maximum channel value 10 or less after the 224 resize,
    0.0589 of the image). The pixels of M are set to 0 right after the resize in training, validation and
    test, before training augmentation and before every test perturbation (also in the donor frames of the
    mucosa fill). Scope: geo regime, the 14 geo encoder-runs of the Phase 2 and Phase 3 grid, the 15
    cells, the learning rate selected for each cell in the primary nested selection (no new selection),
    the same seeds, early stopping, validation-loss checkpoint selection (validation AUROC as
    sensitivity) and frozen-threshold rules, and the full Phase 2 and Phase 3 perturbation batteries.
    The analysis is the one of the analysis plan (corrected repeated k-fold t-test, TOST with margin
    0.02, Holm adjustment, every-pairing rule) and the recipe contrasts. It is reported as a post hoc
    sensitivity analysis and does not replace the primary results. Code: optional `--viewport-mask`
    (default off, which reproduces the primary pipeline exactly; `tests/test_viewport_mask.py`), recorded
    with its SHA-256 in the run configuration, and the launcher `scripts/run_cv_mask.sh`. The mask file is
    not versioned. No registered plan changes.

20. **2026-12-08, third pretraining run per SSL arm (post hoc sensitivity analysis).** Decided after the
    results of the primary, Phase 3, recipe and viewport-mask analyses were known. Each of the four SSL arms
    (SSL-Colon and SSL-ImNet-99k with the baseline MAE recipe, SSL-Colon-rcp and SSL-ImNet-99k-rcp with the
    SSL4GIE recipe) gets a third pretraining run, s2 (training seed 2), to describe the run-to-run spread
    with three runs instead of two. The primary analysis and the Phase 3 analyses keep s0 and s1 and are
    unchanged; s2 enters only as a sensitivity analysis on the viewport-mask grid of deviation 19, where the
    every-pairing rule is repeated with three runs per arm (9 SSL-Colon x SSL-ImNet-99k pairings, 3
    SSL-Colon x SUP-IN1k pairings) and the between-run standard deviation of each arm is reported.
    Pretraining: the s0/s1 arguments of each recipe, seed 2 (`scripts/run_s2_pretrain.sh`); HyperKvasir
    corpus as before; for the ImageNet arms a new class-stratified subset of 99,417 images built by
    `scripts/make_imagenet_subset.py --seed 2` (`data/mae_lists/imagenet_99k_seed2.txt`), shared by the
    baseline and rcp s2 runs, as subsets 99417 and 29 are shared by the s0 and s1 runs. Two declared
    differences from s0/s1: (a) the baseline s2 runs are launched through `scripts/pretrain/launch_mae.sh`
    (the code of this repository) instead of the per-run `launch.sh` of the original code base; the logged
    arguments are identical except data paths and seed, and the ported code reproduced the s0 train loss
    bit for bit over the first two epochs (`mae_runs.md`); (b) to fit the disk, the s2 runs keep the
    checkpoints of epochs 99, 199, 299 and 399 (`SAVE_EPOCHS=100 KEEP_LAST=1 KEEP_EVERY=100`, plus the
    15-minute saves used only to resume), and the clean-up of old checkpoints orders them by epoch number
    instead of by file name (the file-name order could remove the newest checkpoint). Neither changes the
    training; the epoch-399 checkpoint used for fine-tuning is always written and is verified (it loads,
    epoch 399) and its SHA-256 recorded before use. Fine-tuning: masked grid
    only (no unmasked s2 cells), all three candidate rates per cell; the rate selected in the primary grid
    for the s0 run of the arm is used for the main s2 sensitivity (as s1 inherits it), and the rate with the
    lowest masked validation loss is reported as a further sensitivity (`<model>_self`). No s2 file is
    deleted: the pretraining runs keep checkpoints 99, 199, 299 and 399, and the masked grid keeps the
    weights, metrics, validation outputs, logs and evaluation outputs of all three candidates of every cell
    (the deletion options of the launchers, `DELETE_INTERMEDIATE`, `PRUNE` and `PRUNE_VALAUROC`, are off).
    Power cut, 2026-12-09 (about 08:36 CET), during wave 1 (baseline s2 runs). Both runs were resumed from
    their newest checkpoint that loads: SSL-Colon s2 from the end of epoch 299 (its newest file,
    checkpoint-378, was truncated by the cut; it was skipped, then overwritten when the resumed run
    reached epoch 378 and removed by the run's checkpoint retention), SSL-ImNet-99k s2 from
    checkpoint-353, a 15-minute save written during epoch 353, so training restarts at epoch 354 and the
    remaining iterations of epoch 353 are not run. After a resume the data order and random state are not
    those of an uninterrupted run, and the train log repeats the epochs run again. From the resume on, the
    s2 runs keep the two newest checkpoints instead of one (`KEEP_LAST=2`), so the corrupt file cannot
    displace the newest resume point; this changes retention only. Code: four model
    configs `ssl_*_s2`, `scripts/run_cv_mask_s2.sh`, LR_SOURCE entries for s2, and a `--runs` option of the
    analysis scripts whose default (s0,s1) reproduces their existing outputs. No registered plan changes.

21. **2026-12-10, clarification of entry 19.** "Raised in review" in entry 19 means an internal review: the
    viewport mask was found during a check of the preprocessing prompted by a colleague who reviewed the
    revised manuscript (not one of the journal's reviewers), as in entries 17 and 18. No code,
    configuration or registered plan changes.

22. **2026-12-11, display labels of three encoders (reporting only).** The revised manuscript and Additional
    file 1 label the encoders pretrained with the SSL4GIE recipe SSL-Colon-S4G and SSL-ImNet-99k-S4G
    (previously SSL-Colon-rcp and SSL-ImNet-99k-rcp) and the released checkpoint of Sanderson and
    Matuszewski SSL-Colon-S4G-pub (previously SSL-Colon-SSL4GIE), because the suffix -rcp did not name the
    recipe. Model keys, configurations, checkpoints, file names, and both analysis plans are unchanged
    (`ssl_colon_rcp_s*` = SSL-Colon-S4G, `ssl_imnet_99k_rcp_s*` = SSL-ImNet-99k-S4G, `ssl_colon_ssl4gie` =
    SSL-Colon-S4G-pub). No data, analysis, or result changed. `scripts/supplementary_r1.py` now prints the
    new labels and the panel titles used in Additional file 1.

23. **2026-12-12, code of the post hoc mask and recipe analyses made public (no result changes).** The per-frame
    black measures and class separation, the construction of the common viewport mask M, the test-time mask
    evaluation and its summary, the original-versus-masked grid contrasts (with the s2 runs of deviation 20)
    and the recipe-versus-corpus contrasts had run from an internal results folder, with fixed workstation
    paths, so the public code could not rebuild M or any common-mask result. The scripts are added with
    command-line paths instead of fixed ones and no change to their computations: `scripts/viewport_black_measure.py`,
    `viewport_black_analysis.py` (which also writes the black fraction by class reported in the article, formerly
    computed by an internal table script), `build_viewport_mask.py` (which also prints the SHA-256 of M),
    `eval_viewport_mask.py`, `summarize_viewport_mask.py`, `mask_grid_analysis.py` and `recipe_corpus_test.py`.
    On 2026-12-12, run from a clean checkout on the workstation, they reproduced every internal output byte for
    byte (the test-time evaluation was rerun for one cell, r0f0), and M with the SHA-256 given in entry 19. M stays
    unversioned and is rebuilt from the SUN frames. No configuration, registered plan, data or result changes.
