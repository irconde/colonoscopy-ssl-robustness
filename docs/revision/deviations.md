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
