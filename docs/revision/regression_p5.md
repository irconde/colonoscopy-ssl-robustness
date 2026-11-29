# Regression check of the revision code against the submitted runs

Fine-tuning with the submitted protocol (`exp/sun_baseline.yaml` for SUP-imnet and SSL-imnet,
`exp/sun_domain_ssl.yaml` for SSL-colon; sun_full pack, training seed 47, AdamW lr 1e-3, cosine,
early stopping on validation loss with patience 8), with the encoder checkpoints of the submission
(SSL-colon: `mae_hyperkvasir.pth`; SSL-imnet: `mae_imagenet.pth`; SUP-imnet: AugReg .npz), followed by
the robustness evaluation (`exp/sun_robustness.yaml`, frozen validation threshold of the parent run).
Code: branch revision/phase2 at commit 87c27a9. Environment: torch 2.4.1, timm 0.4.12, one
NVIDIA RTX 6000 Ada per run. The submitted runs used torch 1.9.0 on an A40.

The revision evaluates the test split with the best-epoch weights, as the submitted robustness runs
did, so the reference values are the clean condition of the submitted robustness runs
(docs/revision/v2_test_weights.md). All AUPRC values are computed from the scores.

## Clean test split (990 frames)

| Encoder | Metric | v2 s47 (best epoch) | v2 range s13/29/47 | Revision s47 | Inside range |
|---|---|---|---|---|---|
| SUP-imnet | auroc | 0.8670 | 0.8670-0.9052 | 0.8444 | no |
| SUP-imnet | auprc | 0.8559 | 0.8555-0.9033 | 0.7927 | no |
| SUP-imnet | f1 | 0.7444 | 0.7444-0.8081 | 0.7137 | no |
| SUP-imnet | recall | 0.7525 | 0.7525-0.8101 | 0.7263 | no |
| SSL-imnet | auroc | 0.9791 | 0.9006-0.9791 | 0.9940 | no |
| SSL-imnet | auprc | 0.9809 | 0.9013-0.9809 | 0.9946 | no |
| SSL-imnet | f1 | 0.9069 | 0.7851-0.9069 | 0.9494 | no |
| SSL-imnet | recall | 0.9071 | 0.7879-0.9071 | 0.9495 | no |
| SSL-colon | auroc | 0.9823 | 0.9779-0.9906 | 0.9884 | yes |
| SSL-colon | auprc | 0.9838 | 0.9801-0.9912 | 0.9887 | yes |
| SSL-colon | f1 | 0.9231 | 0.9182-0.9434 | 0.9291 | yes |
| SSL-colon | recall | 0.9232 | 0.9182-0.9434 | 0.9293 | yes |

Best validation epoch (submitted s47 / revision s47): SUP-imnet 8 / 3, SSL-imnet 29 / 30, SSL-colon 7 / 11.
The fine-tuning test pass and the clean condition of the robustness pass give the same AUROC
(SUP-imnet 0.8444, SSL-imnet 0.9940, SSL-colon 0.9884), so both use the same best-epoch weights.

## Perturbed conditions

AUROC and AUPRC of the 16 perturbation conditions plus the pooled perturbed set (34 values per
encoder) inside the submitted seed range: SUP-imnet 2/34, SSL-imnet 0/34, SSL-colon 20/34. SUP-imnet
lies below the band and SSL-imnet above it in every condition, by about the same margin as in the
clean condition; SSL-colon values outside the band lie above it by at most 0.02-0.03.

## Timing

| Step | Wall-clock |
|---|---|
| Fine-tuning, SUP-imnet (11 epochs) | 203 s |
| Fine-tuning, SSL-colon (19 epochs) | 350 s |
| Fine-tuning, SSL-imnet (38 epochs) | 689 s |
| Robustness evaluation, 15,840 frames | 25-29 s per encoder |

## Verdict

- The revision pipeline runs end to end (training, best-checkpoint reload, threshold/weights epoch
  check, per-frame outputs, score-based metrics, robustness evaluation from the frozen parent
  threshold) and is internally consistent.
- SSL-colon reproduces the submitted results: every clean metric lies inside the submitted seed range.
- SUP-imnet (AUROC 0.844 vs 0.867-0.905) and SSL-imnet (0.994 vs 0.901-0.979) fall outside the
  range of the three submitted seeds, in opposite directions. Seed-by-seed reproduction across the
  two software/hardware stacks is not expected: with identical data order, network and initial
  weights, the fp16 kernels of torch 1.9 / A40 and torch 2.4 / RTX 6000 Ada give different training
  trajectories and best epochs. A range of three seeds is also a narrow reference. The comparison
  is therefore not conclusive for these two encoders.
- The ranking at seed 47 changes: SSL-imnet > SSL-colon > SUP-imnet here, SSL-colon > SSL-imnet >
  SUP-imnet in the submitted seed-47 run.
- Required before drawing conclusions: the same check for training seeds 13 and 29 (about 20 min of
  GPU time) to compare distributions rather than single runs.

# Extension: training seeds 13, 29 and 47

Same protocol, code and environment as above for seeds 13 and 29; seed 47 is the run described above. Submitted values: clean and perturbed conditions of the submitted robustness runs (best-epoch weights). sd is the sample standard deviation over the three seeds.

## Clean test split, three seeds (13 / 29 / 47)

| Encoder | Metric | Submitted per seed | Submitted mean ± sd [range] | Revision per seed | Revision mean ± sd [range] |
|---|---|---|---|---|---|
| SUP-imnet | auroc | 0.8696 / 0.9052 / 0.8670 | 0.8806 ± 0.0213 [0.8670, 0.9052] | 0.8729 / 0.8640 / 0.8444 | 0.8604 ± 0.0146 [0.8444, 0.8729] |
| SUP-imnet | auprc | 0.8555 / 0.9033 / 0.8559 | 0.8716 ± 0.0275 [0.8555, 0.9033] | 0.8729 / 0.8465 / 0.7927 | 0.8374 ± 0.0409 [0.7927, 0.8729] |
| SUP-imnet | f1 | 0.7686 / 0.8081 / 0.7444 | 0.7737 ± 0.0322 [0.7444, 0.8081] | 0.7621 / 0.7847 / 0.7137 | 0.7535 ± 0.0363 [0.7137, 0.7847] |
| SUP-imnet | recall | 0.7737 / 0.8101 / 0.7525 | 0.7788 ± 0.0291 [0.7525, 0.8101] | 0.7677 / 0.7859 / 0.7263 | 0.7599 ± 0.0305 [0.7263, 0.7859] |
| SSL-imnet | auroc | 0.9258 / 0.9006 / 0.9791 | 0.9352 ± 0.0401 [0.9006, 0.9791] | 0.9250 / 0.8636 / 0.9940 | 0.9275 ± 0.0652 [0.8636, 0.9940] |
| SSL-imnet | auprc | 0.9215 / 0.9013 / 0.9809 | 0.9346 ± 0.0414 [0.9013, 0.9809] | 0.9291 / 0.8486 / 0.9946 | 0.9241 ± 0.0731 [0.8486, 0.9946] |
| SSL-imnet | f1 | 0.8061 / 0.7851 / 0.9069 | 0.8327 ± 0.0651 [0.7851, 0.9069] | 0.8002 / 0.7914 / 0.9494 | 0.8470 ± 0.0888 [0.7914, 0.9494] |
| SSL-imnet | recall | 0.8101 / 0.7879 / 0.9071 | 0.8350 ± 0.0634 [0.7879, 0.9071] | 0.8040 / 0.7919 / 0.9495 | 0.8485 ± 0.0877 [0.7919, 0.9495] |
| SSL-colon | auroc | 0.9906 / 0.9779 / 0.9823 | 0.9836 ± 0.0064 [0.9779, 0.9906] | 0.9757 / 0.9819 / 0.9884 | 0.9820 ± 0.0063 [0.9757, 0.9884] |
| SSL-colon | auprc | 0.9912 / 0.9801 / 0.9838 | 0.9850 ± 0.0056 [0.9801, 0.9912] | 0.9801 / 0.9836 / 0.9887 | 0.9841 ± 0.0043 [0.9801, 0.9887] |
| SSL-colon | f1 | 0.9434 / 0.9182 / 0.9231 | 0.9282 ± 0.0134 [0.9182, 0.9434] | 0.9101 / 0.9283 / 0.9291 | 0.9225 ± 0.0108 [0.9101, 0.9291] |
| SSL-colon | recall | 0.9434 / 0.9182 / 0.9232 | 0.9283 ± 0.0134 [0.9182, 0.9434] | 0.9101 / 0.9283 / 0.9293 | 0.9226 ± 0.0108 [0.9101, 0.9293] |

## Paired differences per seed (clean)

| Contrast | Metric | Submitted 13 / 29 / 47 (mean) | Revision 13 / 29 / 47 (mean) |
|---|---|---|---|
| SSL-colon − SSL-imnet | auroc | +0.0648 / +0.0773 / +0.0032 (+0.0484) | +0.0507 / +0.1183 / -0.0056 (+0.0545) |
| SSL-colon − SSL-imnet | auprc | +0.0696 / +0.0788 / +0.0029 (+0.0505) | +0.0510 / +0.1350 / -0.0059 (+0.0601) |
| SSL-colon − SSL-imnet | f1 | +0.1373 / +0.1330 / +0.0162 (+0.0955) | +0.1099 / +0.1369 / -0.0203 (+0.0755) |
| SSL-colon − SSL-imnet | recall | +0.1333 / +0.1303 / +0.0162 (+0.0933) | +0.1061 / +0.1364 / -0.0202 (+0.0741) |
| SSL-colon − SUP-imnet | auroc | +0.1210 / +0.0728 / +0.1153 (+0.1030) | +0.1027 / +0.1179 / +0.1440 (+0.1215) |
| SSL-colon − SUP-imnet | auprc | +0.1357 / +0.0768 / +0.1279 (+0.1135) | +0.1072 / +0.1371 / +0.1960 (+0.1467) |
| SSL-colon − SUP-imnet | f1 | +0.1749 / +0.1100 / +0.1788 (+0.1545) | +0.1480 / +0.1436 / +0.2153 (+0.1690) |
| SSL-colon − SUP-imnet | recall | +0.1697 / +0.1081 / +0.1707 (+0.1495) | +0.1424 / +0.1424 / +0.2030 (+0.1626) |

## Perturbed conditions: revision 3-seed mean vs submitted 3-seed range (AUROC)

| Condition | SUP-imnet sub. [range] / rev. mean | SSL-imnet sub. [range] / rev. mean | SSL-colon sub. [range] / rev. mean |
|---|---|---|---|
| ALL-perturbed | [0.855, 0.884] / 0.842 * | [0.888, 0.970] / 0.913 | [0.973, 0.989] / 0.980 |
| bc_b0p6_c0p6 | [0.784, 0.877] / 0.844 | [0.885, 0.976] / 0.884 * | [0.966, 0.990] / 0.985 |
| bc_b0p6_c0p8 | [0.833, 0.895] / 0.853 | [0.890, 0.977] / 0.903 | [0.975, 0.993] / 0.988 |
| bc_b0p8_c0p6 | [0.865, 0.895] / 0.862 * | [0.896, 0.978] / 0.923 | [0.970, 0.993] / 0.987 |
| bc_b0p8_c0p8 | [0.867, 0.899] / 0.858 * | [0.899, 0.980] / 0.932 | [0.979, 0.994] / 0.987 |
| blur_sigma_0p5 | [0.865, 0.906] / 0.859 * | [0.897, 0.977] / 0.928 | [0.980, 0.991] / 0.982 |
| blur_sigma_1p0 | [0.861, 0.905] / 0.854 * | [0.893, 0.969] / 0.928 | [0.982, 0.993] / 0.983 |
| blur_sigma_1p5 | [0.859, 0.904] / 0.849 * | [0.892, 0.957] / 0.927 | [0.983, 0.994] / 0.984 |
| blur_sigma_2p0 | [0.856, 0.907] / 0.845 * | [0.890, 0.946] / 0.924 | [0.984, 0.994] / 0.985 |
| clean | [0.867, 0.905] / 0.860 * | [0.901, 0.979] / 0.928 | [0.978, 0.991] / 0.982 |
| jpeg_q_30 | [0.867, 0.908] / 0.859 * | [0.902, 0.980] / 0.931 | [0.970, 0.996] / 0.984 |
| jpeg_q_50 | [0.867, 0.904] / 0.858 * | [0.898, 0.980] / 0.929 | [0.974, 0.996] / 0.984 |
| jpeg_q_75 | [0.866, 0.905] / 0.860 * | [0.900, 0.980] / 0.929 | [0.977, 0.994] / 0.982 |
| jpeg_q_95 | [0.867, 0.905] / 0.860 * | [0.900, 0.979] / 0.928 | [0.980, 0.991] / 0.983 |
| occ_a0p05 | [0.863, 0.897] / 0.858 * | [0.887, 0.976] / 0.912 | [0.974, 0.988] / 0.980 |
| occ_a0p10 | [0.862, 0.885] / 0.857 * | [0.872, 0.973] / 0.901 | [0.969, 0.983] / 0.978 |
| occ_a0p20 | [0.847, 0.861] / 0.838 * | [0.849, 0.959] / 0.885 | [0.965, 0.978] / 0.973 |

(* revision mean outside the submitted range.) Inside: SUP-imnet 2/17, SSL-imnet 16/17, SSL-colon 17/17

Best validation epoch (13 / 29 / 47): submitted SUP-imnet 5 / 10 / 8, SSL-imnet 9 / 2 / 29, SSL-colon
11 / 12 / 7; revision SUP-imnet 3 / 10 / 3, SSL-imnet 12 / 1 / 30, SSL-colon 16 / 16 / 11.

Wall-clock per fine-tune, seeds 13 and 29: SUP-imnet 212 s and 340 s, SSL-imnet 371 s and 171 s,
SSL-colon 438 s and 440 s; robustness evaluation 26-29 s.

## Verdict over three seeds

- SSL-colon: reproduced. Means differ by less than 0.006 on every clean metric (AUROC 0.9820 vs
  0.9836), the spreads are the same (sd 0.006), and the revision mean lies inside the submitted range in
  17/17 perturbed conditions.
- SSL-imnet: reproduced at the distribution level. Means within 0.015 on every clean metric (AUROC
  0.9275 vs 0.9352) with a large seed-to-seed spread in both (sd 0.040 and 0.065); the revision mean
  lies inside the submitted range in 16/17 perturbed conditions. The seed-47 result above is the upper
  end of this spread, not a shift.
- SUP-imnet: systematically lower in the revision, by about one submitted sd (clean AUROC 0.8604 vs
  0.8806, AUPRC 0.8374 vs 0.8716); the revision mean lies below the submitted range in 15/17 perturbed
  conditions. Early stopping selects epoch 3 in two of the three revision runs (5 and 8 in the
  submitted ones); the first epochs of this encoder are unstable across seeds in both stacks.
- Paired contrasts: SSL-colon − SUP-imnet is positive for every seed and metric in both sets
  (revision mean AUROC +0.122 vs +0.103). SSL-colon − SSL-imnet is positive on average in both (AUROC
  +0.055 vs +0.048), large for seeds 13 and 29, and close to zero for seed 47 in both (+0.003 submitted,
  −0.006 revision). The qualitative conclusions of the submitted comparison hold; the SSL-colon vs
  SSL-imnet difference depends strongly on the seed, so three seeds are not enough to estimate it
  precisely.
- Early stopping on validation loss often selects very early epochs (1-3) for the ImageNet encoders,
  which drives most of their seed-to-seed spread.
