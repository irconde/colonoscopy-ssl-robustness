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
