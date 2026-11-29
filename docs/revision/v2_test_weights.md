# Which weights produced the submitted SUN test results

Audit of the fine-tuning runs behind the submitted results (sun_baseline, sun_domain_ssl,
sun_robustness), from their logs, `*.metrics.json` / `*_last.metrics.json` files and the code
at the commit recorded in each run (`git-commit.txt`).

## Code at the time of the runs

| Experiment | Runs | Commit |
|---|---|---|
| sun_baseline (exp1), sun_domain_ssl (exp2) | 12 (SUP-imnet, SSL-imnet, SSL-colon x seeds 13, 29, 47) | 9e5cc2c |
| sun_robustness (exp5b) | 9 | 6ed947a |

In both commits `train_classification.py` evaluates the test split **once, after the training
loop, with the model still in memory**, i.e. with the weights of the last epoch run. Training stops
by early stopping on validation loss (patience 8, min_delta 1e-4), so the last epoch is the best
validation epoch + 8 in every run. The best-epoch checkpoint is saved and pointed to by
`<stem>.pth`, but it is not reloaded before the test pass. The F1-optimal threshold τ applied to
the test scores is the one computed on the validation split **at the best epoch**.

Outputs:

- `<stem>.metrics.json`: `epoch` = best validation epoch, `test_primary` empty.
- `<stem>_last.metrics.json`, `<stem>_test_outputs.csv`, ROC/PR curves: test metrics of the
  last-epoch weights, with the best-epoch τ.

The reporting inputs of sun_baseline and sun_domain_ssl are the `*_last.metrics.json` and
`*_test_outputs.csv` files, so the reported SUN test results of those two experiments are those of
the last-epoch weights.

Commit 9e84437 ("Reload best checkpoint before final evaluation", 2025-11-07) changed this: from
then on the best checkpoint is reloaded before the test pass, with a fallback to the in-memory
weights (and a printed warning) if the reload fails. That commit is later than the runs above and is
part of the submitted code (submitted-v1), so the submitted code does not reproduce the evaluation
that produced the submitted numbers in this respect.

## Per run

| Exp | Model | Seed | Best val epoch | Evaluated epoch (test) | τ epoch | Test AUROC (reported) | Test `auprc` (reported) |
|---|---|---|---|---|---|---|---|
| exp1 | SUP-imnet | 13 | 5 | 13 | 5 | 0.9131 | 0.7182 |
| exp1 | SUP-imnet | 29 | 10 | 18 | 10 | 0.9224 | 0.7278 |
| exp1 | SUP-imnet | 47 | 8 | 16 | 8 | 0.8891 | 0.7191 |
| exp1 | SSL-imnet | 13 | 9 | 17 | 9 | 0.9367 | 0.8234 |
| exp1 | SSL-imnet | 29 | 2 | 10 | 2 | 0.9020 | 0.6916 |
| exp1 | SSL-imnet | 47 | 29 | 37 | 29 | 0.9761 | 0.7597 |
| exp2 | SSL-imnet | 13 | 9 | 17 | 9 | 0.9367 | 0.8234 |
| exp2 | SSL-imnet | 29 | 2 | 10 | 2 | 0.9020 | 0.6916 |
| exp2 | SSL-imnet | 47 | 29 | 37 | 29 | 0.9761 | 0.7597 |
| exp2 | SSL-colon | 13 | 11 | 19 | 11 | 0.9760 | 0.8703 |
| exp2 | SSL-colon | 29 | 12 | 20 | 12 | 0.9634 | 0.8319 |
| exp2 | SSL-colon | 47 | 7 | 15 | 7 | 0.9798 | 0.8485 |

The exp2 SSL-imnet runs have the same epochs and metrics as the exp1 SSL-imnet runs (same
configuration and seeds).

## sun_robustness (exp5b)

The robustness runs do not train (`finetune: none`). They load the parent checkpoint
`<stem>.pth` of the corresponding exp1/exp2 run, which is the **best-epoch** checkpoint, and use
the best-epoch τ. Weights and τ are therefore consistent there, but they are *not* the weights
behind the sun_baseline / sun_domain_ssl test numbers. The clean (unperturbed) condition of
sun_robustness and the sun_baseline / sun_domain_ssl test results are computed on the same 990 test
frames with different weights:

| Model | Seed | Test AUROC, last-epoch weights (exp1/exp2) | Clean AUROC, best-epoch weights (exp5b) |
|---|---|---|---|
| SUP-imnet | 13 | 0.9131 | 0.8696 |
| SUP-imnet | 29 | 0.9224 | 0.9052 |
| SUP-imnet | 47 | 0.8891 | 0.8670 |
| SSL-imnet | 13 | 0.9367 | 0.9258 |
| SSL-imnet | 29 | 0.9020 | 0.9006 |
| SSL-imnet | 47 | 0.9761 | 0.9791 |
| SSL-colon | 13 | 0.9760 | 0.9906 |
| SSL-colon | 29 | 0.9634 | 0.9779 |
| SSL-colon | 47 | 0.9798 | 0.9823 |

## Consequences for the submitted manuscript

- sun_baseline and sun_domain_ssl test results: affected. They describe models selected by early
  stopping 8 epochs *after* the best validation epoch, thresholded with τ from a different epoch.
  The protocol stated as "best validation checkpoint" (if the manuscript states it) is not what was
  evaluated.
- sun_robustness: weights and τ consistent (best epoch); not affected by this issue, but its clean
  baseline is not the same model as the sun_baseline / sun_domain_ssl numbers, so cross-experiment
  comparisons (e.g. drop from clean) mix two checkpoints per run.
- The `auprc` field of the metric blocks is the value logged by training; whether the manuscript
  AP values come from this field or are recomputed from `*_test_outputs.csv` by the report scripts
  must be checked against the report code before quoting them.

For the revision, test evaluation reloads the best-epoch checkpoint and aborts if it cannot, and
checks that τ comes from the same epoch as the evaluated weights.

## Where the reported AUPRC comes from

Training logs a metric block per split. For the sun_baseline / sun_domain_ssl test passes, the
logged `auprc` equals the average precision of the **hard predictions** (`pred` column of
`*_test_outputs.csv`, i.e. 0/1 at τ), not of the scores (`prob` column). AUROC is logged from the
scores. Recomputed with scikit-learn `average_precision_score` / `roc_auc_score` on the 990 test
frames of each run (last-epoch weights, as reported):

| Model | Seed | Logged `auprc` | AP from scores | AP from hard predictions | Logged AUROC | AUROC from scores |
|---|---|---|---|---|---|---|
| SUP-imnet | 13 | 0.7182 | 0.9157 | 0.7182 | 0.9131 | 0.9131 |
| SUP-imnet | 29 | 0.7278 | 0.9217 | 0.7278 | 0.9224 | 0.9224 |
| SUP-imnet | 47 | 0.7191 | 0.8815 | 0.7191 | 0.8891 | 0.8891 |
| SSL-imnet | 13 | 0.8234 | 0.9385 | 0.8234 | 0.9367 | 0.9367 |
| SSL-imnet | 29 | 0.6916 | 0.8974 | 0.6916 | 0.9020 | 0.9020 |
| SSL-imnet | 47 | 0.7597 | 0.9787 | 0.7597 | 0.9761 | 0.9761 |
| SSL-colon | 13 | 0.8703 | 0.9767 | 0.8703 | 0.9760 | 0.9760 |
| SSL-colon | 29 | 0.8319 | 0.9657 | 0.8319 | 0.9634 | 0.9634 |
| SSL-colon | 47 | 0.8485 | 0.9815 | 0.8485 | 0.9798 | 0.9798 |

Use of these values by the report scripts (`sun_baseline_report.py`, `sun_domain_ssl_report.py`,
unchanged in this respect since their creation in October 2025, c962943 / af9241f / 95a1f7b):

- Point estimates per run and their means: taken from the logged `test_primary` block. The
  frame-level metrics recomputed from `*_test_outputs.csv` (`compute_binary_metrics`, AP from
  scores) only fill keys that are missing or non-finite (`_merge_metric_block`, `_ensure_loss`),
  so the reported AUPRC is the hard-prediction AP.
- Bootstrap intervals and paired differences: recomputed from `*_test_outputs.csv` with
  `compute_binary_metrics`, i.e. AP from scores.

Point estimates and intervals of AUPRC therefore refer to two different quantities in the
sun_baseline and sun_domain_ssl tables. The hard-prediction AP (0.69-0.87) is much lower than the
score-based AP (0.88-0.98) and is not the usual AUPRC.

sun_robustness: the per-condition `auprc` in `test_perturbations.per_tag` is computed by
training from the positive-class scores (`average_precision_score(labels, scores)`), and
`sun_robustness_report.py` reads it from there, so its AUPRC is score-based.

For the revision every AUPRC is computed from the scores, and point estimates and intervals use
the same function.
