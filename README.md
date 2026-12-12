Official code repository for the paper entitled "Benchmarking self-supervised pretraining for frame-level colonoscopy polyp detection under synthetic acquisition perturbations"

Authors:
- Vincent Yip<sup>1</sup>
- Ahmed Abuhalimeh<sup>1</sup>
- Celso Campos<sup>2</sup>
- Florentino Fdez-Riverola<sup>2,3</sup>
- Ivan Rodriguez-Conde<sup>2</sup>

1. University of Arkansas at Little Rock, Department of Computer Science, Little Rock, AR, USA
2. Universidade de Vigo, Department of Computer Science, ESEI – Escola Superior de Enxeñería Informática, Ourense, Spain
3. SING Research Group, Galicia Sur Health Research Institute (IIS Galicia Sur), SERGAS-UVIGO, Vigo, Spain

## Citation

The paper is under review. Until it is published, please cite it as:

```
Yip V, Abuhalimeh A, Campos C, Fdez-Riverola F, Rodriguez-Conde I. Benchmarking self-supervised pretraining for
frame-level colonoscopy polyp detection under synthetic acquisition perturbations. Manuscript under review; 2026.
```

## Code origin

The fine-tuning and evaluation code started from [SSL4GIE](https://github.com/ESandML/SSL4GIE), the code release of
E. Sanderson and B. J. Matuszewski, "A Study on Self-Supervised Pretraining for Vision Problems in Gastrointestinal
Endoscopy" ([IEEE Access, 2024](https://ieeexplore.ieee.org/document/10478725); [arXiv](https://arxiv.org/abs/2401.06278)),
distributed under the Apache License 2.0. Under `src/colonoscopy_ssl_robustness/`, the model wrappers
(`models/models.py`), the DPT decoder (`models/DPT_decoder.py`, unchanged), the copy of the MAE code in `models/mae/`
and the initial versions of `classification/train_classification.py` and `classification/eval_classification.py`
derive from that release; all except the DPT decoder have been modified for this study. The SSL-Colon-S4G-pub encoder is the HyperKvasir MAE checkpoint released with
SSL4GIE (CC BY-NC 4.0), and the SSL4GIE-recipe pretraining runs reuse the arguments stored in that checkpoint.

## Branches, plans and results

| Branch | Content |
|---|---|
| `main` | Current code: the revision (same as `revision/phase3`). The state before the revision is tagged `v1-submission` (single SUN split, three training seeds). |
| `revision/phase2` | Revision, cross-validation study: MAE pretraining runs, recording-grouped 5-fold cross-validation repeated over 3 partitions, robustness battery, primary and secondary analyses. |
| `revision/phase3` | Revision, extended study (contains `revision/phase2`): extended perturbation battery, filled occluders, PolypGen external test (run, not reported in the article: deviation 16), SSL4GIE-recipe pretraining, supplementary figures, near-duplicate check, inference benchmark, and the post hoc analyses of deviations 17 to 23. |
| `revision/mask-sensitivity`, `revision/s2-runs`, `revision/rename-s4g` | Working branches of the post hoc analyses (deviations 17 to 22), merged into `revision/phase3`; kept for their history. |
| `anonymous-submission` | Anonymised snapshot of 29 April 2026, made for double-blind review under an earlier title of this work; not used in the revision. |

The analysis plans and their deviations are versioned with the code:

- `docs/revision/analysis_plan.md`, tag `analysis-plan-v1` (commit a75726e, 29 November 2026): primary endpoint,
  contrasts, equivalence margin and decision rule of the cross-validation study. It was pushed to this
  repository before the cross-validation runs were launched.
- `docs/revision/phase3_plan.md`, tag `phase3-plan-v1` (commit 7c5158c, 1 December 2026, 12:22 UTC): plan of the
  extended study. It was committed before the Phase 3 evaluations and pretraining runs were launched, but it was
  first pushed on 3 December 2026, after those evaluations. Its date rests on the commit timestamp only, so it is a
  plan specified in advance, not a public pre-registration.
- `docs/revision/deviations.md`: every deviation from and clarification of both plans, dated and appended.

### Terms of the repository and of the article

The code, the plans and the deviations log use the vocabulary of the plans; the revised article uses its own:

| Repository | Article |
|---|---|
| Phase 2, `analysis_plan.md` (tag `analysis-plan-v1`) | first analysis plan, cross-validation study, original battery |
| Phase 3, `phase3_plan.md` (tag `phase3-plan-v1`) | second analysis plan, extended battery and filled occluders |
| `occlusion` (`occ_a*`) | black occlusion |
| `occlusion_avoid` (`occ_avoid_a*`) | polyp-avoiding occlusion |
| `occ_mean`, `occ_mucosa` (`occfill_mean_a*`, `occfill_mucosa_a*`); "alternative occluders" | mean fill, mucosa fill (filled occluders) |
| `blur_ext`, `bc_ext`, `motion`, `compound` | blur beyond the augmentation range (σ 3 and 4), strong brightness/contrast reduction, motion blur, compound conditions |
| baseline MAE recipe (`ssl_colon_s*`, `ssl_imnet_99k_s*`) | baseline recipe |
| `rcp` (`ssl_*_rcp_s*`) | SSL4GIE recipe, suffix -S4G (see Encoder labels) |
| `geo`, `full` | geo and full augmentation regimes |
| `--viewport-mask`, `cv_mask` | common viewport mask (post hoc) |
| [C], [S], [E] in the plans | confirmatory, secondary and exploratory analyses; the article adds P for post hoc |
| H3-D, H3-R, H3-E, H3-O, H3-B1, H3-B2, H3-B3 | domain contrasts on the extended families, norm-pix recipe effect, domain within norm-pix, occluder content, domain under the SSL4GIE recipe, SSL-Colon-S4G versus SSL-Colon-S4G-pub, optimisation effect at fixed loss |

Results (reports, tables, figures) are not kept in this repository; they are reported in the manuscript and its
Additional file 1. The analysis scripts write to the git-ignored `results/` and `checkpoints/` folders (and to
git-ignored paths under `docs/revision/`).

## Installation

The revision experiments (cross-validation fine-tuning, perturbation evaluation and analysis) ran with Python 3.8,
PyTorch 2.4.1 and CUDA 12.1 on NVIDIA RTX 6000 Ada GPUs.

| File | Runtime |
|---|---|
| `requirements.txt` | Direct dependencies of the revision runtime (also declared in `pyproject.toml`). |
| `requirements-revision.txt` | Full pinned environment of the revision runtime, taken from the installed packages. |
| `requirements-submitted.txt`, `requirements-submitted.lock.txt`, `requirements-submitted-pip.txt` | Runtime of the originally submitted experiments (PyTorch 1.9.0, CUDA 11.1); kept for reference. |

MAE pretraining used a separate environment with timm 0.3.2 and PyTorch 2.4.1 (`docs/revision/mae_runs.md`).

1. Create and activate a Python 3.8 environment (for example `python3.8 -m venv .venv && source .venv/bin/activate`).
2. Install the pinned dependencies:

   ```bash
   pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
   ```

3. Register the package in editable mode without letting pip resolve alternatives:

   ```bash
   pip install --no-deps -e .
   ```

4. Configure cuBLAS before training, because `torch.use_deterministic_algorithms(True)` is active
   (in warn-only mode):

   ```bash
   export CUBLAS_WORKSPACE_CONFIG=:4096:8
   ```

Some auxiliary scripts need packages outside the training environment: `scripts/dataset_overlap.py` uses
`imagehash` and `scikit-image`, and `scripts/imagenet_parquet_to_folders.py` uses `pyarrow`.

## Repository layout

```
config/
├─ base.yaml        # shared defaults: AdamW, weight decay 0.05, batch 128, cosine schedule with 5 warm-up
│                   # epochs, early stopping on validation loss (patience 8), AMP, TF32, seeds
├─ data/            # dataset pack descriptors (sun_full, sun_cv5_r{r}_f{k}[_perturb|_perturb3], PolypGen)
├─ model/           # one file per encoder: key, checkpoint path and SHA-256
└─ exp/             # experiment configs (submitted experiments, cv_finetune_*, cv_robustness_*, cv_phase3_*, cv_polypgen)
data_packs/         # pack manifests and CSV splits (perturbation CSVs of the CV packs are rebuilt, see below)
data/mae_lists/     # file lists (and SHA-256) of the MAE pretraining corpora
docs/revision/      # analysis plans, deviations and technical notes of the revision
scripts/            # launchers, pack/config generators and analysis scripts
src/colonoscopy_ssl_robustness/
├─ classification/  # fine-tuning (train_classification.py), evaluation, metrics, thresholds, analysis
├─ models/mae/      # MAE code (pretraining and ViT), adapted from facebookresearch/mae
├─ polypdb/         # perturbation rendering used at evaluation time
├─ configs/         # layered YAML configs and manifests
└─ utils/           # reporting inputs, TensorBoard helpers
checkpoints/ data/ outputs/ results/   # git-ignored working folders, each with a README
```

Experiment configs compose base, data and model files through a `defaults:` list. Relative config and pack paths are
resolved against `config/` and `data_packs/`; absolute paths are honoured. Pack manifests refer to images through
root identifiers (`sun`, `polypgen_clean`), which `data/roots.json` maps to absolute paths (template:
`data/roots.example.json`). `scripts/check_paths.py` checks that the frames of a split CSV resolve.

## Encoders

Every encoder is a ViT-B/16 with a linear classification head. Model configs are in `config/model/`; place the
encoder weights under `checkpoints/pretrained/vit_b/` with the file names given there.

| Key | Encoder | Source |
|---|---|---|
| `sup_in1k` | SUP-IN1k, supervised ImageNet-1k (AugReg) | `docs/revision/sup_in1k_weights.md` |
| `sup_imnet` | SUP-IN21k, supervised ImageNet-21k then ImageNet-1k (AugReg, `.npz`) | released AugReg weights |
| `ssl_imnet` | SSL-ImNet, official MAE ImageNet-1k encoder | `mae_pretrain_vit_base.pth` |
| `ssl_imnet_99k_s0`, `ssl_imnet_99k_s1` | MAE, ImageNet-1k subsets of 99,417 images | `docs/revision/mae_runs.md` |
| `ssl_colon_s0`, `ssl_colon_s1` | SSL-Colon, MAE on unlabeled GI endoscopy images (HyperKvasir-unlabeled, artefact-cleaned) | `docs/revision/mae_runs.md` |
| `ssl_colon_ssl4gie` | SSL-Colon-S4G-pub, MAE on HyperKvasir-unlabeled released with SSL4GIE | Sanderson and Matuszewski |
| `ssl_colon_np`, `ssl_imnet_99k_np` | As s0, with normalised pixel targets (exploratory) | `docs/revision/exploratory_normpix.md` |
| `ssl_colon_rcp_s{0,1}`, `ssl_imnet_99k_rcp_s{0,1}` | SSL-Colon-S4G, SSL-ImNet-99k-S4G, MAE with the SSL4GIE recipe | `docs/revision/phase3_plan.md`, section 7 |
| `ssl_colon_s2`, `ssl_imnet_99k_s2`, `ssl_colon_rcp_s2`, `ssl_imnet_99k_rcp_s2` | Third pretraining run (s2) of each SSL arm, post hoc, common-mask grid only | `docs/revision/mae_runs.md`, deviation 20 |
| `sup_in1k_n05` | SUP-IN1k with the input statistics of its AugReg pretraining (mean and SD 0.5), arm S-b of the fine-tuning sensitivity analysis only | `docs/revision/sensitivity_protocol.md` |
| `ssl_colon` | SSL-Colon checkpoint of the submitted experiments | `docs/revision/mae_runs.md` |

### Encoder labels

The revised manuscript and Additional file 1 label three encoders differently from their keys:

| Paper label | Key |
|---|---|
| SSL-Colon-S4G s0/s1/s2 | `ssl_colon_rcp_s0`, `ssl_colon_rcp_s1`, `ssl_colon_rcp_s2` |
| SSL-ImNet-99k-S4G s0/s1/s2 | `ssl_imnet_99k_rcp_s0`, `ssl_imnet_99k_rcp_s1`, `ssl_imnet_99k_rcp_s2` |
| SSL-Colon-S4G-pub | `ssl_colon_ssl4gie` |

The analysis plans and the earlier deviation entries use the earlier labels (SSL-Colon-rcp, SSL-ImNet-99k-rcp,
SSL-Colon-SSL4GIE); see deviation 22 in `docs/revision/deviations.md`.

MAE pretraining of the revision encoders:

```bash
scripts/pretrain/launch_mae.sh CORPUS_ROOT SEED OUT_DIR [GPU]
```

`NORM_PIX=1` adds `--norm_pix_loss`; the recipe runs use `NORM_PIX=1 ACCUM=6 BLR=1.5e-4 LR=4.5e-4`
(`scripts/run_recipe_experiment.sh`). The corpora are rebuilt with `scripts/imagenet_parquet_to_folders.py`,
`scripts/make_imagenet_subset.py` and the HyperKvasir cleaning of
[polyp-db-analysis](https://github.com/irconde/polyp-db-analysis); `data/mae_lists/` holds the resulting file lists.

## Revision study

### Cross-validation study (analysis-plan-v1)

1. **Packs.** SUN is split into 5 recording-grouped folds, repeated over 3 partitions (seeds 47, 29, 13); cases of
   one colonoscopy recording stay in one fold (`docs/revision/sun_patient_overlap.md`). Fold packs are versioned in
   `data_packs/sun_cv5_r{r}_f{k}/`. The perturbation CSVs are rebuilt with polyp-db-analysis (their SHA-256 is in each
   manifest), and the configs are regenerated from the manifests:

   ```bash
   scripts/build_cv_packs.sh SUN_ROOT
   python scripts/make_cv_configs.py
   ```

2. **Fine-tuning and robustness evaluation.** `scripts/run_cv_grid.sh` runs regime (`geo`: flips and rotation only;
   `full`: the submitted augmentation with colour jitter and Gaussian blur) x repetition x fold x encoder. In `geo`,
   the learning rate is selected per cell among {2.5e-4, 5e-4, 1e-3} by the lowest validation loss (candidates never
   score the test fold); `full` reuses the `geo` rate of the same cell. The weights of the best validation-loss epoch
   are evaluated on the robustness pack of the fold with frozen validation thresholds (F1-optimal primary, Youden
   sensitivity); the best validation-AUROC checkpoint is evaluated the same way as a sensitivity analysis. Runs
   are resumable and can be shared between GPUs:

   ```bash
   WORKER=0 NWORKERS=2 GPU=0 scripts/run_cv_grid.sh & WORKER=1 NWORKERS=2 GPU=1 scripts/run_cv_grid.sh
   ```

   Outputs go to `checkpoints/classification/cv/<regime>/r<r>/f<k>/<model>/` and the reporting inputs to
   `results/reporting_inputs/cv/`.
3. **Analysis.**

   ```bash
   python scripts/primary_analysis.py      # corrected repeated k-fold t-test, TOST (+/-0.02), Holm, Bayesian correlated t-test
   python scripts/pool_cv_outputs.py       # per-frame outputs pooled per repetition, recording-clustered bootstrap
   python scripts/secondary_outputs.py     # absolute metrics, AUROC retention per cell, coverage strata, effective robustness
   python scripts/probe_frozen.py          # frozen-encoder probe (exploratory)
   python scripts/exploratory_normpix.py   # norm-pix encoders (exploratory)
   ```

   `scripts/after_normpix.sh` chains the norm-pix pretraining, its cross-validation grid and the probe.

### Extended study (phase3-plan-v1)

```bash
scripts/build_phase3_packs.sh            # extended battery and alternative occluders per cell (polyp-db-analysis)
python scripts/check_phase3_packs.py     # pack integrity checks
python scripts/make_phase3_configs.py    # cv_phase3_* and cv_polypgen configs
scripts/run_phase3_eval.sh               # evaluation of the Phase 2 checkpoints: SUN Phase 3 packs and PolypGen (not reported, deviation 16)
python scripts/phase3_gate.py            # determinism gate: anchor conditions must reproduce Phase 2 scores
python scripts/phase3_analysis.py        # H3-D, H3-R, H3-E, H3-O, occlusion decomposition, secondary analyses (PolypGen: not reported)
scripts/run_recipe_experiment.sh         # SSL4GIE-recipe pretraining, geo grid and Phase 3 evaluation
python scripts/recipe_analysis.py        # H3-B1, H3-B2, H3-B3
```

No model is fine-tuned again in this phase except the four recipe encoders.

### Post hoc analyses (deviations 17 to 20)

These analyses were specified after the results of the plans were known. They are reported as post hoc
sensitivity analyses and do not replace the pre-specified ones. Unless stated, they use the geo regime, the
15 cells, the seeds, early stopping, checkpoint selection and frozen thresholds of `run_cv_grid.sh`, and the
tests of the primary analysis. Each launcher documents its variables in its header.

**Common viewport mask (deviation 19).** The black corner mask of the endoscope viewport is larger in every
positive SUN frame than in every negative frame. The common mask M (`M_224.npy`, SHA-256
c320b6d83964efec600002d97b46460d7f8edbb327fa108a9fda079ea0c3e54b) is not versioned; it is rebuilt from the
SUN frames of the packs:

```bash
python scripts/viewport_black_measure.py  --out results/viewport          # per-frame black measures (frames.csv)
python scripts/viewport_black_analysis.py --dir results/viewport          # black fraction by class, letterbox check, rotation corners
python scripts/build_viewport_mask.py --frames results/viewport/frames.csv --out results/viewport   # M_224.npy, prints its SHA-256
python scripts/eval_viewport_mask.py --mask results/viewport/M_224.npy --out results/viewport/testtime r0f0 r0f1 ...   # M at test time only
python scripts/summarize_viewport_mask.py --dir results/viewport/testtime
MASK=results/viewport/M_224.npy WORKER=0 NWORKERS=2 GPU=0 scripts/run_cv_mask.sh &   # geo grid fine-tuned again with M
MASK=results/viewport/M_224.npy WORKER=1 NWORKERS=2 GPU=1 scripts/run_cv_mask.sh
python scripts/mask_grid_analysis.py --orig checkpoints/classification/cv --mask checkpoints/classification/cv_mask --out results/cv_mask_analysis
```

`--viewport-mask PATH` (off by default, which reproduces the primary pipeline exactly) sets the pixels of M to 0
right after the 224 resize in training, validation and test, before augmentation and before every test
perturbation.

**Third pretraining run (deviation 20).** `WAVE=all scripts/run_s2_pretrain.sh`, then `WAVE=link`, pretrains s2
of the four SSL arms; `scripts/run_cv_mask_s2.sh` fine-tunes them on the common-mask grid at the inherited rate
and at their own selected rate (`<model>_self`). The contrasts over the three runs:
`python scripts/mask_grid_analysis.py --mask checkpoints/classification/cv_mask --grids masked --runs s0,s1,s2 --out <dir>`
(`--runs s0,s1,s2_self` for the s2 runs at their own rate; `recipe_corpus_test.py --cv checkpoints/classification/cv_mask
--runs s0,s1,s2` for the recipe contrasts).

**Fine-tuning protocol (deviation 17, `docs/revision/sensitivity_protocol.md`).** Arms S-a (rate grid extended to
1e-4 and 5e-5) and S-b (layer-wise rate decay 0.65, drop path 0.1, AugReg input statistics for SUP-IN1k), run
with the common mask: `ARM=sa VIEWPORT_MASK=<M_224.npy> scripts/run_sensitivity_protocol.sh` (and `ARM=sb`;
`S1_SELF=1` lets the s1 runs select their own rate), then `python scripts/sensitivity_protocol_analysis.py
--primary checkpoints/classification/cv_mask --arm sa=... --arm sb=... --out <dir>`.

**Learning rate of SSL-Colon-S4G-pub (deviation 18).** `scripts/run_ssl4gie_rcp_rate.sh` refits SSL-Colon-S4G-pub
at the rate of SSL-Colon-S4G s0 in the cells where the two differ; `scripts/ssl4gie_rcp_rate_analysis.py`
repeats H3-B2.

**Inherited learning rate of the s1 runs (`sensitivity_protocol.md`, "Inherited learning rate").**
`scripts/run_lr_candidate_check.sh` and `scripts/lr_candidate_check.py` evaluate the non-selected candidate rates
of the s0 runs; `scripts/run_rcp_s1self.sh` and `scripts/rcp_s1self_analysis.py` let the SSL4GIE-recipe s1 runs
select their own rate on the primary grid.

**Recipe versus corpus.** Not in either plan: `python scripts/recipe_corpus_test.py --cv <grid> --out <dir>
[--runs s0,s1,s2]` tests the recipe within each corpus for every pairing of runs, and the recipe and corpus
main effects and their interaction, on the primary grid or on the common-mask grid.

### Reviewer requests

- Near-duplicate check between pretraining corpora and evaluation sets: `scripts/dataset_overlap.py` (stages `hash`,
  `embed`, `match`, `verify`), then `scripts/overlap_inspection_set.py` and `scripts/overlap_sheet.py`.
- Figures and tables of Additional file 1 (fine-tuning loss and validation AUROC curves, ROC/PR curves, confusion
  matrices, per-split metrics, perturbation examples and occlusion failure cases), from stored outputs only:
  `scripts/supplementary_r1.py --out <dir>`.
- Inference cost (parameters, FLOPs, latency, throughput): `scripts/benchmark_inference.py --out <file.json>`.

### Technical notes (`docs/revision/`)

| File | Content |
|---|---|
| `sun_patient_overlap.md` | Recordings shared between SUN cases and the consequence for the splits. |
| `mae_runs.md` | Arguments, corpora, checkpoints and reproduction check of the MAE pretraining runs. |
| `sup_in1k_weights.md` | Source and conversion of the SUP-IN1k weights. |
| `exploratory_normpix.md` | Design of the exploratory norm-pix experiment. |
| `sensitivity_protocol.md` | Post hoc fine-tuning protocol sensitivity analysis (deviation 17) and the inherited learning-rate checks. |

## Submitted experiments

The submitted experiments use the single case-level SUN split `sun_full` and the training seeds 13, 29 and 47:

| Experiment | Config | Description |
|---|---|---|
| SUN Baseline | `config/exp/sun_baseline.yaml` | Full fine-tuning of SUP-ImNet and SSL-ImNet |
| SUN Domain-SSL | `config/exp/sun_domain_ssl.yaml` | Full fine-tuning of SSL-ImNet and SSL-Colon |
| SUN Robustness | `config/exp/sun_robustness.yaml` | Evaluation of the fine-tuned checkpoints under the perturbations of `data_packs/sun_test_perturbations/` (no training) |

```bash
bash scripts/run_sun_baseline.sh
bash scripts/run_sun_domain_ssl.sh
bash scripts/run_sun_robustness.sh
python scripts/sun_baseline_report.py   --runs-root results/reporting_inputs/sun_baseline   --manifest <file.json>
python scripts/sun_domain_ssl_report.py --runs-root results/reporting_inputs/sun_domain_ssl --manifest <file.json>
python scripts/sun_robustness_report.py --runs-root results/reporting_inputs/sun_robustness --output-json <file.json>
```

Thresholds are computed on the validation split (F1-optimal primary, Youden sensitivity) and frozen for the test
split and every perturbation. The current code evaluates the test split with the reloaded best validation-loss
weights; the submitted SUN Baseline and Domain-SSL test results used the last-epoch weights, so this code does not
reproduce them exactly.

## Command-line reference

Fine-tuning and evaluation share one entry point:

```bash
python -m colonoscopy_ssl_robustness.classification.train_classification \
    --exp-config exp/cv_finetune_r0_f0.yaml \
    --model-key ssl_colon_s0 \
    --roots data/roots.json \
    --seed 47 \
    --override augmentation=geo --override lr=0.0005 \
    --secondary-selection val_auroc \
    --output-dir checkpoints/classification/example
```

- `--override KEY=VALUE` overrides a config value; `--learning-rate`, `--batch-size`, `--epochs` and the
  `--early-stop-*` flags override individual settings.
- `--finetune-mode {full,none,head+1,head+2}` (or `protocol.finetune`) sets which encoder blocks are trained; all
  fine-tuning in the paper is `full`, and evaluation-only configs use `none` with `--parent-checkpoint`.
- `--skip-test-eval` trains without scoring the test split (learning-rate candidates).
- `--dataset-percent`, `--dataset-seed` and `--limit-{train,val,test}-batches` shrink a run for smoke tests
  (`config/exp/sun_baseline_smoke.yaml`).
- `--precision {amp,fp32}`, `--workers`, `--prefetch-factor`, `--[no-]pin-memory` and `--[no-]persistent-workers`
  control execution.

Each run writes its resolved configuration, the Git commit and the environment to its output directory, TensorBoard
logs to `tb/`, the best validation-loss checkpoint, validation thresholds, metrics JSON files and per-frame outputs
(`<stem>_test_outputs.csv`). `python -m colonoscopy_ssl_robustness.utils.reporting_inputs` collects them under
`results/reporting_inputs/`.

`scripts/run_exps.sh EXP_CONFIG_DIR [ROOTS_JSON] [OUT_BASE] [RESULTS_BASE]` runs every experiment config of a
directory. Please note that, when using MAE, code from the [MAE](https://github.com/facebookresearch/mae)
repository is used, which is released under a CC BY-NC 4.0 license; any results from such runs are therefore covered
by a CC BY-NC 4.0 license.

## License

This repository is released under the Apache 2.0 license as found in the [LICENSE](LICENSE) file. Please however note that when using MAE, code from the [MAE](https://github.com/facebookresearch/mae) repository is used, which is released under a CC BY-NC 4.0 license, and any results from such runs are therefore covered by a CC BY-NC 4.0 license.

## Acknowledgements

This work makes use of:
+ The [Hyperkvasir-unlabelled](https://datasets.simula.no/hyper-kvasir/) dataset.
+ The SUN colonoscopy video database and ImageNet-1k (ILSVRC-2012). The PolypGen dataset was used in an external test that the article does not report (deviation 16).
+ The [MAE](https://github.com/facebookresearch/mae) codebase. In addition to using this codebase for pretraining, as well as the weights provided, we also include the [MAE](https://github.com/facebookresearch/mae) repository in `src/colonoscopy_ssl_robustness/models/mae/`, with modifications made for version compatibility.
+ The [SSL4GIE](https://github.com/ESandML/SSL4GIE) code and HyperKvasir MAE encoder of Sanderson and Matuszewski (see Code origin).
