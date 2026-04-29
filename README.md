Official code repository for the paper entitled "Learning Robust Colonoscopy Representations via Domain-Specific Self-Supervised Pretraining"

Repository authors:
- Vincent Yip, PhD student at the Department of Computer Science at University of Arkansas at Little Rock ([vxyip@ualr.edu](mailto:vxyip@ualr.edu))
- Florentino Fdez-Riverola, full professor at the Department of Computer Science at University of Vigo ([riverola@uvigo.gal](mailto:riverola@uvigo.gal))
- Ivan Rodriguez-Conde, associate professor at the Department of Computer Science at University of Vigo ([ivarodriguez@uvigo.gal](mailto:ivarodriguez@uvigo.gal))

This work is based on the study: "A Study on Self-Supervised Pretraining for Vision Problems in Gastrointestinal Endoscopy"

Original authors: [Edward Sanderson](https://scholar.google.com/citations?user=ea4c7r0AAAAJ&hl=en&oi=ao) and [Bogdan J. Matuszewski](https://scholar.google.co.uk/citations?user=QlUO_oAAAAAJ&hl=en)

Links to the original paper:
+ [IEEE Access (open access)](https://ieeexplore.ieee.org/document/10478725)
+ [arXiv](https://arxiv.org/abs/2401.06278)

## Installation

The project ships a fully pinned runtime in `requirements.txt` / `requirements-pip.txt`.
To reproduce the curated environment:

1. Create and activate a fresh virtual environment (for example, `python -m venv .venv && source .venv/bin/activate`).
2. Install the locked dependencies, e.g. `pip install -r requirements.txt` (or `requirements-pip.txt` when building the
   extended tooling stack).
3. Register the package in editable mode without letting pip resolve alternatives:

   ```bash
   pip install --no-deps -e .
   ```

   ```bash
   export CUBLAS_WORKSPACE_CONFIG=:4096:8
   ```

   Configure CuBLAS determinism before launching training to avoid runtime errors when `torch.use_deterministic_algorithms(True)` is active.

Using `--no-deps` prevents pip from overwriting the pinned versions with newer releases while still exposing the
`colonoscopy_ssl_robustness` CLI entry points.

## New functionality

We include helper scripts that automate common workflows introduced in the
paper:

- `colonoscopy_ssl_robustness/models/mae/run_hyperkvasir_pretraining.py` – wraps MAE pretraining on the
  Hyperkvasir-unlabelled dataset with the settings used in the paper. The
  script exposes `--batch-size`, `--epochs`, `--extra-args`, `--auto-resume`,
  `--save-freq-epochs` and `--save-freq-mins` so you can tweak the training run
  or forward additional options to `main_pretrain.py`.
- `colonoscopy_ssl_robustness/classification/run_all_pretrainings.py` – sequentially fine-tunes ViT-B/16
  under all three pretraining schemes (SUP-imnet, SSL-imnet and SSL-colon).
  Customise the architecture and batch size with `--arch` and `--batch-size`,
  and pass further arguments to `train_classification.py` via `--extra-args`.
- `scripts/run_exps.sh` – iterates over manifest-defined classification experiments,
  verifying referenced files and launching each run with a shared roots mapping.

### Script improvements

Recent updates enhance reproducibility and robustness across training and
finetuning:

- Runs now accept a `--seed` flag and dump their full configuration (including
  the Git commit) to `config.yaml` in the output directory.
- TensorBoard logs are written to `tb/` under the chosen `--output-dir`.
- Checkpoints are consistently stored and a `last.pth` symlink tracks the most
  recent save.
- Mixed precision can be toggled via `--precision {amp, fp32}`.
- Data loading behaviour is configurable with `--workers`, `--prefetch-factor`,
  `--pin-memory` and `--persistent-workers`.
- MAE pretraining exposes `--accum_iter` for gradient accumulation and can
  automatically resume, save checkpoints on a time or epoch basis, retain only
  recent checkpoints and handle termination signals gracefully.
- Dataset splits can be provided via CSV manifests (`--train-csv`, `--val-csv`,
  `--test-csv`) or a consolidated `--manifest` file together with a `--roots`
  mapping. The training script snapshots these inputs and environment details
  for reproducibility.
- Class imbalance can be addressed with `--class-weights` to override automatic
  weighting.
- Evaluation reports mean AUROC in addition to the existing metrics, and
  `colonoscopy_ssl_robustness/classification/eval_outputs.py` offers a utility to persist logits and
  metadata for later analysis.

### Configuration layout

Configuration assets are organised into two top-level directories that live
next to the source tree.  The `config/` directory contains layered YAML
files that capture shared defaults and experiment-specific overrides, while
`data_packs/` stores the dataset manifests and CSV splits referenced by those
configs.  A typical layout looks like:

```
config/
├─ base.yaml                  # global defaults (optimizer, scheduler, seed, …)
├─ data/                      # dataset pack descriptors
│  ├─ sun_full.yaml
│  ├─ sun_test_perturbations.yaml
│  └─ …
├─ model/                     # backbone definitions (checkpoints, freezing policy)
│  ├─ sup_imnet.yaml
│  ├─ ssl_imnet.yaml
│  └─ ssl_colon.yaml
└─ exp/                       # experiment manifests (include base + data + models)
   ├─ sun_baseline.yaml
   ├─ sun_domain_ssl.yaml
   └─ sun_robustness.yaml

data_packs/
└─ <pack_name>/manifest.yaml, *.csv, …
```

Layered configs use a `defaults:` list to compose these files; the training
scripts resolve everything automatically when pointed at an experiment manifest.

In addition, the repository seeds git-ignored directories that act as default
targets for local assets:

```
data/
checkpoints/
outputs/
results/
```

Each ships with a short README describing the expected sub-structure. Command
line interfaces default to these folders for datasets, pretrained weights, logs and
evaluation exports while still letting you override the destinations.

Command-line interfaces resolve relative paths against these directories by
default.  For example, providing `--manifest classification/hyperkvasir.yaml` to
`train_classification.py` looks for the file at `config/classification/
hyperkvasir.yaml`.  Likewise, passing `--train-csv hyperkvasir/train.csv`
expects the file under `data_packs/hyperkvasir/train.csv`.  The `polypdb`
utilities follow the same convention for corruption specifications and dataset
packs.  Absolute paths are still honoured, so you can store packs elsewhere if
desired.

The following sections describe how to invoke these utilities.

## Usage

### Pretraining

Follow the guidance in this section for obtaining the weights for pretrained models.

+ For encoders pretrained in a supervised manner with ImageNet-1k, the weights provided with the [timm](https://timm.fast.ai/) library (ViT-B) are automatically used by our code and no manual steps are required.
+ For encoders pretrained in a self-supervised manner with ImageNet-1k, using [MAE](https://github.com/facebookresearch/mae), the weights provided with the codebase should be used.
+ For encoders pretrained in a self-supervised manner with
  [Hyperkvasir-unlabelled](https://datasets.simula.no/hyper-kvasir/), using
  [MAE](https://github.com/facebookresearch/mae), use the helper script
  `colonoscopy_ssl_robustness/models/mae/run_hyperkvasir_pretraining.py` to generate the checkpoint. You can
  override the default `--batch-size` and `--epochs` values and pass additional
  options to `main_pretrain.py` via `--extra-args`. By default the script writes
  checkpoints to `checkpoints/mae/hyperkvasir_pretrain/` and TensorBoard logs to
  `outputs/mae/hyperkvasir_pretrain/`, but both can be customised. Example:

```bash
python -m colonoscopy_ssl_robustness.models.mae.run_hyperkvasir_pretraining \
    --data-root /path/to/hyperkvasir-unlabelled \
    --output-dir checkpoints/mae/hyperkvasir_pretrain \
    --log-dir outputs/mae/hyperkvasir_pretrain \
    --batch-size 64 --epochs 400
```

### Finetuning

The finetuning scripts currently support frame-level classification. Pretrained weights produced by our experiments are available [here](https://drive.google.com/drive/folders/151BWqsjTV4PuGFxS20L0TpmUQ4DhhpU4?usp=sharing) (released under a CC BY-NC-SA 4.0 license). Place the desired checkpoint in `checkpoints/classification/<exp_seed>/` if you wish to evaluate or make predictions with an already finetuned model.  Non-downloadable ViT-B MAE backbones (ImageNet and Hyperkvasir) should be stored under `checkpoints/pretrained/vit_b/` so the model configs can reference them directly.

Prior to running finetuning, download the required data and change directory:

+ For classification, download [Hyperkvasir-unlabelled](https://datasets.simula.no/hyper-kvasir/) and ensure the dataset follows the expected directory layout (`labeled-images/<split>/<class>/*.jpg`).

Datasets can also be described via CSV manifests rather than directory structures; see [Experiment definition with manifests](#experiment-definition-with-manifests) for details.

We recommend launching runs via experiment manifests, which resolve datasets,
models and hyperparameters from the layered config stack:

```
python -m colonoscopy_ssl_robustness.classification.train_classification \
    --exp-config exp/sun_baseline.yaml \
    --model-key sup_imnet \
    --roots data/roots.json \
    --output-dir checkpoints/classification/sun_baseline_seed42 \
    --seed 42
```

For quick smoke tests, `config/exp/sun_baseline_smoke.yaml` layers the standard
experiment with a 10 % data budget, shrinking the run to a handful of batches
per split by default. The CLI exposes matching knobs: `--dataset-percent` and
`--dataset-seed` pick a subset of the full SUN pack, while
`--limit-train-batches`, `--limit-val-batches` and `--limit-test-batches` cap
the number of batches per epoch. A fully constrained invocation therefore looks
like:

```
python -m colonoscopy_ssl_robustness.classification.train_classification \
    --exp-config exp/sun_baseline_smoke.yaml \
    --model-key sup_imnet \
    --dataset-percent 10 \
    --dataset-seed 29 \
    --limit-train-batches 2 \
    --limit-val-batches 1 \
    --limit-test-batches 2 \
    --output-dir checkpoints/classification/sun_baseline_smoke_demo
```

Choose a different `--model-key` to fine-tune the MAE variants defined in
`config/model/*.yaml`.  You can still override individual knobs on the command
line (for example `--batch-size` or `--lr`) and they will overwrite values from
the manifest.

If you prefer a fully manual invocation, you can supply the dataset packs and
model settings explicitly:

```
python -m colonoscopy_ssl_robustness.classification.train_classification \
    --architecture vit_b \
    --pretraining Hyperkvasir \
    --ss-framework mae \
    --checkpoint checkpoints/pretrained/vit_b/mae_hyperkvasir.pth \
    --dataset sun_full \
    --train-pack sun_full \
    --val-pack sun_full \
    --test-pack sun_full \
    --roots data/roots.json \
    --batch-size 32 \
    --scheduler cosine \
    --warmup-epochs 5
```

The degree of encoder fine-tuning can be controlled with the
`protocol.finetune` key inside the experiment manifest (or the corresponding
command-line overrides):

* `full` (default) trains the entire encoder.
* `none` trains only the classification head, keeping the encoder frozen as in
  prior releases.
* `head+1` unfreezes the classifier head together with the final transformer
  block, offering a light-touch adaptation.
* `head+2` updates the head together with the final two transformer blocks for a
  slightly broader adaptation regime.

### Experiments

The paper's experiments map to manifests in `config/exp/`.  Launch them with
`--exp-config` and pick a backbone via `--model-key` (`sup_imnet`, `ssl_imnet`,
`ssl_colon`).  Outputs default to
`checkpoints/classification/<exp>_seed<seed>/`.

#### Reproducing the full study: training → reporting → manifests

1. **Environment & data.** Create a fresh virtualenv, install the pinned
  dependencies (`pip install -r requirements.txt && pip install --no-deps -e .`),
  and export `CUBLAS_WORKSPACE_CONFIG=:4096:8`.  Populate
  `data/roots.json` with absolute paths to the SUN dataset.  The helper
  `scripts/check_paths.py` validates that each pack resolves correctly.
2. **Run the training/evaluation manifests.** Each experiment has a thin shell
  wrapper that iterates over the seed trio `[13, 29, 47]` and writes metrics to
  `results/<exp>/` (plus checkpoints/logs under `outputs/`).

  ```bash
  bash scripts/run_sun_baseline.sh
  bash scripts/run_sun_domain_ssl.sh
  bash scripts/run_sun_robustness.sh
  ```

  These scripts call `python -m colonoscopy_ssl_robustness.classification.train_classification` with
  the layered configs in `config/exp/`, ensuring dataset packs, model weights
  and hyperparameters match the paper.
3. **Aggregate + guardrail reports.** After each run completes, execute the
  corresponding analysis CLI to bootstrap metrics, enforce provenance checks
  and write the manifest JSON.

  ```bash
  python scripts/sun_baseline_report.py  --runs-root results/sun_baseline  --manifest results/sun_baseline/manifest.json
  python scripts/sun_domain_ssl_report.py --runs-root results/sun_domain_ssl --manifest results/sun_domain_ssl/manifest.json
  python scripts/sun_robustness_report.py --runs-root results/sun_robustness --manifest results/sun_robustness/manifest.json \
     --output-json results/sun_robustness/summary.json --output-dir results/sun_robustness/tables
  ```

  Each reporter emits Markdown/CSV summaries, records bootstrap settings, and
  captures threshold provenance (`source_split`, `source_checkpoint`, etc.) so
  downstream consumers can rely on a single manifest per experiment.
4. **Optional aggregation.** To mirror the tables in the manuscript, combine the
  manifest outputs using `python scripts/aggregate_metrics.py --results-root results`.

With the manifests and reports in place, the `results/` directory contains
seed-by-seed JSON metrics, summary tables, and provenance records ready for
archival or publication.

#### Seed protocol

- Unless explicitly noted, every training run repeats across the seed trio
  `[13, 29, 47]` (set in `config/base.yaml`).
- Evaluation-only manifests do not retrain models; instead they load the three
  checkpoints emitted by the paired training experiment(s).

| Experiment | Config | Description | Seed usage | Finetune mode |
|-----------:|:-------|:------------|:-----------|:--------------|
| SUN Baseline | `config/exp/sun_baseline.yaml` | Full SUN fine-tuning: SUP-ImNet vs SSL-ImNet | Train and evaluate seeds 13/29/47 | `full` |
| SUN Domain-SSL | `config/exp/sun_domain_ssl.yaml` | Full encoder fine-tune: SSL-ImNet vs SSL-Colon on SUN | Train and evaluate seeds 13/29/47 | `full` |
| SUN Robustness | `config/exp/sun_robustness.yaml` | Zero-shot SUN robustness under image perturbations (encoder frozen) | Evaluate sun_baseline/sun_domain_ssl checkpoints at seeds 13/29/47 | `none` |

The SUN Robustness experiment applies the canonical thresholds derived from the SUN validation fold and evaluates each model against a set of image perturbations defined in `data_packs/sun_test_perturbations/`. Results are stratified per perturbation tag and aggregated across the three seeds.

During the final evaluation pass, we freeze the Youden-derived τ and report recall, precision, F1, balanced accuracy, MCC, AUROC, AUPRC and the full confusion matrix (TP/FP/TN/FN) alongside prevalence. Per-frame outputs (frame ID, probability, label, origin, sequence ID, prediction) are written next to the checkpoint stem as `<stem>_test_outputs.csv` to support later analysis.
Exp‑1 runs additionally dump 200-point ROC and precision–recall grids to `<stem>_test_roc_curve.csv` and `<stem>_test_pr_curve.csv`, enabling sweep plots without recomputing logits.

#### Experiment definition with manifests

1. **Prepare split CSVs** inside a folder such as
   `data_packs/hyperkvasir/pathology/` containing at least `frame_path` and
   `label` columns for `train`, `val` and `test`.
2. **Create a manifest** (for example `data_packs/hyperkvasir/pathology/manifest.yaml`)
   that references those CSVs and optionally records SHA256 hashes and root
   identifiers:

   ```yaml
   train:
     csv: train.csv
   val:
     csv: val.csv
   test:
     csv: test.csv
   roots:
     data_root: /data/hyperkvasir
   ```
3. **Provide a roots mapping** (e.g. `data/roots.json`) so identifiers resolve
   to absolute paths. A template is provided at `data/roots.example.json`:

   ```json
   {
     "data_root": "/absolute/path/to/images"
   }
   ```
4. **Verify paths** with `scripts/check_paths.py`:

   ```bash
   python scripts/check_paths.py train.csv data/roots.json
   ```
5. **Launch training** with the manifest and roots mapping.  Paths that are not
   absolute are resolved against `config/` and `data_packs/` automatically:

   ```bash
   python -m colonoscopy_ssl_robustness.classification.train_classification \
       --manifest classification/exp.yaml \
       --roots data/roots.json \
       --output-dir checkpoints/classification/sun_baseline
   ```

   To execute a batch of manifests use:

   ```bash
   scripts/run_exps.sh MANIFEST_DIR data/roots.json checkpoints/classification
   ```

   The training script snapshots the manifest files, roots mapping and
   environment details inside the chosen output directory for reproducibility.
   Omitting the optional arguments uses the default `data/roots.json` mapping
   and writes outputs under `checkpoints/classification/`.
   When `MANIFEST_DIR` or `roots.json` are provided as relative paths they are
   interpreted with respect to `config/`.

For all finetuning runs, the following optional arguments are also available:
+ `--frozen` - to freeze the pretrained encoder and only train the decoder. We did not use this in our experiments.
+ `--epochs [epochs]` - to set the number of epochs as desired (replace `[epochs]`). We did not use this in our experiments.
+ `--learning-rate-scheduler` - to use a learning rate scheduler that halves the learning rate when the performance on the validation set does not improve for 10 epochs. We did use this in our experiments.
+ `--class-weights w1,w2,...` - comma-separated list of weights to override the automatically computed class weights.

Please also note that, when using MAE, code from the [MAE](https://github.com/facebookresearch/mae) repository is used, which is released under a CC BY-NC 4.0 license. Any results from such runs are therefore covered by a CC BY-NC 4.0 license.

### Evaluation

Ensure that the weights for the desired model are located in `checkpoints/` relative to your working directory (or pass `--checkpoint-dir` to override). This will have been done automatically if finetuning was run. Additionally, download the required data and change directory accordingly.

For evaluating classification models pretrained in a self-supervised manner, run the following:
```
python -m colonoscopy_ssl_robustness.classification.eval_classification \
    --architecture [architecture] \
    --pretraining [pretraining] \
    --ss-framework [ss-framework] \
    --dataset [dataset] \
    --data-root [data-root]
```
For evaluating classification models pretrained in a supervised manner, or not pretrained at all, omit the `--ss-framework` argument:
```
python -m colonoscopy_ssl_robustness.classification.eval_classification \
    --architecture [architecture] \
    --pretraining [pretraining] \
    --dataset [dataset] \
    --data-root [data-root]
```

* Replace `[architecture]` with name of encoder architecture (`vit_b`).
* Replace `[pretraining]` with general pretraining methodology (`Hyperkvasir`, `ImageNet_self`, `ImageNet_class`, or `random`).
* For models pretrained in a self-supervised manner, replace `[ss-framework]` with pretraining algorithm `mae`.
* Replace `[dataset]` with name of dataset (e.g., `Hyperkvasir_anatomical` or `Hyperkvasir_pathological`).
* Replace `[data-root]` with path to the chosen dataset.

All downstream tooling standardises on the `test_*` metric blocks for the held-out split. New runs should always export their primary and sensitivity metrics under the `test_*` keys so reports and aggregators stay consistent.

In addition to printing the results (mean F1, precision, recall, AUROC and accuracy) the evaluation script also writes them to `eval_results.txt`. For further analysis, `colonoscopy_ssl_robustness/classification/eval_outputs.py` provides a `write_outputs` helper to persist logits and metadata.

### Prediction

Prediction utilities are not implemented for classification models.

## License

This repository is released under the Apache 2.0 license as found in the [LICENSE](LICENSE) file. Please however note that when using MAE, code from the [MAE](https://github.com/facebookresearch/mae) repository is used, which is released under a CC BY-NC 4.0 license, and any results from such runs are therefore covered by a CC BY-NC 4.0 license.

## Citation

If you use this work, please consider citing us:
```bibtex
@article{sanderson2024study,
  title={A Study on Self-Supervised Pretraining for Vision Problems in Gastrointestinal Endoscopy},
  author={Sanderson, Edward and Matuszewski, Bogdan J.},
  journal={IEEE Access},
  year={2024},
  volume={12},
  number={},
  pages={46181-46201},
  doi={10.1109/ACCESS.2024.3381517}
}
```

## Commercial use

We allow commercial use of this work, as permitted by the [LICENSE](LICENSE). However, where possible, please inform us of this use for the facilitation of our impact case studies.

## Acknowledgements

This work makes use of:
+ The [Hyperkvasir-unlabelled](https://datasets.simula.no/hyper-kvasir/) dataset.
+ The [MAE](https://github.com/facebookresearch/mae) codebase. In addition to using this codebase for pretraining, as well as the weights provided, we also include the [MAE](https://github.com/facebookresearch/mae) repository in `colonoscopy_ssl_robustness/models/mae/`, with modifications made for version compatibility.
