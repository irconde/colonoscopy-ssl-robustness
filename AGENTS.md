# colonoscopy-ssl-robustness Agent Notes

## Repository Purpose
This repository hosts the reference implementation for the paper *Benchmarking self-supervised pretraining for frame-level colonoscopy polyp detection under synthetic acquisition perturbations*. It covers MAE pretraining of ViT-B/16 encoders, fine-tuning and evaluation of frame-level polyp classifiers on SUN, perturbation (robustness) evaluation, and the statistical analyses of the revision.

## High-Level Layout
- `src/colonoscopy_ssl_robustness/`: Python package containing all runnable modules and entry points.
- `config/`: Layered YAML configuration files that define shared defaults, data packs, model checkpoints, and experiment manifests.
- `data_packs/`: Dataset manifests and CSV splits referenced by the training scripts.
- `checkpoints/`, `data/`, `outputs/`, `results/`: Git-ignored working directories seeded with README files describing expected content. Command-line tools resolve relative paths against these folders by default.
- `scripts/`: Launchers (`run_cv_grid.sh`, `run_phase3_eval.sh`, `run_recipe_experiment.sh`, `pretrain/launch_mae.sh`), pack and config generators, and the analysis scripts of the revision.
- `docs/revision/`: Analysis plans (`analysis_plan.md`, tag `analysis-plan-v1`; `phase3_plan.md`, tag `phase3-plan-v1`), the deviations log and technical notes. The plans are never edited; changes are appended to `deviations.md`.
- `tests/`: Automated tests for key components.
- `requirements.txt` (direct dependencies) and `requirements-revision.txt` (full lock): revision runtime, Python 3.8, PyTorch 2.4.1, CUDA 12.1. `requirements-submitted*.txt`: runtime of the originally submitted experiments (PyTorch 1.9.0), kept for reference.

## Source Tree Breakdown (`src/colonoscopy_ssl_robustness`)
- `classification/`: Fine-tuning and evaluation pipelines for classification experiments.
  - `train_classification.py`: Main entry point for supervised training. Accepts dataset manifests, model configs, and runtime flags.
  - `finetune.py`: Utilities for orchestrating fine-tuning runs.
  - `eval_classification.py`: Evaluation CLI supporting checkpointed models.
  - `eval_outputs.py`: Tools for exporting logits and metadata.
  - `metrics/`, `data/`: Helpers for metrics computation and dataset adapters.
- `models/`: Model-specific tooling, including MAE pretraining scripts under `mae/`.
- `configs/`: Programmatic helpers for loading layered YAML configs and resolving manifests.
- `polypdb/`: Utilities for working with dataset packs, corruption specifications, and metadata.
- `utils/`: Shared helpers (logging, distributed utilities, serialization, etc.).
- `_compat.py`: Compatibility shims and version guards.

## Configuration & Experiment Management
- YAML configs compose through `defaults` lists. Experiment manifests typically reside under `config/exp/` and reference shared base, data, and model files.
- Dataset packs live under `data_packs/<pack_name>/` and include manifests plus CSV splits.
- Each distributed pack is materialized once per configuration, and its manifest records the canonical generation seed that the configs expose when resolving data variants.
- The submitted experiments use the seed trio `[13, 29, 47]` of `config/base.yaml`. In the cross-validation grid, repetition r uses partition seed and training seed 47, 29 and 13 for r = 0, 1, 2; evaluation-only configs (`cv_robustness_*`, `cv_phase3_*`, `cv_polypgen`) load a fine-tuned checkpoint through `--parent-checkpoint`.
- Scripts assume relative paths resolve against `config/` or `data_packs/` unless absolute paths are provided.
- Downstream tooling expects held-out metrics to live under `test_*` keys. Treat any legacy packs that label the remainder split as `eval` as referring to the same test set when wiring configs or reports.

## Running Workflows
1. Install dependencies with `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121` and register the package in editable mode with `pip install --no-deps -e .`.
2. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before training when deterministic algorithms are enabled.
3. Launch experiments using the CLIs:
   - MAE pretraining: `scripts/pretrain/launch_mae.sh CORPUS_ROOT SEED OUT_DIR [GPU]`
   - Classification training: `python -m colonoscopy_ssl_robustness.classification.train_classification ...`
   - Evaluation of a fine-tuned checkpoint: the same entry point with an evaluation-only config and `--parent-checkpoint`.
4. The revision grids run through `scripts/run_cv_grid.sh` and `scripts/run_phase3_eval.sh`; `scripts/run_exps.sh` runs every experiment config of a directory. The post hoc analyses (deviations 17 to 20) use `scripts/run_cv_mask.sh`, `run_cv_mask_s2.sh`, `run_s2_pretrain.sh`, `run_sensitivity_protocol.sh`, `run_ssl4gie_rcp_rate.sh`, `run_lr_candidate_check.sh` and `run_rcp_s1self.sh`; the README lists them with their analysis scripts.
5. Never commit results (reports, CSV tables, figures): they are kept outside this public repository. Analysis scripts write to git-ignored folders.

## Contribution Notes
- Follow existing module structure when adding new training or evaluation scripts (place classification-centric utilities under `src/colonoscopy_ssl_robustness/classification/`, MAE pretraining logic under `src/colonoscopy_ssl_robustness/models/mae/`, etc.).
- Keep new dataset descriptors in `config/data/` and register their CSVs under `data_packs/`.
- Update this file if the repository structure or workflows change significantly.
