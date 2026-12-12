# Results directory

Default destination of reporting inputs and analysis outputs. Nothing in this folder is versioned, and results
(reports, CSV tables, figures) are not committed anywhere in this public repository.

```
results/
├─ reporting_inputs/   # metrics and per-frame outputs collected by colonoscopy_ssl_robustness.utils.reporting_inputs
│  └─ cv/<regime>/{finetune,robustness,robustness_valauroc}/...
└─ cv_analysis/        # primary_analysis.py, pool_cv_outputs.py, secondary_outputs.py, probe_frozen.py,
                       # exploratory_normpix.py
```

The post hoc scripts (`viewport_black_measure.py`, `viewport_black_analysis.py`, `build_viewport_mask.py`,
`eval_viewport_mask.py`, `summarize_viewport_mask.py`, `mask_grid_analysis.py`, `recipe_corpus_test.py`,
`sensitivity_protocol_analysis.py`, `lr_candidate_check.py`, `rcp_s1self_analysis.py`) take an output folder
argument; folders under `results/` keep their outputs out of version control.

`scripts/phase3_analysis.py`, `scripts/recipe_analysis.py` and the figures of `scripts/secondary_outputs.py` write by
default to `docs/revision/phase3/` and `docs/revision/figures/`, which are git-ignored. Every analysis script accepts
an output option to write elsewhere.
