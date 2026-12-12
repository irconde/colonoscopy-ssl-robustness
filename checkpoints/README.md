# Checkpoints directory

Default location for encoder weights and for the outputs of fine-tuning and evaluation runs. Nothing in this
folder is versioned.

```
checkpoints/
├─ pretrained/vit_b/         # encoder weights; file names and SHA-256 in config/model/*.yaml
│  ├─ mae_hyperkvasir_s0.pth, mae_hyperkvasir_s1.pth, mae_imagenet99k_s0.pth, ...
│  ├─ mae_imagenet.pth, ssl4gie_hyperkvasir_mae.pth, sup_in1k_augreg.pth
│  └─ B_16-i21k-300ep-...-imagenet2012-...-res_224.npz
└─ classification/
   ├─ cv/                    # cross-validation grid (scripts/run_cv_grid.sh, run_phase3_eval.sh)
   │  └─ <regime>/r<r>/f<k>/<model>/
   │     ├─ lr<rate>/        # fine-tuning run(s); learning-rate candidates in geo
   │     ├─ selected_lr, selected_run, lr_source, DONE
   │     ├─ robustness/ robustness_valauroc/        # Phase 2 battery
   │     └─ phase3/ phase3_valauroc/ polypgen/      # Phase 3 evaluations
   ├─ cv_mask/               # geo grid fine-tuned with the common viewport mask (run_cv_mask.sh, run_cv_mask_s2.sh;
   │                         # deviations 19 and 20), same layout as cv/geo; <model>_self = s2 at its own rate
   ├─ cv_sensitivity/<arm>/  # fine-tuning protocol arms sa, sb, sa_s1self (run_sensitivity_protocol.sh, deviation 17)
   ├─ cv_ssl4gie_rcp_rate/   # SSL-Colon-S4G-pub at the rate of SSL-Colon-S4G s0 (run_ssl4gie_rcp_rate.sh, deviation 18)
   ├─ cv_lrcheck/            # non-selected candidate rates of the s0 runs (run_lr_candidate_check.sh)
   ├─ cv_rcp_s1self/         # SSL4GIE-recipe s1 runs at their own rate (run_rcp_s1self.sh)
   └─ sun_<experiment>_<model>_seed<seed>/          # submitted experiments (scripts/run_sun_*.sh)
```

A fine-tuning run with checkpoint stem `<stem>` (for example `SSLColon_SUNFull_s47`) writes `<stem>.pth` (best
validation-loss epoch), `<stem>_valauroc.pth` (best validation-AUROC epoch, with `--secondary-selection val_auroc`),
`<stem>_last.pth`, the matching `*.metrics.json` files (metrics, validation thresholds and provenance), per-frame
outputs (`<stem>_val_outputs.csv`, `<stem>_test_outputs.csv`), `config.yaml` and TensorBoard logs under `tb/`. Use
`--output-dir` to choose another location.
