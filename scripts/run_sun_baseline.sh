#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EXP_CONFIG=${EXP_CONFIG:-exp/sun_baseline.yaml}
ROOTS=${ROOTS:-data/roots.json}
OUTPUT_ROOT=${OUTPUT_ROOT:-checkpoints/classification}
REPORTING_INPUTS_ROOT=${REPORTING_INPUTS_ROOT:-results/reporting_inputs}
DEFAULT_SEEDS=$("${SCRIPT_DIR}/print_config_seeds.py" "${EXP_CONFIG}")
DEFAULT_MODELS=$("${SCRIPT_DIR}/print_config_models.py" "${EXP_CONFIG}")
SEEDS=${SEEDS:-${DEFAULT_SEEDS}}
# Override MODELS in the environment to adjust the selection; defaults track the config.
MODELS=${MODELS:-${DEFAULT_MODELS}}

python - <<'PY'
try:
    import torch
except ModuleNotFoundError:
    print("PyTorch not installed; skipping CUDA availability check.")
else:
    try:
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            try:
                names = [torch.cuda.get_device_name(i) for i in range(count)]
                devices = ", ".join(names)
            except RuntimeError:
                devices = "unknown CUDA device(s)"
            print(f"Detected {count} CUDA device(s): {devices}")
        else:
            print("No CUDA devices detected; training will run on CPU.")
    except RuntimeError as err:
        print(f"CUDA initialization failed ({err}); training will run on CPU.")
PY

for seed in ${SEEDS}; do
  for model in ${MODELS}; do
    out_dir="${OUTPUT_ROOT}/sun_baseline_${model}_seed${seed}"
    python -m colonoscopy_ssl_robustness.classification.train_classification \
      --exp-config "${EXP_CONFIG}" \
      --model-key "${model}" \
      --seed "${seed}" \
      --roots "${ROOTS}" \
      --output-dir "${out_dir}" "${@}"
    python -m colonoscopy_ssl_robustness.utils.reporting_inputs \
      --run-dir "${out_dir}" \
      --exp-config "${EXP_CONFIG}" \
      --reporting-root "${REPORTING_INPUTS_ROOT}"
  done
done
