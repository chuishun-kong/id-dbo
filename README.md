# ID-DBO

Code accompanying **Jacobian-Based Identifiability Diagnostics for Multispectral CDOM Retrieval in Optically Complex Inland Waters**.

This repository contains the code, configurations, frozen data splits, and structured experiment outputs supporting the manuscript. Saved results can be inspected without training. Recomputing analyses requires their input dependencies; trained weights and checkpoint arrays are not distributed in this repository.

The study combines fixed-reference Gordon-model Jacobian diagnostics with learned bio-optical retrieval experiments on GLORIA. The diagnostics are model-conditional and do not establish global uniqueness. The Sentinel-2 transfer analysis is descriptive: its in-situ records overlap development partitions, so it does not establish independent satellite generalization or superiority.

## Repository Contents

| Path | What it is |
| --- | --- |
| `src/` | Core implementation (below). |
| `src/physics/` | Differentiable Gordon-type forward model, optical properties, sensor operator. |
| `src/models/` | ID-DBO model, NLLS physics baseline, and empirical baselines. |
| `src/training/` | Identifiability regularization, losses, trainer. |
| `src/data/` | GLORIA loader, splitting, noise estimation. |
| `src/evaluation/` | Metrics and uncertainty. |
| `src/experiment_system/` | Runtime, runner registry, producers, derivations. |
| `experiment_manager.py` | CLI to list, run, and verify experiments. |
| `experiments/exp_*/config/config_*.yaml` | Executable contract for each experiment. |
| `experiments/exp_*/outputs/` | Tracked structured outputs: `results/latest/`, `intermediate/latest/`, `status.json`, and `run_manifest.json` for each experiment. |
| `tools/data_prep/` | Data-preparation scripts (GLORIA noise analysis, nested splits). |
| `tools/satellite/` | Satellite data acquisition and ACOLITE processing scripts. |
| `data/processed/gloria_v1/` | Processed GLORIA samples used by the in-situ experiments. |
| `splits/` | Lake-holdout and group-k-fold split indices. |
| `assets/` | Bio-optical look-up tables and Sentinel-2 spectral response functions. |
| `configs/` | Shared default and satellite workflow configurations. |
| `environment.yml` / `requirements.txt` | Pinned dependencies. |

**Not included** (by design): raw input data (use the DOIs below), manuscript sources, submission correspondence, internal working documents, trained weights, and checkpoint arrays. Shared plotting helpers and a satellite QC plot remain because experiment runners use plotting utilities. The manuscript-wide figure CLI and editable figure templates are not distributed.

## Data Availability

Raw input data are **not** bundled; obtain them from the original sources:

| Data | Source | DOI / Link |
| --- | --- | --- |
| GLORIA in-situ hyperspectral Rrs (v1.1) | PANGAEA | [10.1594/PANGAEA.948492](https://doi.org/10.1594/PANGAEA.948492) |
| Sentinel-2 L1C products | Copernicus Data Space | https://dataspace.copernicus.eu |
| Atmospheric correction | ACOLITE | https://github.com/acolite/acolite |

Place GLORIA under `data/raw/gloria/GLORIA_2022/` and ACOLITE outputs under `data/matchup/acolite_outputs/` (these paths are git-ignored). The scripts in `tools/data_prep/` and `tools/satellite/` automate download and ACOLITE processing; satellite workflows require Copernicus credentials and a local ACOLITE installation.

## Environment Setup

```bash
# Option A: conda (recommended, reproduces the paper environment)
conda env create -f environment.yml
conda activate id-dbo

# Option B: pip
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.11 with PyTorch 2.3 (CUDA 12.1 build if a GPU is available; CPU works for the diagnostic experiments).

## Quick Start (Run the Experiments)

```bash
# 1. List all registered experiments
python experiment_manager.py list

# 2. Inspect an experiment and its dependencies before running it
python experiment_manager.py show exp_05_e1_main_benchmark

# 3. After running the required pipelines, verify their contract / outputs
python experiment_manager.py verify exp_05_e1_main_benchmark

# 4. Run a group of experiments (may train models and require external data)
python experiment_manager.py run-group paper_main
```

### Reproduction prerequisites

- `verify` checks the full local experiment contract, including checkpoints. A fresh clone is expected to fail verification for experiments whose checkpoints have not been regenerated. Saved `status.json` and manifests describe the original runs, not a fresh-clone verification.
- Inspect `depends_on` and `input_contract` using `show`, then run prerequisite experiments first. The CLI does not automatically run all dependencies. In particular, exp_03 produces the reference states consumed by exp_04; exp_20 produces the all-QC states consumed by exp_24, exp_27, and exp_29.
- Exp_06 and exp_22 regenerate the ID-DBO and matched-MDN weights needed for the matched comparisons. Exp_30 also consumes saved model weights; inspecting its tracked summary does not require loading them, but regenerating it does.
- Exp_15–18 cover satellite acquisition and processing. Exp_23 and exp_25 also use satellite match-ups. Acquiring new scenes requires external credentials and ACOLITE; using tracked processed match-ups still requires the relevant trained models.
- Re-running training can be expensive and may differ numerically across environments. This release does not claim that every experiment has been rerun from a fresh installation.

## Experiment Groups

Release regression checks (runner imports, distributed input paths, and Jacobian coordinate identities):

```bash
python -m pytest -q
```

An independent forward-model check can be run with `python experiment_manager.py run exp_02_e0_forward_consistency`, followed by `python experiment_manager.py verify exp_02_e0_forward_consistency`. Running it updates that experiment's saved outputs; use a separate checkout if you want to preserve the distributed snapshot.

| Group | Experiments |
| --- | --- |
| `paper_main` | `exp_01` data prep · `exp_03` condition number · `exp_04` cosine compensation · `exp_05` main benchmark · `exp_06` identifiability ablation · `exp_07` synthetic mismatch · `exp_08` spectral closure · `exp_09` DoF reduction · `exp_10` conformal UQ · `exp_11` SAM diagnosis · `exp_19` auxiliary realism |
| `supplementary` | `exp_02` forward consistency · `exp_12` OWT K sensitivity · `exp_13` hyperparameter sensitivity · `exp_14` significance tests |
| `satellite` | `exp_15` catalog queue · `exp_16` GEE extraction · `exp_17` matchup QC · `exp_18` satellite inference |

Experiments `exp_20`–`exp_30` support the revised analyses (all-QC Jacobian diagnostics, masked-Chl anchor, matched MDN comparator, finite-perturbation compensation profile, satellite seed stability, residual analysis, spectral illustration, split-overlap audit, observed-target reaggregation, and current-model evidence). They are not part of a run group; list them with `python experiment_manager.py list`.

## Experiment Contract

Each experiment is defined by a YAML config (`experiments/exp_*/config/`) and follows a uniform structure:

```text
experiments/exp_xx_name/
├── config/config_exp_xx_name.yaml   # the executable contract
└── outputs/
    ├── results/latest/              # tracked contract outputs
    ├── intermediate/latest/         # tracked intermediate artifacts
    ├── manifests/latest/
    ├── logs/latest/
    ├── status.json                  # per-experiment run/verify status
    └── run_manifest.json            # environment, seeds, input digests
```

Every config defines: `experiment_id`, `title`, `paper_refs`, `depends_on`, `dataset`, `model`, `parameters`, `input_contract`, `output_contract`, `figure_specs`, and `verification_plan`. The runtime enforces `model.execution_mode: pipeline` with runners under `src.experiment_system.runners`. The `latest/` structured outputs and manifests are tracked in this repository, so the values reported in the paper can be checked without rerunning; a fresh run additionally writes dated output directories.

## Repository Layout

```text
id-dbo/
├── experiment_manager.py     # experiment CLI
├── src/                      # physics, models, training, data, evaluation, runtime
├── experiments/              # per-experiment configs + tracked structured outputs
├── data/processed/           # processed GLORIA samples (tracked)
├── splits/                   # cross-validation split indices (tracked)
├── assets/                   # LUTs + spectral response functions
├── configs/                  # shared configuration
├── tools/                    # data-prep + satellite helper scripts
├── environment.yml
└── requirements.txt
```

## License

This project is released under the MIT License — see `LICENSE`.

## Citation

If you use this code or data, please cite the accompanying paper (reference to be added upon publication).
