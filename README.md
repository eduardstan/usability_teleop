# Usability Teleoperation

Last updated: 2026-06-15

This repository contains the reproducible analysis pipeline for a paper on whether IMU-based teleoperation kinematics encode subjective user-experience signals. The code builds the tables and figures used in the submitted manuscript from the raw dataset files, with deterministic configuration, run metadata, and publication-style visualizations.

The submitted manuscript uses the core paper-artifact pipeline. The ablation pipeline is implemented and documented as optional reviewer-response work, but it was not part of the submitted experimental package.

## Repository Layout

```text
configs/                  Experiment and model-grid configuration
data/raw/                 Required raw dataset files
outputs/tables/           Regenerated CSV tables
outputs/figures/          Regenerated figures
outputs/runs/             Run manifests, timing, and build reports
src/usability_teleop/     Python package and CLI implementation
tests/                    Unit and workflow tests
```

Important documents:

- `DATA_CONTRACTS.md`: raw input file contracts.
- `EXPERIMENTS.md`: exact runbook for reproducing submitted-paper artifacts.
- `AGENTS.md`: bootstrap notes for future contributors/agents.
- `DEV_HISTORY.md`: concise history of repository evolution.

## Installation

Python baseline: `3.12.x`.

Use `venv`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
python -m pip install -e .[dev]
```

Or use conda:

```bash
conda env create -f environment.yml
conda activate usability_teleop_clean
python -m pip install -e .
python -m pip install -e .[dev]
```

Sanity checks:

```bash
usability-teleop doctor
pytest -q
```

## Data

The pipeline expects these files under `data/raw/`:

- `raw_features_full.csv`
- `labels_full.csv`
- `User_risposte.xlsx`
- `tempi_media.csv`

Validate the local dataset before running experiments:

```bash
usability-teleop validate-data --source-dir data/raw --copy-to-raw
```

See `DATA_CONTRACTS.md` for structural and alignment constraints.

## Reproduce the Submitted Paper Artifacts

The one-command submitted-paper run is:

```bash
usability-teleop build-paper-artifacts \
  --data-dir data/raw \
  --tables-dir outputs/tables \
  --figures-dir outputs/figures \
  --runs-dir outputs/runs \
  --models-config configs/models_full.yaml \
  --n-permutations 1000 \
  --nested-permutation \
  --num-workers 20 \
  --seed 42
```

Notes:

- `configs/models_full.yaml` is the submitted-paper model profile.
- `configs/models_fast.yaml` is for smoke tests only.
- If `--max-models` and `--max-feature-sets` are omitted, all configured models and all generated feature sets are used.
- `--nested-permutation` recomputes the LOSO/tuning procedure under each label permutation and is the submitted-paper validation mode.
- `--num-workers` can be adjusted to local hardware. More workers are not always faster for small data because process overhead and model-level parallelism can dominate.

Regenerated artifacts are written to `outputs/`. Local cluster-downloaded snapshots such as `outputs_cluster_snapshot/` are ignored and are not part of the release.

## Main CLI Commands

- `doctor`: check project layout and runtime dependencies.
- `validate-data`: validate raw data files.
- `run-estimation`: run LOSO regression and classification estimation.
- `run-stat-validation`: run correlations, nested permutation tests, inference tables, and global-vs-target comparisons.
- `fit-final-models`: refit selected final models on full data.
- `run-final-explainability`: build SHAP tables and figures from final models.
- `build-figures`: rebuild figures from existing CSV tables only.
- `build-claim-artifacts`: build claim-support tables and figures from existing estimation/stat tables.
- `build-paper-artifacts`: run the full submitted-paper pipeline.

Reviewer-contingency ablation commands:

- `run-ablation`
- `build-ablation-figures`
- `build-ablation-artifacts`

These ablation commands are available but are not required to reproduce the submitted paper.

## Expected Core Tables

`build-paper-artifacts` writes these CSV files under `outputs/tables/`:

- `questionnaire_responses.csv`
- `correlation_results.csv`
- `estimation_regression.csv`
- `estimation_classification.csv`
- `estimation_best_configs.csv`
- `permutation_regression_results.csv`
- `permutation_classification_results.csv`
- `inference_regression.csv`
- `inference_classification.csv`
- `regression_best_global_vs_target_specific.csv`
- `classification_best_global_vs_target_specific.csv`
- `claim_target_model_agreement_regression.csv`
- `claim_target_model_agreement_classification.csv`
- `claim_feature_set_impact_summary.csv`
- `claim_target_predictability_profile.csv`
- `final_models.csv`
- `final_explainability_shap.csv`

## Expected Core Figures

`build-paper-artifacts` writes these figures under `outputs/figures/`:

- `figure_questionnaire_boxplots.png`
- `figure_questionnaire_intermetric_correlation.png`
- `figure_correlation_heatmap_pearson.png`
- `figure_correlation_heatmap_spearman.png`
- `figure_regression_overview.png`
- `figure_classification_overview.png`
- `figure_regression_global_vs_target_specific.png`
- `figure_classification_global_vs_target_specific.png`
- `figure_permutation_pvalues.png`
- `figure_inference_regression_ci.png`
- `figure_inference_classification_ci.png`
- `figure_claim_target_agreement_regression.png`
- `figure_claim_target_agreement_classification.png`
- `figure_claim_feature_set_impact.png`
- `figure_final_shap_regression_<target>_<feature-set>.png`
- `figure_final_shap_classification_<target>_<feature-set>.png`

## Run Metadata

Every stage command writes metadata under `outputs/runs/`:

- `run_manifest_<command>_<timestamp>.json`: immutable history record.
- `run_manifest_<command>_latest.json`: latest-run pointer.
- `build_figures_report.json`: figure build report.

Manifests include command arguments, start/end UTC timestamps, elapsed seconds, git commit hash, output paths, status, and error details when relevant.

## Optional Ablation Path

The ablation pipeline evaluates fold-safe feature-selection sensitivity over `--top-k-per-axis` values. It is implemented for reviewer follow-up:

```bash
usability-teleop build-ablation-artifacts \
  --data-dir data/raw \
  --tables-dir outputs/tables \
  --figures-dir outputs/figures \
  --runs-dir outputs/runs \
  --models-config configs/models_full.yaml \
  --num-workers 20 \
  --top-k-per-axis 1,2,4,8 \
  --seed 42
```

Ablation does not expose `--n-permutations`; its scope is feature-selection sensitivity, while permutation inference belongs to `run-stat-validation` and `build-paper-artifacts`.

## Development

Useful checks:

```bash
pytest -q
ruff check src tests
python -m compileall -q src/usability_teleop
```

Keep generated outputs reproducible through CLI commands and configuration files. Production logic belongs under `src/`, tests under `tests/`, and plotting style under `src/usability_teleop/viz/theme.py`.
