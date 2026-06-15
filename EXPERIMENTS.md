# Experiments Runbook

Last updated: 2026-06-15

This document describes how to reproduce the submitted-paper artifacts for the teleoperation usability analysis. The submitted paper uses the core paper-artifact pipeline: estimation, statistical validation, final model refit, SHAP explainability, claim-support tables, and figures.

The feature-selection ablation pipeline exists for reviewer follow-up, but it was not part of the submitted manuscript results.

## Preconditions

Run commands from the repository root. Required raw files must be present under `data/raw/` according to `DATA_CONTRACTS.md`:

- `raw_features_full.csv`
- `labels_full.csv`
- `User_risposte.xlsx`
- `tempi_media.csv`

Install either with `venv`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
python -m pip install -e .[dev]
```

Or with conda:

```bash
conda env create -f environment.yml
conda activate usability_teleop_clean
python -m pip install -e .
python -m pip install -e .[dev]
```

Validate the environment and data:

```bash
usability-teleop doctor
usability-teleop validate-data --source-dir data/raw --copy-to-raw
pytest -q
```

## Configuration Profiles

- `configs/models_full.yaml`: submitted-paper model grid.
- `configs/models_fast.yaml`: smoke-test grid.
- `configs/experiment.yaml`: CV, permutation, inference, and SHAP defaults.

Default behavior:

- Omitting `--models-config` resolves to `configs/models_full.yaml`.
- Omitting `--max-models` evaluates all models in the selected config.
- Omitting `--max-feature-sets` evaluates all generated feature sets.
- Omitting `--max-targets` uses `configs/experiment.yaml` (`shap.max_targets_default: 10`).

## Quick Smoke Test

Use this before launching a full run on a new machine:

```bash
PROFILE=configs/models_fast.yaml
SEED=42

usability-teleop build-paper-artifacts \
  --data-dir data/raw \
  --tables-dir outputs/tables \
  --figures-dir outputs/figures \
  --runs-dir outputs/runs \
  --models-config "$PROFILE" \
  --max-models 2 \
  --max-feature-sets 2 \
  --n-permutations 20 \
  --nested-permutation \
  --num-workers 2 \
  --seed "$SEED"
```

This validates the full command path quickly. Do not use smoke-test outputs for paper reporting.

## Submitted-Paper Run

The submitted analysis was produced with the full model profile, 1000 nested permutations, seed 42, and all targets for SHAP.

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

`--num-workers` may be changed for local hardware. For this small dataset, very high worker counts can be slower because process overhead dominates.

New runs should write to `outputs/`. Local cluster-downloaded snapshots such as `outputs_cluster_snapshot/` are ignored and are not part of the release.

## Stage-by-Stage Alternative

The one-command pipeline above is preferred. If a cluster scheduler requires smaller jobs, run stages explicitly:

```bash
PROFILE=configs/models_full.yaml
SEED=42

usability-teleop run-estimation \
  --data-dir data/raw \
  --tables-dir outputs/tables \
  --runs-dir outputs/runs \
  --models-config "$PROFILE" \
  --num-workers 20 \
  --seed "$SEED"

usability-teleop run-stat-validation \
  --data-dir data/raw \
  --tables-dir outputs/tables \
  --runs-dir outputs/runs \
  --models-config "$PROFILE" \
  --n-permutations 1000 \
  --nested-permutation \
  --num-workers 20 \
  --seed "$SEED"

usability-teleop fit-final-models \
  --data-dir data/raw \
  --tables-dir outputs/tables \
  --runs-dir outputs/runs \
  --models-config "$PROFILE" \
  --seed "$SEED"

usability-teleop run-final-explainability \
  --data-dir data/raw \
  --tables-dir outputs/tables \
  --figures-dir outputs/figures \
  --runs-dir outputs/runs \
  --seed "$SEED"

usability-teleop build-claim-artifacts \
  --tables-dir outputs/tables \
  --figures-dir outputs/figures \
  --runs-dir outputs/runs

usability-teleop build-figures \
  --tables-dir outputs/tables \
  --figures-dir outputs/figures \
  --runs-dir outputs/runs
```

## Expected Submitted-Paper Tables

Core tables:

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
- `final_models.csv`
- `final_explainability_shap.csv`

Claim-support tables:

- `claim_target_model_agreement_regression.csv`
- `claim_target_model_agreement_classification.csv`
- `claim_feature_set_impact_summary.csv`
- `claim_target_predictability_profile.csv`

## Expected Submitted-Paper Figures

Exploratory and correlation figures:

- `figure_questionnaire_boxplots.png`
- `figure_questionnaire_intermetric_correlation.png`
- `figure_correlation_heatmap_pearson.png`
- `figure_correlation_heatmap_spearman.png`

Model-performance figures:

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

Explainability figures:

- `figure_final_shap_regression_<target>_<feature-set>.png`
- `figure_final_shap_classification_<target>_<feature-set>.png`

## Run Metadata and Timing

Every stage writes manifests to `outputs/runs/`:

- `run_manifest_<command>_<timestamp>.json`
- `run_manifest_<command>_latest.json`
- `build_figures_report.json`

Use these for elapsed time, command arguments, output paths, status, and git commit provenance.

Quick inspection commands:

```bash
ls -1 outputs/tables | sort
ls -1 outputs/figures | sort
cat outputs/runs/run_manifest_build_paper_artifacts_latest.json
cat outputs/runs/build_figures_report.json
```

## Optional Reviewer-Response Ablation

Ablation evaluates fold-safe feature-selection sensitivity over `--top-k-per-axis` values. It can be run if reviewers ask for this analysis:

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

Expected ablation outputs:

- `ablation_summary.csv`
- `ablation_breakdown.csv`
- `ablation_feature_filter_summary.csv`
- `ablation_target_distributions.csv`
- `figure_ablation_stage_summary.png`
- `figure_ablation_delta_heatmap.png`
- `figure_ablation_target_distributions.png`

Ablation intentionally has no `--n-permutations`; permutation inference is part of the submitted-paper statistical validation path.
