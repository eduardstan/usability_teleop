# AGENTS.md

Last updated: 2026-06-15

## Purpose

This file is the bootstrap for a new AI/human contributor opening the repository.

Primary objective: keep the repository release-ready for the submitted manuscript. The public path must reproduce the submitted-paper artifacts from `data/raw/` through the `usability-teleop` CLI.

## Repository Identity

- Project: `usability_teleop`
- Python package: `usability_teleop`
- CLI entry point: `usability-teleop`
- Python baseline: `3.12.x`
- Source root: `src/usability_teleop/`
- Default environment options:
  - `venv` at `.venv`
  - conda env `usability_teleop_clean`

## Source-of-Truth Documents

- `README.md`: public entry point for reviewers/readers.
- `EXPERIMENTS.md`: exact submitted-paper reproducibility runbook.
- `DATA_CONTRACTS.md`: raw data contracts.
- `DEV_HISTORY.md`: historical development notes.
- `IMPLEMENTATION_PLAN.md` and `TASK_LIST.md`: internal historical planning/checklist context.

Do not reintroduce versioned planning files such as `*_v3.md`, `*_v4.md`, etc.

## Canonical Inputs and Outputs

- Raw inputs: `data/raw/`
- Regenerated tables: `outputs/tables/`
- Regenerated figures: `outputs/figures/`
- Run/build metadata: `outputs/runs/`
Local cluster-downloaded snapshots such as `outputs_cluster_snapshot/` are ignored and are not part of the release.

## Submitted-Paper Pipeline

The main reproducibility command is:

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

Ablation was not part of the submitted manuscript. Keep ablation documented as optional reviewer-response work only.

## Active CLI Surface

Core commands:

- `doctor`
- `validate-data`
- `run-estimation`
- `run-stat-validation`
- `fit-final-models`
- `run-final-explainability`
- `build-figures`
- `build-claim-artifacts`
- `build-paper-artifacts`

Reviewer-contingency ablation commands:

- `run-ablation`
- `build-ablation-figures`
- `build-ablation-artifacts`

## Methodological Invariants

- Outer evaluation uses LOSO protocols.
- Model grids are config-driven via `configs/models_full.yaml` and `configs/models_fast.yaml`.
- The submitted-paper statistical validation uses nested permutation tests with `n_permutations=1000`.
- Regression and classification are both evaluated.
- Classification labels are median-split high/low targets.
- Class balancing is disabled in active submitted-paper commands.
- SHAP explainability is generated for both tracks and all 10 targets by default.
- Plot styling belongs in `src/usability_teleop/viz/theme.py`.

## Artifact Contracts

Core table outputs include:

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

Core figure outputs include:

- questionnaire boxplots and inter-metric correlation heatmap
- Pearson/Spearman feature-target correlation heatmaps
- regression/classification overview figures
- global-vs-target-specific regression/classification figures
- permutation p-value and inference CI figures
- claim-support feature/model figures
- regression and classification SHAP figures for all targets

## Run Metadata

Every stage command writes:

- `outputs/runs/run_manifest_<command>_<timestamp>.json`
- `outputs/runs/run_manifest_<command>_latest.json`

Manifests include command args, start/end UTC timestamps, elapsed seconds, git commit, status, outputs, and error details.

## First-Session Checklist

1. Read `README.md`, `EXPERIMENTS.md`, and `DATA_CONTRACTS.md`.
2. Activate the environment with `source .venv/bin/activate` or `conda activate usability_teleop_clean`.
3. Run `usability-teleop doctor`.
4. Run `usability-teleop validate-data --source-dir data/raw --copy-to-raw`.
5. Run `pytest -q` before code changes.
6. For pipeline changes, run a smoke `build-paper-artifacts` with `configs/models_fast.yaml`.

## Engineering Rules

- Keep production code under `src/` and tests under `tests/`.
- Do not add notebook-only or manual-only logic.
- Every table and figure must be reproducible from CLI + config.
- Preserve current CLI contracts unless deliberately changing the public API.
- Prefer removing stale compatibility shims over documenting deprecated behavior.
- Do not make ablation part of the primary submitted-paper path unless explicitly requested.
