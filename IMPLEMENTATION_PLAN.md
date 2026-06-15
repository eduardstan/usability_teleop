# Implementation Plan (Canonical)

Last updated: 2026-06-15

## Mission
Maintain a clean, reproducible, publication-grade pipeline that regenerates the submitted-paper tables and figures from documented commands and configs. The primary public path is `build-paper-artifacts`; ablation remains implemented as optional reviewer-response work.

## Current Architecture
- Stage 0: data validation (`doctor`, `validate-data`).
- Stage 1: estimation (`run-estimation`).
- Stage 2: statistical validation (`run-stat-validation`).
- Stage 3: final refit (`fit-final-models`) and explainability (`run-final-explainability`).
- Stage 4: artifact build (`build-figures`, `build-ablation-figures`).
- Full convenience orchestration: `build-paper-artifacts`.

## Active Priorities
1. Reproducibility hardening
- Ensure deterministic outputs with fixed seeds and explicit config references.
- Persist run metadata in `outputs/runs/` for every major command.
- Keep manifest semantics stable (`*_latest` pointer + immutable timestamped records).

2. Statistical completeness
- Keep regression and classification outputs symmetric where methodologically valid.
- Maintain permutation and inference outputs with corresponding figures.

3. Optional reviewer-response ablation
- Keep feature-selection ablation commands functional and documented.
- Do not present ablation as part of the submitted-paper reproduction path unless reviewers request it.
- Preserve configurable ablation worker parallelism via `--num-workers`.

4. Cluster operations
- Keep stage-separated command flow so runs can be manually resumed by stage.
- Preserve fast/full model profile options through `--models-config`.

5. Documentation integrity
- Keep `README.md` and `AGENTS.md` as accurate single sources of truth.
- Avoid versioned planning artifacts; use canonical files plus `DEV_HISTORY.md`.
- Keep full CLI/API parameter semantics explicit in markdown docs (defaults and config fallbacks).

## Definition of Done
- A new contributor can reproduce the submitted-paper artifacts from README/EXPERIMENTS commands only.
- No deprecated/retired command surfaces or stale planning documents remain.
- Unit/smoke tests pass for CLI, protocol, stats, and visualization paths.
