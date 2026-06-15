"""Unified protocol CLI commands."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from usability_teleop.cli.common import DataValidationError, prepare_aligned_inputs, resolve_experiment_config
from usability_teleop.data.targets import prepare_targets
from usability_teleop.evaluation.correlation import CorrelationConfig, run_correlation_analysis
from usability_teleop.features.ee_quat import generate_ee_quat_feature_sets
from usability_teleop.modeling.registry import classification_model_specs, regression_model_specs
from usability_teleop.protocol.estimation import run_estimation_lane
from usability_teleop.protocol.final_models import fit_final_models
from usability_teleop.protocol.validation import (
    validate_estimation_best_configs,
    validate_final_models_table,
)
from usability_teleop.stats.permutation import (
    PermutationConfig,
    run_classification_permutation_tests,
    run_regression_permutation_tests,
)
from usability_teleop.stats.inference import (
    InferenceBundleConfig,
    run_classification_inference,
    run_regression_inference,
)


def _resolve_models_config(path: str | None) -> Path | None:
    return Path(path).resolve() if path else None


def _resolve_runs_dir(args: argparse.Namespace) -> Path:
    return Path(getattr(args, "runs_dir", "outputs/runs")).resolve()


def _serialize_json(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [_serialize_json(v) for v in value]
    if isinstance(value, tuple):
        return [_serialize_json(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _serialize_json(v) for k, v in value.items()}
    return str(value)


def _git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL)
            .strip()
        )
    except Exception:
        return "unknown"


def _write_run_manifest(
    *,
    command: str,
    args: argparse.Namespace,
    start_utc: datetime,
    elapsed_seconds: float,
    status: str,
    outputs: list[str],
    error: str | None = None,
) -> None:
    runs_dir = _resolve_runs_dir(args)
    runs_dir.mkdir(parents=True, exist_ok=True)
    args_payload = {k: v for k, v in vars(args).items() if k != "func"}
    end_utc = datetime.now(UTC)
    payload = {
        "command": command,
        "status": status,
        "start_utc": start_utc.isoformat(),
        "end_utc": end_utc.isoformat(),
        "elapsed_seconds": float(elapsed_seconds),
        "git_commit": _git_commit(),
        "args": _serialize_json(args_payload),
        "outputs": outputs,
        "error": error,
    }
    stamp = start_utc.strftime("%Y%m%dT%H%M%S")
    out = runs_dir / f"run_manifest_{command}_{stamp}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    latest = runs_dir / f"run_manifest_{command}_latest.json"
    latest.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _run_estimation(
    x_user: pd.DataFrame,
    questionnaire: pd.DataFrame,
    args: argparse.Namespace,
    logger: object,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    exp = resolve_experiment_config(args.experiment_config)
    models_config = _resolve_models_config(getattr(args, "models_config", None))
    outputs = run_estimation_lane(
        x_user=x_user,
        y_reg=prepare_targets(questionnaire, "regression"),
        y_cls=prepare_targets(questionnaire, "classification"),
        seed=args.seed,
        max_models=args.max_models,
        max_feature_sets=args.max_feature_sets,
        regression_scoring=exp.tuning.regression_scoring,
        classification_scoring=exp.tuning.classification_scoring,
        regression_inner_max_splits=exp.cv.regression_inner_max_splits,
        classification_inner_max_splits=exp.cv.classification_inner_max_splits,
        inner_shuffle=exp.cv.inner_shuffle,
        inner_seed=exp.cv.inner_random_seed,
        top_k_per_axis=args.top_k_per_axis,
        class_balance="none",
        models_config=models_config,
        workers=max(1, int(getattr(args, "num_workers", 1))),
        logger=logger,
    )
    return outputs.regression, outputs.classification, outputs.best_configs


def _fit_final_models(
    x_user: pd.DataFrame,
    questionnaire: pd.DataFrame,
    estimation_best: pd.DataFrame,
    args: argparse.Namespace,
    logger: object,
) -> pd.DataFrame:
    exp = resolve_experiment_config(args.experiment_config)
    models_config = _resolve_models_config(getattr(args, "models_config", None))
    validate_estimation_best_configs(estimation_best)
    return fit_final_models(
        x_user=x_user,
        y_reg=prepare_targets(questionnaire, "regression"),
        y_cls=prepare_targets(questionnaire, "classification"),
        estimation_best=estimation_best,
        seed=args.seed,
        regression_scoring=exp.tuning.regression_scoring,
        classification_scoring=exp.tuning.classification_scoring,
        regression_inner_max_splits=exp.cv.regression_inner_max_splits,
        classification_inner_max_splits=exp.cv.classification_inner_max_splits,
        inner_shuffle=exp.cv.inner_shuffle,
        inner_seed=exp.cv.inner_random_seed,
        top_k_per_axis=args.top_k_per_axis,
        class_balance="none",
        models_config=models_config,
        logger=logger,
    )


def _run_permutation(
    x_user: pd.DataFrame,
    questionnaire: pd.DataFrame,
    reg_df: pd.DataFrame,
    cls_df: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    exp = resolve_experiment_config(args.experiment_config)
    models_config = _resolve_models_config(getattr(args, "models_config", None))
    feature_sets = generate_ee_quat_feature_sets(include_average=exp.feature_sets.include_average)
    if args.max_feature_sets is not None:
        feature_sets = feature_sets[: args.max_feature_sets]
    reg_pool = regression_model_specs(config_path=models_config)
    cls_pool = classification_model_specs(config_path=models_config)
    reg_models = reg_pool[: args.max_models] if args.max_models is not None else reg_pool
    cls_models = cls_pool[: args.max_models] if args.max_models is not None else cls_pool
    cfg = PermutationConfig(
        n_permutations=args.n_permutations or exp.permutation.n_permutations_default,
        alpha=exp.permutation.alpha,
        random_seed=args.seed,
        nested=args.nested_permutation if args.nested_permutation else exp.permutation.nested_default,
    )
    y_reg = prepare_targets(questionnaire, "regression")
    y_cls = prepare_targets(questionnaire, "classification")
    reg_perm = run_regression_permutation_tests(
        x_user,
        y_reg,
        feature_sets,
        reg_models,
        reg_df,
        cfg,
        exp.tuning.regression_scoring,
        exp.cv.regression_inner_max_splits,
        exp.cv.inner_shuffle,
        exp.cv.inner_random_seed,
    )
    cls_perm = run_classification_permutation_tests(
        x_user,
        y_cls,
        feature_sets,
        cls_models,
        cls_df,
        cfg,
        exp.tuning.classification_scoring,
        exp.cv.classification_inner_max_splits,
        exp.cv.inner_shuffle,
        exp.cv.inner_random_seed,
    )
    return reg_perm, cls_perm


def _build_publication_figures(
    corr_df: pd.DataFrame,
    reg_df: pd.DataFrame,
    cls_df: pd.DataFrame,
    reg_perm: pd.DataFrame,
    cls_perm: pd.DataFrame,
    reg_comparison_df: pd.DataFrame,
    cls_comparison_df: pd.DataFrame,
    inf_reg_df: pd.DataFrame,
    inf_cls_df: pd.DataFrame,
    questionnaire_long_df: pd.DataFrame,
    claim_reg_agreement_df: pd.DataFrame,
    claim_cls_agreement_df: pd.DataFrame,
    claim_feature_impact_df: pd.DataFrame,
    figures_dir: Path,
) -> None:
    from usability_teleop.viz.figures import (
        plot_classification_overview,
        plot_correlation_heatmap,
        plot_global_vs_target_specific_auc,
        plot_global_vs_target_specific_r2,
        plot_permutation_summary,
        plot_questionnaire_boxplots,
        plot_questionnaire_intermetric_correlation,
        plot_regression_overview,
    )
    from usability_teleop.viz.claim_figures import (
        plot_claim_feature_set_impact,
        plot_claim_target_agreement_classification,
        plot_claim_target_agreement_regression,
    )
    from usability_teleop.viz.inference_figures import (
        plot_inference_classification_ci,
        plot_inference_regression_ci,
    )

    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_correlation_heatmap(corr_df, figures_dir / "figure_correlation_heatmap_pearson.png", "pearson")
    plot_correlation_heatmap(corr_df, figures_dir / "figure_correlation_heatmap_spearman.png", "spearman")
    plot_regression_overview(reg_df, figures_dir / "figure_regression_overview.png")
    plot_classification_overview(cls_df, figures_dir / "figure_classification_overview.png")
    plot_permutation_summary(reg_perm, cls_perm, figures_dir / "figure_permutation_pvalues.png")
    plot_global_vs_target_specific_r2(reg_comparison_df, figures_dir / "figure_regression_global_vs_target_specific.png")
    plot_global_vs_target_specific_auc(
        cls_comparison_df,
        figures_dir / "figure_classification_global_vs_target_specific.png",
    )
    plot_inference_regression_ci(inf_reg_df, figures_dir / "figure_inference_regression_ci.png")
    plot_inference_classification_ci(inf_cls_df, figures_dir / "figure_inference_classification_ci.png")
    plot_questionnaire_boxplots(questionnaire_long_df, figures_dir / "figure_questionnaire_boxplots.png")
    plot_questionnaire_intermetric_correlation(
        questionnaire_long_df,
        figures_dir / "figure_questionnaire_intermetric_correlation.png",
    )
    plot_claim_target_agreement_regression(
        claim_reg_agreement_df,
        figures_dir / "figure_claim_target_agreement_regression.png",
    )
    plot_claim_target_agreement_classification(
        claim_cls_agreement_df,
        figures_dir / "figure_claim_target_agreement_classification.png",
    )
    plot_claim_feature_set_impact(
        claim_feature_impact_df,
        figures_dir / "figure_claim_feature_set_impact.png",
    )


def _load_csv_or_warn(path: Path, logger: object) -> pd.DataFrame:
    if not path.exists():
        logger.warning("missing table input: %s", path)
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - defensive logging
        logger.warning("failed to read %s (%s); skipping dependent figures", path, exc)
        return pd.DataFrame()


def _run_plot(
    plot_fn: Callable[..., None],
    output_path: Path,
    logger: object,
    *args: Any,
) -> bool:
    try:
        plot_fn(*args, output_path)
    except Exception as exc:  # pragma: no cover - defensive logging
        logger.warning("failed to build figure %s (%s)", output_path.name, exc)
        return False
    if output_path.exists():
        logger.info("figure written: %s", output_path)
        return True
    logger.warning("figure skipped (insufficient data): %s", output_path.name)
    return False


def _build_global_vs_target_specific_comparison(reg_df: pd.DataFrame) -> pd.DataFrame:
    if reg_df.empty:
        return pd.DataFrame(
            columns=[
                "target",
                "r2_global",
                "r2_specific",
                "delta_r2",
                "model_global",
                "feature_set_global",
                "model_specific",
                "feature_set_specific",
            ]
        )

    grouped = (
        reg_df.groupby(["model", "feature_set"], as_index=False)["r2"]
        .mean()
        .rename(columns={"r2": "r2_mean"})
        .sort_values("r2_mean", ascending=False)
    )
    best_global = grouped.iloc[0]
    g_model = str(best_global["model"])
    g_feature_set = str(best_global["feature_set"])

    rows: list[dict[str, object]] = []
    for target in sorted(reg_df["target"].unique().tolist()):
        target_df = reg_df[reg_df["target"] == target]
        if target_df.empty:
            continue
        best_specific = target_df.sort_values("r2", ascending=False).iloc[0]
        global_target = target_df[
            (target_df["model"] == g_model)
            & (target_df["feature_set"] == g_feature_set)
        ]
        if global_target.empty:
            continue
        r2_global = float(global_target.iloc[0]["r2"])
        r2_specific = float(best_specific["r2"])
        rows.append(
            {
                "target": target,
                "r2_global": r2_global,
                "r2_specific": r2_specific,
                "delta_r2": float(r2_specific - r2_global),
                "model_global": g_model,
                "feature_set_global": g_feature_set,
                "model_specific": str(best_specific["model"]),
                "feature_set_specific": str(best_specific["feature_set"]),
            }
        )
    return pd.DataFrame(rows).sort_values("delta_r2", ascending=False).reset_index(drop=True)


def _build_classification_global_vs_target_specific_comparison(cls_df: pd.DataFrame) -> pd.DataFrame:
    if cls_df.empty:
        return pd.DataFrame(
            columns=[
                "target",
                "auc_global",
                "auc_specific",
                "delta_auc",
                "model_global",
                "feature_set_global",
                "model_specific",
                "feature_set_specific",
            ]
        )

    valid = cls_df[cls_df["status"] == "ok"].copy() if "status" in cls_df.columns else cls_df.copy()
    if valid.empty:
        return pd.DataFrame(
            columns=[
                "target",
                "auc_global",
                "auc_specific",
                "delta_auc",
                "model_global",
                "feature_set_global",
                "model_specific",
                "feature_set_specific",
            ]
        )

    grouped = (
        valid.groupby(["model", "feature_set"], as_index=False)["auc"]
        .mean()
        .rename(columns={"auc": "auc_mean"})
        .sort_values("auc_mean", ascending=False)
    )
    best_global = grouped.iloc[0]
    g_model = str(best_global["model"])
    g_feature_set = str(best_global["feature_set"])

    rows: list[dict[str, object]] = []
    for target in sorted(valid["target"].unique().tolist()):
        target_df = valid[valid["target"] == target]
        if target_df.empty:
            continue
        best_specific = target_df.sort_values("auc", ascending=False).iloc[0]
        global_target = target_df[
            (target_df["model"] == g_model)
            & (target_df["feature_set"] == g_feature_set)
        ]
        if global_target.empty:
            continue
        auc_global = float(global_target.iloc[0]["auc"])
        auc_specific = float(best_specific["auc"])
        rows.append(
            {
                "target": target,
                "auc_global": auc_global,
                "auc_specific": auc_specific,
                "delta_auc": float(auc_specific - auc_global),
                "model_global": g_model,
                "feature_set_global": g_feature_set,
                "model_specific": str(best_specific["model"]),
                "feature_set_specific": str(best_specific["feature_set"]),
            }
        )
    return pd.DataFrame(rows).sort_values("delta_auc", ascending=False).reset_index(drop=True)


def _run_inference_bundle(
    x_user: pd.DataFrame,
    questionnaire: pd.DataFrame,
    reg_df: pd.DataFrame,
    cls_df: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    exp = resolve_experiment_config(args.experiment_config)
    models_config = _resolve_models_config(getattr(args, "models_config", None))
    feature_sets = generate_ee_quat_feature_sets(include_average=exp.feature_sets.include_average)
    if args.max_feature_sets is not None:
        feature_sets = feature_sets[: args.max_feature_sets]
    reg_pool = regression_model_specs(config_path=models_config)
    cls_pool = classification_model_specs(config_path=models_config)
    reg_models = reg_pool[: args.max_models] if args.max_models is not None else reg_pool
    cls_models = cls_pool[: args.max_models] if args.max_models is not None else cls_pool
    cfg = InferenceBundleConfig(
        baseline_regression_model=exp.inference.baseline_regression_model,
        baseline_classification_model=exp.inference.baseline_classification_model,
        bootstrap_iterations=exp.inference.bootstrap_iterations,
        paired_alpha=exp.inference.paired_alpha,
        random_seed=args.seed,
    )
    y_reg = prepare_targets(questionnaire, "regression")
    y_cls = prepare_targets(questionnaire, "classification")
    inf_reg = run_regression_inference(
        x_user,
        y_reg,
        feature_sets,
        reg_models,
        reg_df,
        cfg,
        exp.tuning.regression_scoring,
        exp.cv.regression_inner_max_splits,
        exp.cv.inner_shuffle,
        exp.cv.inner_random_seed,
    )
    inf_cls = run_classification_inference(
        x_user,
        y_cls,
        feature_sets,
        cls_models,
        cls_df,
        cfg,
        exp.tuning.classification_scoring,
        exp.cv.classification_inner_max_splits,
        exp.cv.inner_shuffle,
        exp.cv.inner_random_seed,
    )
    return inf_reg, inf_cls


def _run_stat_validation_bundle(
    x_user: pd.DataFrame,
    questionnaire: pd.DataFrame,
    reg_df: pd.DataFrame,
    cls_df: pd.DataFrame,
    args: argparse.Namespace,
    logger: object | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    workers = max(1, int(getattr(args, "num_workers", 1)))
    if workers > 1:
        if logger is not None:
            logger.info("stat-validation bundle parallel lanes enabled (workers=%s)", workers)
        with ThreadPoolExecutor(max_workers=min(workers, 2)) as executor:
            perm_future = executor.submit(_run_permutation, x_user, questionnaire, reg_df, cls_df, args)
            inf_future = executor.submit(_run_inference_bundle, x_user, questionnaire, reg_df, cls_df, args)
            reg_perm, cls_perm = perm_future.result()
            inf_reg_df, inf_cls_df = inf_future.result()
    else:
        reg_perm, cls_perm = _run_permutation(x_user, questionnaire, reg_df, cls_df, args)
        inf_reg_df, inf_cls_df = _run_inference_bundle(x_user, questionnaire, reg_df, cls_df, args)
    reg_comparison_df = _build_global_vs_target_specific_comparison(reg_df)
    cls_comparison_df = _build_classification_global_vs_target_specific_comparison(cls_df)
    return reg_perm, cls_perm, reg_comparison_df, cls_comparison_df, inf_reg_df, inf_cls_df


def _build_claim_artifacts(
    reg_df: pd.DataFrame,
    cls_df: pd.DataFrame,
    reg_perm_df: pd.DataFrame | None,
    cls_perm_df: pd.DataFrame | None,
) -> dict[str, pd.DataFrame]:
    """Build claim-support tables from estimation/stat-validation outputs."""
    reg_valid = reg_df.copy()
    cls_valid = cls_df[cls_df["status"] == "ok"].copy() if "status" in cls_df.columns else cls_df.copy()

    # 1) Target-wise model agreement: best feature set per model, then summarize spread across models.
    reg_tm = (
        reg_valid.sort_values(["target", "model", "r2"], ascending=[True, True, False])
        .groupby(["target", "model"], as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    cls_tm = (
        cls_valid.sort_values(["target", "model", "auc"], ascending=[True, True, False])
        .groupby(["target", "model"], as_index=False)
        .head(1)
        .reset_index(drop=True)
    )

    def _agreement_table(df: pd.DataFrame, score_col: str, eps: float) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for target, grp in df.groupby("target"):
            g = grp.sort_values(score_col, ascending=False).reset_index(drop=True)
            best_row = g.iloc[0]
            best_score = float(best_row[score_col])
            second_score = float(g.iloc[1][score_col]) if len(g) > 1 else float("nan")
            median_score = float(g[score_col].median())
            rows.append(
                {
                    "target": str(target),
                    "best_model": str(best_row["model"]),
                    "best_feature_set_for_best_model": str(best_row["feature_set"]),
                    "best_score": best_score,
                    "second_score": second_score,
                    "mean_across_models": float(g[score_col].mean()),
                    "std_across_models": float(g[score_col].std(ddof=1)) if len(g) > 1 else 0.0,
                    "range_across_models": float(g[score_col].max() - g[score_col].min()),
                    "winner_gap_top1_top2": float(best_score - second_score),
                    "winner_gap_top1_median": float(best_score - median_score),
                    "models_within_eps_of_best": int((g[score_col] >= best_score - eps).sum()),
                    "eps": float(eps),
                    "n_models": int(len(g)),
                }
            )
        return pd.DataFrame(rows).sort_values("best_score", ascending=False).reset_index(drop=True)

    reg_agreement = _agreement_table(reg_tm, "r2", eps=0.05)
    cls_agreement = _agreement_table(cls_tm, "auc", eps=0.02)

    # 2) Feature-set impact: best model per target within each feature set.
    reg_fs = (
        reg_valid.sort_values(["feature_set", "target", "r2"], ascending=[True, True, False])
        .groupby(["feature_set", "target"], as_index=False)
        .head(1)
        .groupby("feature_set", as_index=False)
        .agg(
            reg_best_target_r2_mean=("r2", "mean"),
            reg_best_target_r2_std=("r2", "std"),
            reg_best_target_r2_min=("r2", "min"),
            reg_best_target_r2_max=("r2", "max"),
        )
    )
    cls_fs = (
        cls_valid.sort_values(["feature_set", "target", "auc"], ascending=[True, True, False])
        .groupby(["feature_set", "target"], as_index=False)
        .head(1)
        .groupby("feature_set", as_index=False)
        .agg(
            cls_best_target_auc_mean=("auc", "mean"),
            cls_best_target_auc_std=("auc", "std"),
            cls_best_target_auc_min=("auc", "min"),
            cls_best_target_auc_max=("auc", "max"),
            cls_best_target_acc_mean=("accuracy", "mean"),
        )
    )
    feature_set_impact = (
        reg_fs.merge(cls_fs, on="feature_set", how="outer")
        .sort_values(["reg_best_target_r2_mean", "cls_best_target_auc_mean"], ascending=False)
        .reset_index(drop=True)
    )

    # 3) Target predictability profile, with permutation significance if available.
    reg_best = (
        reg_valid.sort_values(["target", "r2"], ascending=[True, False])
        .groupby("target", as_index=False)
        .head(1)[["target", "model", "feature_set", "r2", "rmse", "mae"]]
        .rename(
            columns={
                "model": "reg_best_model",
                "feature_set": "reg_best_feature_set",
                "r2": "reg_best_r2",
                "rmse": "reg_best_rmse",
                "mae": "reg_best_mae",
            }
        )
    )
    cls_best = (
        cls_valid.sort_values(["target", "auc"], ascending=[True, False])
        .groupby("target", as_index=False)
        .head(1)[["target", "model", "feature_set", "auc", "accuracy", "balanced_accuracy", "f1_macro"]]
        .rename(
            columns={
                "model": "cls_best_model",
                "feature_set": "cls_best_feature_set",
                "auc": "cls_best_auc",
                "accuracy": "cls_best_accuracy",
                "balanced_accuracy": "cls_best_balanced_accuracy",
                "f1_macro": "cls_best_f1_macro",
            }
        )
    )
    target_profile = reg_best.merge(cls_best, on="target", how="outer")
    if reg_perm_df is not None and not reg_perm_df.empty:
        target_profile = target_profile.merge(
            reg_perm_df[["target", "p_value", "significant"]].rename(
                columns={"p_value": "reg_perm_p_value", "significant": "reg_perm_significant"}
            ),
            on="target",
            how="left",
        )
    if cls_perm_df is not None and not cls_perm_df.empty:
        target_profile = target_profile.merge(
            cls_perm_df[["target", "p_value", "significant"]].rename(
                columns={"p_value": "cls_perm_p_value", "significant": "cls_perm_significant"}
            ),
            on="target",
            how="left",
        )
    target_profile = target_profile.sort_values("target").reset_index(drop=True)

    return {
        "claim_target_model_agreement_regression": reg_agreement,
        "claim_target_model_agreement_classification": cls_agreement,
        "claim_feature_set_impact_summary": feature_set_impact,
        "claim_target_predictability_profile": target_profile,
    }


def _build_questionnaire_response_table(questionnaire: pd.DataFrame) -> pd.DataFrame:
    """Build long-form questionnaire responses table for distribution plots."""
    y = prepare_targets(questionnaire, "regression")
    long_df = (
        y.reset_index()
        .melt(id_vars=["user_id"], var_name="target", value_name="response")
        .sort_values(["target", "user_id"])
        .reset_index(drop=True)
    )
    return long_df


def _run_final_shap(
    x_user: pd.DataFrame,
    questionnaire: pd.DataFrame,
    final_models: pd.DataFrame,
    args: argparse.Namespace,
    figures_dir: Path,
) -> pd.DataFrame:
    from usability_teleop.protocol.explainability import run_final_explainability

    exp = resolve_experiment_config(args.experiment_config)
    models_config = _resolve_models_config(getattr(args, "models_config", None))
    validate_final_models_table(final_models)
    return run_final_explainability(
        x_user=x_user,
        y_reg=prepare_targets(questionnaire, "regression"),
        y_cls=prepare_targets(questionnaire, "classification"),
        final_models=final_models,
        figure_dir=figures_dir,
        max_targets=args.max_targets or exp.shap.max_targets_default,
        seed=args.seed,
        models_config=models_config,
    )


def cmd_build_claim_artifacts(args: argparse.Namespace, logger: object) -> int:
    start = time.perf_counter()
    start_utc = datetime.now(UTC)
    outputs: list[str] = []
    status = "ok"
    error: str | None = None
    tables_dir = Path(args.tables_dir).resolve()
    figures_dir = Path(args.figures_dir).resolve()
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    reg_path = tables_dir / "estimation_regression.csv"
    cls_path = tables_dir / "estimation_classification.csv"
    if not reg_path.exists() or not cls_path.exists():
        logger.error(
            "Missing estimation tables. Run run-estimation or build-paper-artifacts first. Expected: %s and %s",
            reg_path,
            cls_path,
        )
        status = "error"
        error = f"Missing estimation tables: {reg_path} and/or {cls_path}"
        _write_run_manifest(
            command="build_claim_artifacts",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1

    reg_df = pd.read_csv(reg_path)
    cls_df = pd.read_csv(cls_path)
    reg_perm_path = tables_dir / "permutation_regression_results.csv"
    cls_perm_path = tables_dir / "permutation_classification_results.csv"
    reg_perm_df = pd.read_csv(reg_perm_path) if reg_perm_path.exists() else pd.DataFrame()
    cls_perm_df = pd.read_csv(cls_perm_path) if cls_perm_path.exists() else pd.DataFrame()

    claim_tables = _build_claim_artifacts(reg_df, cls_df, reg_perm_df, cls_perm_df)
    for stem, df in claim_tables.items():
        out = tables_dir / f"{stem}.csv"
        df.to_csv(out, index=False)
        outputs.append(str(out))
        logger.info("claim artifact table written to %s", out)

    from usability_teleop.viz.claim_figures import (
        plot_claim_feature_set_impact,
        plot_claim_target_agreement_classification,
        plot_claim_target_agreement_regression,
    )
    from usability_teleop.viz.figures import (
        plot_questionnaire_boxplots,
        plot_questionnaire_intermetric_correlation,
    )

    plot_claim_target_agreement_regression(
        claim_tables["claim_target_model_agreement_regression"],
        figures_dir / "figure_claim_target_agreement_regression.png",
    )
    plot_claim_target_agreement_classification(
        claim_tables["claim_target_model_agreement_classification"],
        figures_dir / "figure_claim_target_agreement_classification.png",
    )
    plot_claim_feature_set_impact(
        claim_tables["claim_feature_set_impact_summary"],
        figures_dir / "figure_claim_feature_set_impact.png",
    )
    q_path = tables_dir / "questionnaire_responses.csv"
    if q_path.exists():
        questionnaire_df = pd.read_csv(q_path)
        plot_questionnaire_boxplots(questionnaire_df, figures_dir / "figure_questionnaire_boxplots.png")
        plot_questionnaire_intermetric_correlation(
            questionnaire_df,
            figures_dir / "figure_questionnaire_intermetric_correlation.png",
        )
        outputs.append(str(figures_dir / "figure_questionnaire_boxplots.png"))
        outputs.append(str(figures_dir / "figure_questionnaire_intermetric_correlation.png"))
    outputs.extend(
        [
            str(figures_dir / "figure_claim_target_agreement_regression.png"),
            str(figures_dir / "figure_claim_target_agreement_classification.png"),
            str(figures_dir / "figure_claim_feature_set_impact.png"),
        ]
    )

    _write_run_manifest(
        command="build_claim_artifacts",
        args=args,
        start_utc=start_utc,
        elapsed_seconds=time.perf_counter() - start,
        status=status,
        outputs=outputs,
        error=error,
    )
    return 0


def cmd_run_estimation(args: argparse.Namespace, logger: object) -> int:
    start = time.perf_counter()
    start_utc = datetime.now(UTC)
    outputs: list[str] = []
    status = "ok"
    error: str | None = None
    source_dir = Path(args.data_dir).resolve()
    tables_dir = Path(args.tables_dir).resolve()
    tables_dir.mkdir(parents=True, exist_ok=True)
    try:
        bundle, x_user = prepare_aligned_inputs(source_dir)
    except DataValidationError as exc:
        logger.error("run-estimation FAILED: %s", exc)
        status = "error"
        error = str(exc)
        _write_run_manifest(
            command="run_estimation",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1
    reg_df, cls_df, best_df = _run_estimation(x_user, bundle.questionnaire, args, logger)
    reg_path = tables_dir / "estimation_regression.csv"
    cls_path = tables_dir / "estimation_classification.csv"
    best_path = tables_dir / "estimation_best_configs.csv"
    reg_df.to_csv(reg_path, index=False)
    cls_df.to_csv(cls_path, index=False)
    best_df.to_csv(best_path, index=False)
    outputs.extend([str(reg_path), str(cls_path), str(best_path)])
    logger.info("estimation tables written to %s", tables_dir)
    _write_run_manifest(
        command="run_estimation",
        args=args,
        start_utc=start_utc,
        elapsed_seconds=time.perf_counter() - start,
        status=status,
        outputs=outputs,
        error=error,
    )
    return 0


def cmd_fit_final_models(args: argparse.Namespace, logger: object) -> int:
    start = time.perf_counter()
    start_utc = datetime.now(UTC)
    outputs: list[str] = []
    status = "ok"
    error: str | None = None
    source_dir = Path(args.data_dir).resolve()
    tables_dir = Path(args.tables_dir).resolve()
    best_path = tables_dir / "estimation_best_configs.csv"
    if not best_path.exists():
        logger.error("Missing %s", best_path)
        status = "error"
        error = f"Missing {best_path}"
        _write_run_manifest(
            command="fit_final_models",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1
    try:
        bundle, x_user = prepare_aligned_inputs(source_dir)
    except DataValidationError as exc:
        logger.error("fit-final-models FAILED: %s", exc)
        status = "error"
        error = str(exc)
        _write_run_manifest(
            command="fit_final_models",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1
    try:
        estimation_best = pd.read_csv(best_path)
        final_df = _fit_final_models(
            x_user,
            bundle.questionnaire,
            estimation_best,
            args,
            logger,
        )
    except (ValueError, KeyError) as exc:
        logger.error("fit-final-models FAILED: %s", exc)
        status = "error"
        error = str(exc)
        _write_run_manifest(
            command="fit_final_models",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1
    final_path = tables_dir / "final_models.csv"
    final_df.to_csv(final_path, index=False)
    outputs.append(str(final_path))
    logger.info("final models table written to %s", final_path)
    _write_run_manifest(
        command="fit_final_models",
        args=args,
        start_utc=start_utc,
        elapsed_seconds=time.perf_counter() - start,
        status=status,
        outputs=outputs,
        error=error,
    )
    return 0


def cmd_run_final_explainability(args: argparse.Namespace, logger: object) -> int:
    start = time.perf_counter()
    start_utc = datetime.now(UTC)
    outputs: list[str] = []
    status = "ok"
    error: str | None = None
    source_dir = Path(args.data_dir).resolve()
    tables_dir = Path(args.tables_dir).resolve()
    figures_dir = Path(args.figures_dir).resolve()
    final_path = tables_dir / "final_models.csv"
    if not final_path.exists():
        logger.error("Missing %s", final_path)
        status = "error"
        error = f"Missing {final_path}"
        _write_run_manifest(
            command="run_final_explainability",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1
    try:
        bundle, x_user = prepare_aligned_inputs(source_dir)
    except DataValidationError as exc:
        logger.error("run-final-explainability FAILED: %s", exc)
        status = "error"
        error = str(exc)
        _write_run_manifest(
            command="run_final_explainability",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1
    try:
        final_models = pd.read_csv(final_path)
        shap_df = _run_final_shap(
            x_user,
            bundle.questionnaire,
            final_models,
            args,
            figures_dir,
        )
    except (ValueError, KeyError) as exc:
        logger.error("run-final-explainability FAILED: %s", exc)
        status = "error"
        error = str(exc)
        _write_run_manifest(
            command="run_final_explainability",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1
    shap_path = tables_dir / "final_explainability_shap.csv"
    shap_df.to_csv(shap_path, index=False)
    outputs.append(str(shap_path))
    logger.info("final explainability artifacts written to %s and %s", tables_dir, figures_dir)
    _write_run_manifest(
        command="run_final_explainability",
        args=args,
        start_utc=start_utc,
        elapsed_seconds=time.perf_counter() - start,
        status=status,
        outputs=outputs,
        error=error,
    )
    return 0


def cmd_run_stat_validation(args: argparse.Namespace, logger: object) -> int:
    start = time.perf_counter()
    start_utc = datetime.now(UTC)
    outputs: list[str] = []
    status = "ok"
    error: str | None = None
    source_dir = Path(args.data_dir).resolve()
    tables_dir = Path(args.tables_dir).resolve()
    tables_dir.mkdir(parents=True, exist_ok=True)
    reg_path = tables_dir / "estimation_regression.csv"
    cls_path = tables_dir / "estimation_classification.csv"
    if not reg_path.exists() or not cls_path.exists():
        logger.error(
            "Missing estimation tables. Run run-estimation first. Expected: %s and %s",
            reg_path,
            cls_path,
        )
        status = "error"
        error = f"Missing estimation tables: {reg_path} and/or {cls_path}"
        _write_run_manifest(
            command="run_stat_validation",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1
    try:
        bundle, x_user = prepare_aligned_inputs(source_dir)
    except DataValidationError as exc:
        logger.error("run-stat-validation FAILED: %s", exc)
        status = "error"
        error = str(exc)
        _write_run_manifest(
            command="run_stat_validation",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1

    y_corr = prepare_targets(bundle.questionnaire, stage="correlation")
    corr_df = run_correlation_analysis(
        x_user,
        y_corr,
        CorrelationConfig(alpha=0.05, effect_threshold=0.30),
    )
    corr_df.to_csv(tables_dir / "correlation_results.csv", index=False)
    logger.info("correlation table written to %s", tables_dir / "correlation_results.csv")

    reg_df = pd.read_csv(reg_path)
    cls_df = pd.read_csv(cls_path)
    questionnaire_long_df = _build_questionnaire_response_table(bundle.questionnaire)
    try:
        reg_perm, cls_perm, reg_comparison_df, cls_comparison_df, inf_reg_df, inf_cls_df = _run_stat_validation_bundle(
            x_user,
            bundle.questionnaire,
            reg_df,
            cls_df,
            args,
            logger,
        )
    except (ValueError, KeyError) as exc:
        logger.error("run-stat-validation FAILED: %s", exc)
        status = "error"
        error = str(exc)
        _write_run_manifest(
            command="run_stat_validation",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1

    corr_path = tables_dir / "correlation_results.csv"
    reg_perm_path = tables_dir / "permutation_regression_results.csv"
    cls_perm_path = tables_dir / "permutation_classification_results.csv"
    reg_cmp_path = tables_dir / "regression_best_global_vs_target_specific.csv"
    cls_cmp_path = tables_dir / "classification_best_global_vs_target_specific.csv"
    inf_reg_path = tables_dir / "inference_regression.csv"
    inf_cls_path = tables_dir / "inference_classification.csv"
    q_path = tables_dir / "questionnaire_responses.csv"
    reg_perm.to_csv(reg_perm_path, index=False)
    cls_perm.to_csv(cls_perm_path, index=False)
    reg_comparison_df.to_csv(reg_cmp_path, index=False)
    cls_comparison_df.to_csv(cls_cmp_path, index=False)
    inf_reg_df.to_csv(inf_reg_path, index=False)
    inf_cls_df.to_csv(inf_cls_path, index=False)
    questionnaire_long_df.to_csv(q_path, index=False)
    claim_tables = _build_claim_artifacts(reg_df, cls_df, reg_perm, cls_perm)
    for stem, df in claim_tables.items():
        out = tables_dir / f"{stem}.csv"
        df.to_csv(out, index=False)
        outputs.append(str(out))
    outputs.extend(
        [
            str(corr_path),
            str(reg_perm_path),
            str(cls_perm_path),
            str(reg_cmp_path),
            str(cls_cmp_path),
            str(inf_reg_path),
            str(inf_cls_path),
            str(q_path),
        ]
    )
    logger.info("stat-validation tables written to %s", tables_dir)
    _write_run_manifest(
        command="run_stat_validation",
        args=args,
        start_utc=start_utc,
        elapsed_seconds=time.perf_counter() - start,
        status=status,
        outputs=outputs,
        error=error,
    )
    return 0


def cmd_build_paper_artifacts(args: argparse.Namespace, logger: object) -> int:
    start = time.perf_counter()
    start_utc = datetime.now(UTC)
    outputs: list[str] = []
    status = "ok"
    error: str | None = None
    exp = resolve_experiment_config(args.experiment_config)
    source_dir = Path(args.data_dir).resolve()
    tables_dir = Path(args.tables_dir).resolve()
    figures_dir = Path(args.figures_dir).resolve()
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    try:
        bundle, x_user = prepare_aligned_inputs(source_dir)
    except DataValidationError as exc:
        logger.error("build-paper-artifacts FAILED: %s", exc)
        status = "error"
        error = str(exc)
        _write_run_manifest(
            command="build_paper_artifacts",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1
    y_corr = prepare_targets(bundle.questionnaire, stage="correlation")
    questionnaire_long_df = _build_questionnaire_response_table(bundle.questionnaire)
    corr_df = run_correlation_analysis(
        x_user,
        y_corr,
        CorrelationConfig(alpha=args.alpha, effect_threshold=args.effect_threshold),
    )
    corr_df.to_csv(tables_dir / "correlation_results.csv", index=False)
    questionnaire_long_df.to_csv(tables_dir / "questionnaire_responses.csv", index=False)
    logger.info("correlation table written to %s", tables_dir / "correlation_results.csv")
    outputs.append(str(tables_dir / "correlation_results.csv"))
    outputs.append(str(tables_dir / "questionnaire_responses.csv"))

    try:
        reg_df, cls_df, best_df = _run_estimation(x_user, bundle.questionnaire, args, logger)
        reg_df.to_csv(tables_dir / "estimation_regression.csv", index=False)
        cls_df.to_csv(tables_dir / "estimation_classification.csv", index=False)
        best_df.to_csv(tables_dir / "estimation_best_configs.csv", index=False)
        logger.info("estimation tables written to %s", tables_dir)

        reg_perm, cls_perm, reg_comparison_df, cls_comparison_df, inf_reg_df, inf_cls_df = _run_stat_validation_bundle(
            x_user,
            bundle.questionnaire,
            reg_df,
            cls_df,
            args,
            logger,
        )
        reg_perm.to_csv(tables_dir / "permutation_regression_results.csv", index=False)
        cls_perm.to_csv(tables_dir / "permutation_classification_results.csv", index=False)
        reg_comparison_df.to_csv(tables_dir / "regression_best_global_vs_target_specific.csv", index=False)
        cls_comparison_df.to_csv(tables_dir / "classification_best_global_vs_target_specific.csv", index=False)
        inf_reg_df.to_csv(tables_dir / "inference_regression.csv", index=False)
        inf_cls_df.to_csv(tables_dir / "inference_classification.csv", index=False)
        logger.info("stat-validation tables written to %s", tables_dir)

        claim_tables = _build_claim_artifacts(reg_df, cls_df, reg_perm, cls_perm)
        for stem, df in claim_tables.items():
            out = tables_dir / f"{stem}.csv"
            df.to_csv(out, index=False)
            logger.info("claim artifact table written to %s", out)

        _build_publication_figures(
            corr_df=corr_df,
            reg_df=reg_df,
            cls_df=cls_df,
            reg_perm=reg_perm,
            cls_perm=cls_perm,
            reg_comparison_df=reg_comparison_df,
            cls_comparison_df=cls_comparison_df,
            inf_reg_df=inf_reg_df,
            inf_cls_df=inf_cls_df,
            questionnaire_long_df=questionnaire_long_df,
            claim_reg_agreement_df=claim_tables["claim_target_model_agreement_regression"],
            claim_cls_agreement_df=claim_tables["claim_target_model_agreement_classification"],
            claim_feature_impact_df=claim_tables["claim_feature_set_impact_summary"],
            figures_dir=figures_dir,
        )
        logger.info("publication overview figures written to %s", figures_dir)

        final_df = _fit_final_models(x_user, bundle.questionnaire, best_df, args, logger)
        final_df.to_csv(tables_dir / "final_models.csv", index=False)
        logger.info("final models table written to %s", tables_dir / "final_models.csv")

        shap_df = _run_final_shap(x_user, bundle.questionnaire, final_df, args, figures_dir)
        shap_df.to_csv(tables_dir / "final_explainability_shap.csv", index=False)
        logger.info("final explainability table written to %s", tables_dir / "final_explainability_shap.csv")
    except (ValueError, KeyError) as exc:
        logger.error("build-paper-artifacts FAILED: %s", exc)
        status = "error"
        error = str(exc)
        _write_run_manifest(
            command="build_paper_artifacts",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1
    logger.info(
        "paper artifacts completed | tables=%s figures=%s | includes permutation p-values and "
        "inference CI/statistical figures | "
        "shap.max_targets_default=%s",
        tables_dir,
        figures_dir,
        exp.shap.max_targets_default,
    )
    outputs.extend(
        [
            str(tables_dir / "estimation_regression.csv"),
            str(tables_dir / "estimation_classification.csv"),
            str(tables_dir / "estimation_best_configs.csv"),
            str(tables_dir / "permutation_regression_results.csv"),
            str(tables_dir / "permutation_classification_results.csv"),
            str(tables_dir / "regression_best_global_vs_target_specific.csv"),
            str(tables_dir / "classification_best_global_vs_target_specific.csv"),
            str(tables_dir / "inference_regression.csv"),
            str(tables_dir / "inference_classification.csv"),
            str(tables_dir / "questionnaire_responses.csv"),
            str(tables_dir / "claim_target_model_agreement_regression.csv"),
            str(tables_dir / "claim_target_model_agreement_classification.csv"),
            str(tables_dir / "claim_feature_set_impact_summary.csv"),
            str(tables_dir / "claim_target_predictability_profile.csv"),
            str(tables_dir / "final_models.csv"),
            str(tables_dir / "final_explainability_shap.csv"),
            str(figures_dir / "figure_questionnaire_boxplots.png"),
            str(figures_dir / "figure_questionnaire_intermetric_correlation.png"),
            str(figures_dir / "figure_claim_target_agreement_regression.png"),
            str(figures_dir / "figure_claim_target_agreement_classification.png"),
            str(figures_dir / "figure_claim_feature_set_impact.png"),
        ]
    )
    _write_run_manifest(
        command="build_paper_artifacts",
        args=args,
        start_utc=start_utc,
        elapsed_seconds=time.perf_counter() - start,
        status=status,
        outputs=sorted(set(outputs)),
        error=error,
    )
    return 0


def cmd_build_figures(args: argparse.Namespace, logger: object) -> int:
    start = time.perf_counter()
    start_utc = datetime.now(UTC)
    outputs: list[str] = []
    status = "ok"
    error: str | None = None
    from usability_teleop.viz.figures import (
        plot_classification_overview,
        plot_correlation_heatmap,
        plot_global_vs_target_specific_auc,
        plot_global_vs_target_specific_r2,
        plot_permutation_summary,
        plot_questionnaire_boxplots,
        plot_questionnaire_intermetric_correlation,
        plot_regression_overview,
    )
    from usability_teleop.viz.claim_figures import (
        plot_claim_feature_set_impact,
        plot_claim_target_agreement_classification,
        plot_claim_target_agreement_regression,
    )
    from usability_teleop.viz.inference_figures import (
        plot_inference_classification_ci,
        plot_inference_regression_ci,
    )

    try:
        tables_dir = Path(args.tables_dir).resolve()
        figures_dir = Path(args.figures_dir).resolve()
        runs_dir = Path(args.runs_dir).resolve()
        figures_dir.mkdir(parents=True, exist_ok=True)
        runs_dir.mkdir(parents=True, exist_ok=True)

        corr_df = _load_csv_or_warn(tables_dir / "correlation_results.csv", logger)
        reg_df = _load_csv_or_warn(tables_dir / "estimation_regression.csv", logger)
        cls_df = _load_csv_or_warn(tables_dir / "estimation_classification.csv", logger)
        reg_perm_df = _load_csv_or_warn(tables_dir / "permutation_regression_results.csv", logger)
        cls_perm_df = _load_csv_or_warn(tables_dir / "permutation_classification_results.csv", logger)
        comparison_df = _load_csv_or_warn(tables_dir / "regression_best_global_vs_target_specific.csv", logger)
        cls_comparison_df = _load_csv_or_warn(tables_dir / "classification_best_global_vs_target_specific.csv", logger)
        inf_reg_df = _load_csv_or_warn(tables_dir / "inference_regression.csv", logger)
        inf_cls_df = _load_csv_or_warn(tables_dir / "inference_classification.csv", logger)
        questionnaire_df = _load_csv_or_warn(tables_dir / "questionnaire_responses.csv", logger)
        claim_reg_df = _load_csv_or_warn(tables_dir / "claim_target_model_agreement_regression.csv", logger)
        claim_cls_df = _load_csv_or_warn(tables_dir / "claim_target_model_agreement_classification.csv", logger)
        claim_fs_df = _load_csv_or_warn(tables_dir / "claim_feature_set_impact_summary.csv", logger)

        built: list[str] = []
        skipped: list[str] = []

        def _mark_skip(fig_name: str, reason: str) -> None:
            logger.warning("figure skipped: %s (%s)", fig_name, reason)
            skipped.append(fig_name)

        if {"feature", "target", "pearson_r", "spearman_rho"}.issubset(corr_df.columns):
            if _run_plot(
                lambda df, out: plot_correlation_heatmap(df, out, "pearson"),
                figures_dir / "figure_correlation_heatmap_pearson.png",
                logger,
                corr_df,
            ):
                built.append("figure_correlation_heatmap_pearson.png")
            else:
                skipped.append("figure_correlation_heatmap_pearson.png")
            if _run_plot(
                lambda df, out: plot_correlation_heatmap(df, out, "spearman"),
                figures_dir / "figure_correlation_heatmap_spearman.png",
                logger,
                corr_df,
            ):
                built.append("figure_correlation_heatmap_spearman.png")
            else:
                skipped.append("figure_correlation_heatmap_spearman.png")
        else:
            _mark_skip("figure_correlation_heatmap_pearson.png", "missing correlation columns")
            _mark_skip("figure_correlation_heatmap_spearman.png", "missing correlation columns")

        if _run_plot(plot_regression_overview, figures_dir / "figure_regression_overview.png", logger, reg_df):
            built.append("figure_regression_overview.png")
        else:
            skipped.append("figure_regression_overview.png")

        if _run_plot(plot_classification_overview, figures_dir / "figure_classification_overview.png", logger, cls_df):
            built.append("figure_classification_overview.png")
        else:
            skipped.append("figure_classification_overview.png")

        if _run_plot(
            plot_permutation_summary,
            figures_dir / "figure_permutation_pvalues.png",
            logger,
            reg_perm_df,
            cls_perm_df,
        ):
            built.append("figure_permutation_pvalues.png")
        else:
            skipped.append("figure_permutation_pvalues.png")

        if _run_plot(
            plot_global_vs_target_specific_r2,
            figures_dir / "figure_regression_global_vs_target_specific.png",
            logger,
            comparison_df,
        ):
            built.append("figure_regression_global_vs_target_specific.png")
        else:
            skipped.append("figure_regression_global_vs_target_specific.png")

        if _run_plot(
            plot_global_vs_target_specific_auc,
            figures_dir / "figure_classification_global_vs_target_specific.png",
            logger,
            cls_comparison_df,
        ):
            built.append("figure_classification_global_vs_target_specific.png")
        else:
            skipped.append("figure_classification_global_vs_target_specific.png")

        if _run_plot(plot_inference_regression_ci, figures_dir / "figure_inference_regression_ci.png", logger, inf_reg_df):
            built.append("figure_inference_regression_ci.png")
        else:
            skipped.append("figure_inference_regression_ci.png")

        if _run_plot(
            plot_inference_classification_ci,
            figures_dir / "figure_inference_classification_ci.png",
            logger,
            inf_cls_df,
        ):
            built.append("figure_inference_classification_ci.png")
        else:
            skipped.append("figure_inference_classification_ci.png")

        if _run_plot(
            plot_questionnaire_boxplots,
            figures_dir / "figure_questionnaire_boxplots.png",
            logger,
            questionnaire_df,
        ):
            built.append("figure_questionnaire_boxplots.png")
        else:
            skipped.append("figure_questionnaire_boxplots.png")

        if _run_plot(
            plot_questionnaire_intermetric_correlation,
            figures_dir / "figure_questionnaire_intermetric_correlation.png",
            logger,
            questionnaire_df,
        ):
            built.append("figure_questionnaire_intermetric_correlation.png")
        else:
            skipped.append("figure_questionnaire_intermetric_correlation.png")

        if _run_plot(
            plot_claim_target_agreement_regression,
            figures_dir / "figure_claim_target_agreement_regression.png",
            logger,
            claim_reg_df,
        ):
            built.append("figure_claim_target_agreement_regression.png")
        else:
            skipped.append("figure_claim_target_agreement_regression.png")

        if _run_plot(
            plot_claim_target_agreement_classification,
            figures_dir / "figure_claim_target_agreement_classification.png",
            logger,
            claim_cls_df,
        ):
            built.append("figure_claim_target_agreement_classification.png")
        else:
            skipped.append("figure_claim_target_agreement_classification.png")

        if _run_plot(
            plot_claim_feature_set_impact,
            figures_dir / "figure_claim_feature_set_impact.png",
            logger,
            claim_fs_df,
        ):
            built.append("figure_claim_feature_set_impact.png")
        else:
            skipped.append("figure_claim_feature_set_impact.png")

        ab_built, ab_skipped = _build_ablation_figures_from_tables(tables_dir, figures_dir, logger)
        built.extend(ab_built)
        skipped.extend(ab_skipped)

        report_path = runs_dir / "build_figures_report.json"
        report = {
            "tables_dir": str(tables_dir),
            "figures_dir": str(figures_dir),
            "built_figures": built,
            "skipped_figures": skipped,
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info(
            "build-figures completed | built=%s skipped=%s report=%s",
            len(built),
            len(skipped),
            report_path,
        )
        outputs = [str(figures_dir / name) for name in built] + [str(report_path)]
    except Exception as exc:
        status = "error"
        error = str(exc)
        logger.error("build-figures FAILED: %s", exc)
        return 1
    finally:
        _write_run_manifest(
            command="build_figures",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
    return 0


def _build_ablation_figures_from_tables(
    tables_dir: Path,
    figures_dir: Path,
    logger: object,
) -> tuple[list[str], list[str]]:
    from usability_teleop.viz.study_figures import (
        plot_study_delta_heatmap,
        plot_study_stage_summary,
        plot_study_target_distributions,
    )

    summary_df = _load_csv_or_warn(tables_dir / "ablation_summary.csv", logger)
    breakdown_df = _load_csv_or_warn(tables_dir / "ablation_breakdown.csv", logger)
    target_dist_df = _load_csv_or_warn(tables_dir / "ablation_target_distributions.csv", logger)

    built: list[str] = []
    skipped: list[str] = []
    figure_specs: list[tuple[str, Callable[..., None], tuple[Any, ...]]] = [
        ("figure_ablation_stage_summary.png", plot_study_stage_summary, (summary_df,)),
        ("figure_ablation_delta_heatmap.png", plot_study_delta_heatmap, (breakdown_df,)),
        ("figure_ablation_target_distributions.png", plot_study_target_distributions, (target_dist_df,)),
    ]
    for fig_name, plot_fn, plot_args in figure_specs:
        out = figures_dir / fig_name
        if _run_plot(plot_fn, out, logger, *plot_args):
            built.append(fig_name)
        else:
            skipped.append(fig_name)
    return built, skipped


def cmd_run_ablation(args: argparse.Namespace, logger: object) -> int:
    start = time.perf_counter()
    start_utc = datetime.now(UTC)
    outputs: list[str] = []
    status = "ok"
    error: str | None = None
    from usability_teleop.analysis import build_target_distribution_table, run_ablation_study

    source_dir = Path(args.data_dir).resolve()
    tables_dir = Path(args.tables_dir).resolve()
    tables_dir.mkdir(parents=True, exist_ok=True)
    try:
        bundle, x_user = prepare_aligned_inputs(source_dir)
    except DataValidationError as exc:
        logger.error("run-ablation FAILED: %s", exc)
        status = "error"
        error = str(exc)
        _write_run_manifest(
            command="run_ablation",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1

    exp = resolve_experiment_config(args.experiment_config)
    models_config = _resolve_models_config(getattr(args, "models_config", None))
    y_reg = prepare_targets(bundle.questionnaire, "regression")
    y_cls = prepare_targets(bundle.questionnaire, "classification")
    try:
        topk_values = sorted(
            {
                int(tok.strip())
                for tok in str(args.top_k_per_axis).split(",")
                if tok.strip()
            }
        )
    except ValueError:
        logger.error("run-ablation FAILED: invalid --top-k-per-axis=%s", args.top_k_per_axis)
        status = "error"
        error = f"invalid --top-k-per-axis={args.top_k_per_axis}"
        _write_run_manifest(
            command="run_ablation",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1
    if not topk_values or any(v <= 0 for v in topk_values):
        logger.error("run-ablation FAILED: --top-k-per-axis must contain positive integers")
        status = "error"
        error = "--top-k-per-axis must contain positive integers"
        _write_run_manifest(
            command="run_ablation",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1
    logger.info(
        "run-ablation starting | models_config=%s max_models=%s max_feature_sets=%s num_workers=%s top_k_per_axis=%s",
        models_config if models_config is not None else "default(models_full.yaml)",
        args.max_models,
        args.max_feature_sets,
        args.num_workers,
        topk_values,
    )
    try:
        study_outputs = run_ablation_study(
            x_base=x_user,
            y_reg=y_reg,
            y_cls=y_cls,
            max_models=args.max_models,
            max_feature_sets=args.max_feature_sets,
            topk_values=topk_values,
            models_config=models_config,
            seed=args.seed,
            workers=args.num_workers,
            tuning_regression_scoring=exp.tuning.regression_scoring,
            tuning_classification_scoring=exp.tuning.classification_scoring,
            inner_regression_splits=exp.cv.regression_inner_max_splits,
            inner_classification_splits=exp.cv.classification_inner_max_splits,
            inner_shuffle=exp.cv.inner_shuffle,
            inner_seed=exp.cv.inner_random_seed,
            logger=logger,
        )
    except (ValueError, KeyError) as exc:
        logger.error("run-ablation FAILED: %s", exc)
        status = "error"
        error = str(exc)
        _write_run_manifest(
            command="run_ablation",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
        return 1

    target_dist_df = build_target_distribution_table(y_reg, y_cls)
    summary_path = tables_dir / "ablation_summary.csv"
    breakdown_path = tables_dir / "ablation_breakdown.csv"
    filter_path = tables_dir / "ablation_feature_filter_summary.csv"
    dist_path = tables_dir / "ablation_target_distributions.csv"
    study_outputs.summary.to_csv(summary_path, index=False)
    study_outputs.breakdown.to_csv(breakdown_path, index=False)
    study_outputs.feature_filter_summary.to_csv(filter_path, index=False)
    target_dist_df.to_csv(dist_path, index=False)
    outputs.extend([str(summary_path), str(breakdown_path), str(filter_path), str(dist_path)])
    logger.info(
        "ablation tables written to %s | summary_rows=%s breakdown_rows=%s filter_rows=%s",
        tables_dir,
        len(study_outputs.summary),
        len(study_outputs.breakdown),
        len(study_outputs.feature_filter_summary),
    )
    _write_run_manifest(
        command="run_ablation",
        args=args,
        start_utc=start_utc,
        elapsed_seconds=time.perf_counter() - start,
        status=status,
        outputs=outputs,
        error=error,
    )
    return 0


def cmd_build_ablation_artifacts(args: argparse.Namespace, logger: object) -> int:
    start = time.perf_counter()
    start_utc = datetime.now(UTC)
    outputs: list[str] = []
    status = "ok"
    error: str | None = None
    tables_dir = Path(args.tables_dir).resolve()
    figures_dir = Path(args.figures_dir).resolve()
    runs_dir = Path(args.runs_dir).resolve()
    try:
        rc_tables = cmd_run_ablation(args, logger)
        if rc_tables != 0:
            status = "error"
            error = "run-ablation failed inside build-ablation-artifacts"
            return 1
        rc_figures = cmd_build_ablation_figures(args, logger)
        if rc_figures != 0:
            status = "error"
            error = "build-ablation-figures failed inside build-ablation-artifacts"
            return 1
        outputs.extend(
            [
                str(tables_dir / "ablation_summary.csv"),
                str(tables_dir / "ablation_breakdown.csv"),
                str(tables_dir / "ablation_feature_filter_summary.csv"),
                str(tables_dir / "ablation_target_distributions.csv"),
                str(figures_dir / "figure_ablation_stage_summary.png"),
                str(figures_dir / "figure_ablation_delta_heatmap.png"),
                str(figures_dir / "figure_ablation_target_distributions.png"),
                str(runs_dir / "build_ablation_figures_report.json"),
            ]
        )
        logger.info("build-ablation-artifacts completed | tables=%s figures=%s", tables_dir, figures_dir)
    except Exception as exc:
        status = "error"
        error = str(exc)
        logger.error("build-ablation-artifacts FAILED: %s", exc)
        return 1
    finally:
        _write_run_manifest(
            command="build_ablation_artifacts",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=sorted(set(outputs)),
            error=error,
        )
    return 0


def cmd_build_ablation_figures(args: argparse.Namespace, logger: object) -> int:
    start = time.perf_counter()
    start_utc = datetime.now(UTC)
    outputs: list[str] = []
    status = "ok"
    error: str | None = None
    try:
        tables_dir = Path(args.tables_dir).resolve()
        figures_dir = Path(args.figures_dir).resolve()
        runs_dir = Path(args.runs_dir).resolve()
        figures_dir.mkdir(parents=True, exist_ok=True)
        runs_dir.mkdir(parents=True, exist_ok=True)
        built, skipped = _build_ablation_figures_from_tables(tables_dir, figures_dir, logger)
        report_path = runs_dir / "build_ablation_figures_report.json"
        report = {
            "tables_dir": str(tables_dir),
            "figures_dir": str(figures_dir),
            "built_figures": built,
            "skipped_figures": skipped,
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info(
            "build-ablation-figures completed | built=%s skipped=%s report=%s",
            len(built),
            len(skipped),
            report_path,
        )
        outputs = [str(figures_dir / name) for name in built] + [str(report_path)]
    except Exception as exc:
        status = "error"
        error = str(exc)
        logger.error("build-ablation-figures FAILED: %s", exc)
        return 1
    finally:
        _write_run_manifest(
            command="build_ablation_figures",
            args=args,
            start_utc=start_utc,
            elapsed_seconds=time.perf_counter() - start,
            status=status,
            outputs=outputs,
            error=error,
        )
    return 0
