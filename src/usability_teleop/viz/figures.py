"""Publication-quality figure builders from result tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from usability_teleop.viz.theme import (
    NEUTRAL_DARK,
    NEUTRAL_MID,
    PRIMARY_BLUE,
    PRIMARY_RED,
    apply_publication_theme,
)

NEGATIVE_TARGETS = {
    "physical_demand",
    "mental_demand",
    "temporal_demand",
    "effort",
    "frustration",
}


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(
    correlation_df: pd.DataFrame,
    output_path: Path,
    metric: str = "pearson",
    top_n: int = 20,
) -> None:
    """Plot correlation heatmap for top joint-highlighted feature-target pairs."""
    apply_publication_theme()
    metric_name = metric.strip().lower()
    metric_col = "pearson_r" if metric_name == "pearson" else "spearman_rho"
    if metric_col not in correlation_df.columns:
        return
    if "joint_highlight" in correlation_df.columns:
        highlights = correlation_df[correlation_df["joint_highlight"]].copy()
    elif {"pearson_highlight", "spearman_highlight"}.issubset(correlation_df.columns):
        highlights = correlation_df[
            correlation_df["pearson_highlight"].astype(bool) & correlation_df["spearman_highlight"].astype(bool)
        ].copy()
    else:
        highlights = pd.DataFrame()
    if highlights.empty:
        return

    top_features = (
        highlights.assign(abs_corr=highlights[metric_col].abs())
        .dropna(subset=["abs_corr"])
        .sort_values("abs_corr", ascending=False)
        .drop_duplicates("feature")
        .head(top_n)["feature"]
        .tolist()
    )
    if not top_features:
        return

    matrix = (
        correlation_df[correlation_df["feature"].isin(top_features)]
        .pivot(index="feature", columns="target", values=metric_col)
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(10, max(6, len(matrix) * 0.2)))
    sns.heatmap(matrix, cmap="RdBu_r", center=0.0, ax=ax)
    if metric_name == "pearson":
        ax.set_title("Top Joint-Highlighted Pearson Correlations")
    else:
        ax.set_title("Top Joint-Highlighted Spearman Correlations")
    _save(fig, output_path)


def plot_regression_overview(regression_global_df: pd.DataFrame, output_path: Path, top_k: int = 10) -> None:
    """Symmetric overview: global top configs + best per-target regression R2."""
    apply_publication_theme()
    data = regression_global_df.copy()
    if data.empty:
        return

    global_df = pd.DataFrame()
    if {"model", "feature_set", "r2"}.issubset(data.columns):
        global_df = (
            data.groupby(["model", "feature_set"], as_index=False)["r2"]
            .mean()
            .rename(columns={"r2": "r2_mean"})
            .sort_values("r2_mean", ascending=False)
            .head(top_k)
        )
    elif {"model", "feature_set", "r2_mean"}.issubset(data.columns):
        global_df = data.sort_values("r2_mean", ascending=False).head(top_k).copy()
    if not global_df.empty:
        global_df["label"] = global_df["model"] + " | " + global_df["feature_set"]

    best_target = pd.DataFrame()
    if {"target", "r2"}.issubset(data.columns):
        best_target = data.sort_values(["target", "r2"], ascending=[True, False]).groupby("target", as_index=False).head(1)

    n_panels = int(not global_df.empty) + int(not best_target.empty)
    if n_panels == 0:
        return
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]
    panel_idx = 0
    if not global_df.empty:
        ax0 = axes[panel_idx]
        panel_idx += 1
        sns.barplot(data=global_df, x="r2_mean", y="label", color=PRIMARY_BLUE, ax=ax0)
        ax0.axvline(0.0, color=NEUTRAL_DARK, linestyle="--", linewidth=1)
        ax0.set_title("Global Top Configurations (Mean R2)")
        ax0.set_xlabel("Mean R2")
        ax0.set_ylabel("Configuration")
    if not best_target.empty:
        ax1 = axes[panel_idx]
        sns.barplot(data=best_target, x="r2", y="target", color=PRIMARY_RED, ax=ax1)
        ax1.axvline(0.0, color=NEUTRAL_DARK, linestyle="--", linewidth=1)
        ax1.set_title("Best Per-Target Regression R2")
        ax1.set_xlabel("R2")
        ax1.set_ylabel("Target")
    _save(fig, output_path)


def plot_classification_overview(classification_df: pd.DataFrame, output_path: Path) -> None:
    """Symmetric overview: global top configs + best per-target classification AUC."""
    apply_publication_theme()
    if "status" in classification_df.columns:
        valid = classification_df[classification_df["status"] == "ok"].copy()
    else:
        valid = classification_df.copy()
    if valid.empty:
        return

    global_df = pd.DataFrame()
    if {"model", "feature_set", "auc"}.issubset(valid.columns):
        global_df = (
            valid.groupby(["model", "feature_set"], as_index=False)["auc"]
            .mean()
            .rename(columns={"auc": "auc_mean"})
            .sort_values("auc_mean", ascending=False)
            .head(10)
        )
        global_df["label"] = global_df["model"] + " | " + global_df["feature_set"]

    best_target = pd.DataFrame()
    if {"target", "auc"}.issubset(valid.columns):
        best_target = valid.sort_values(["target", "auc"], ascending=[True, False]).groupby("target", as_index=False).head(1)

    n_panels = int(not global_df.empty) + int(not best_target.empty)
    if n_panels == 0:
        return
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]
    panel_idx = 0
    if not global_df.empty:
        ax0 = axes[panel_idx]
        panel_idx += 1
        sns.barplot(data=global_df, x="auc_mean", y="label", color=PRIMARY_BLUE, ax=ax0)
        ax0.axvline(0.5, color=NEUTRAL_DARK, linestyle=":", linewidth=1)
        ax0.set_title("Global Top Configurations (Mean AUC)")
        ax0.set_xlabel("Mean AUC")
        ax0.set_ylabel("Configuration")
    if not best_target.empty:
        ax1 = axes[panel_idx]
        sns.barplot(data=best_target, x="auc", y="target", color=PRIMARY_RED, ax=ax1)
        ax1.axvline(0.5, color=NEUTRAL_DARK, linestyle=":", linewidth=1)
        ax1.set_title("Best Per-Target Classification AUC")
        ax1.set_xlabel("AUC")
        ax1.set_ylabel("Target")
    _save(fig, output_path)


def plot_permutation_summary(
    perm_reg_df: pd.DataFrame | None,
    perm_cls_df: pd.DataFrame | None,
    output_path: Path,
) -> None:
    """Plot p-value summary for permutation tests."""
    apply_publication_theme()
    frames: list[pd.DataFrame] = []

    if perm_reg_df is not None and not perm_reg_df.empty:
        tmp = perm_reg_df[["target", "p_value"]].copy()
        tmp["track"] = "regression"
        frames.append(tmp)

    if perm_cls_df is not None and not perm_cls_df.empty:
        tmp = perm_cls_df[["target", "p_value"]].copy()
        tmp["track"] = "classification"
        frames.append(tmp)

    if not frames:
        return

    data = pd.concat(frames, ignore_index=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.scatterplot(data=data, x="p_value", y="target", hue="track", style="track", s=80, ax=ax)
    ax.axvline(0.05, color=PRIMARY_RED, linestyle="--", linewidth=1, label="alpha=0.05")
    ax.set_xlim(0.0, 1.02)
    ax.set_title("Permutation Test P-values")
    ax.set_xlabel("p-value")
    ax.set_ylabel("Target")
    leg = ax.get_legend()
    if leg is not None:
        leg.set_title("")
    _save(fig, output_path)


def plot_global_vs_target_specific_r2(comparison_df: pd.DataFrame, output_path: Path) -> None:
    """Dumbbell chart: best global vs best target-specific R2 per target."""
    apply_publication_theme()
    if comparison_df.empty:
        return
    plot_df = comparison_df.sort_values("delta_r2", ascending=False).copy()
    fig_height = max(4, 0.4 * len(plot_df) + 1.5)
    fig, ax = plt.subplots(figsize=(10, fig_height))

    ax.hlines(
        y=plot_df["target"],
        xmin=plot_df["r2_global"],
        xmax=plot_df["r2_specific"],
        color=NEUTRAL_MID,
        linewidth=2,
    )
    ax.scatter(plot_df["r2_global"], plot_df["target"], color=PRIMARY_BLUE, s=45, label="Best global config")
    ax.scatter(plot_df["r2_specific"], plot_df["target"], color=PRIMARY_RED, s=45, label="Best per-target config")
    ax.axvline(0.0, color=NEUTRAL_DARK, linestyle="--", linewidth=1)
    ax.set_title("Per-Target R2: Best Global vs Best Target-Specific")
    ax.set_xlabel("R2")
    ax.set_ylabel("Target")
    ax.legend(loc="best")
    _save(fig, output_path)


def plot_global_vs_target_specific_auc(comparison_df: pd.DataFrame, output_path: Path) -> None:
    """Dumbbell chart: best global vs best target-specific AUC per target."""
    apply_publication_theme()
    if comparison_df.empty:
        return
    plot_df = comparison_df.sort_values("delta_auc", ascending=False).copy()
    fig_height = max(4, 0.4 * len(plot_df) + 1.5)
    fig, ax = plt.subplots(figsize=(10, fig_height))

    ax.hlines(
        y=plot_df["target"],
        xmin=plot_df["auc_global"],
        xmax=plot_df["auc_specific"],
        color=NEUTRAL_MID,
        linewidth=2,
    )
    ax.scatter(plot_df["auc_global"], plot_df["target"], color=PRIMARY_BLUE, s=45, label="Best global config")
    ax.scatter(plot_df["auc_specific"], plot_df["target"], color=PRIMARY_RED, s=45, label="Best per-target config")
    ax.axvline(0.5, color=NEUTRAL_DARK, linestyle="--", linewidth=1)
    ax.set_title("Per-Target AUC: Best Global vs Best Target-Specific")
    ax.set_xlabel("AUC")
    ax.set_ylabel("Target")
    ax.legend(loc="best")
    _save(fig, output_path)


def plot_questionnaire_boxplots(questionnaire_long_df: pd.DataFrame, output_path: Path) -> None:
    """Boxplots of questionnaire responses for each subjective metric."""
    apply_publication_theme()
    required = {"target", "response"}
    if questionnaire_long_df.empty or not required.issubset(questionnaire_long_df.columns):
        return
    plot_df = questionnaire_long_df.copy()
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.boxplot(data=plot_df, x="target", y="response", color=PRIMARY_BLUE, ax=ax)
    sns.stripplot(data=plot_df, x="target", y="response", color=NEUTRAL_DARK, alpha=0.65, size=3, ax=ax)
    ax.set_ylim(0.8, 5.2)
    ax.set_title("Questionnaire Response Distributions")
    ax.set_xlabel("Subjective Metric")
    ax.set_ylabel("Likert Response (1-5)")
    for label in ax.get_xticklabels():
        label.set_rotation(35)
        label.set_ha("right")
    _save(fig, output_path)


def plot_questionnaire_intermetric_correlation(questionnaire_long_df: pd.DataFrame, output_path: Path) -> None:
    """Pearson correlation heatmap among questionnaire metrics after inversion of negative targets."""
    apply_publication_theme()
    required = {"user_id", "target", "response"}
    if questionnaire_long_df.empty or not required.issubset(questionnaire_long_df.columns):
        return

    pivot = (
        questionnaire_long_df[["user_id", "target", "response"]]
        .copy()
        .pivot_table(index="user_id", columns="target", values="response", aggfunc="mean")
    )
    if pivot.empty:
        return

    for col in sorted(NEGATIVE_TARGETS):
        if col in pivot.columns:
            pivot[col] = 6 - pivot[col]

    preferred_order = [
        "physical_demand",
        "mental_demand",
        "temporal_demand",
        "effort",
        "frustration",
        "usability",
        "responsiveness",
        "realistic",
        "intuitive",
        "performance",
    ]
    ordered_cols = [col for col in preferred_order if col in pivot.columns] + [
        col for col in pivot.columns.tolist() if col not in preferred_order
    ]
    corr = pivot[ordered_cols].corr(method="pearson")
    if corr.empty:
        return

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    sns.heatmap(
        corr,
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        cmap="RdBu_r",
        annot=True,
        fmt=".2f",
        square=True,
        cbar_kws={"label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Inter-Metric Pearson Correlations (Inverted Workload Scales)")
    ax.set_xlabel("")
    ax.set_ylabel("")
    for label in ax.get_xticklabels():
        label.set_rotation(35)
        label.set_ha("right")
    _save(fig, output_path)
