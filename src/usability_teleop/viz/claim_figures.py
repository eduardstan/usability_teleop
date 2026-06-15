"""Figure builders for claim-support artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from usability_teleop.viz.theme import NEUTRAL_DARK, PRIMARY_BLUE, PRIMARY_RED, apply_publication_theme


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_claim_target_agreement_regression(df: pd.DataFrame, output_path: Path) -> None:
    """Target-wise regression model agreement via winner gap and model spread."""
    apply_publication_theme()
    required = {"target", "winner_gap_top1_top2", "std_across_models"}
    if df.empty or not required.issubset(df.columns):
        return
    plot_df = df.sort_values("winner_gap_top1_top2", ascending=False).copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4, 0.42 * len(plot_df) + 1.5)))
    sns.barplot(data=plot_df, x="winner_gap_top1_top2", y="target", color=PRIMARY_RED, ax=axes[0])
    axes[0].set_title("Regression Winner Gap (Top1-Top2 R2)")
    axes[0].set_xlabel("Gap in R2")
    axes[0].set_ylabel("Target")
    sns.barplot(data=plot_df, x="std_across_models", y="target", color=PRIMARY_BLUE, ax=axes[1])
    axes[1].set_title("Regression Model Spread by Target")
    axes[1].set_xlabel("Std of R2 Across Models")
    axes[1].set_ylabel("Target")
    _save(fig, output_path)


def plot_claim_target_agreement_classification(df: pd.DataFrame, output_path: Path) -> None:
    """Target-wise classification model agreement via winner gap and model spread."""
    apply_publication_theme()
    required = {"target", "winner_gap_top1_top2", "std_across_models"}
    if df.empty or not required.issubset(df.columns):
        return
    plot_df = df.sort_values("winner_gap_top1_top2", ascending=False).copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4, 0.42 * len(plot_df) + 1.5)))
    sns.barplot(data=plot_df, x="winner_gap_top1_top2", y="target", color=PRIMARY_RED, ax=axes[0])
    axes[0].set_title("Classification Winner Gap (Top1-Top2 AUC)")
    axes[0].set_xlabel("Gap in AUC")
    axes[0].set_ylabel("Target")
    sns.barplot(data=plot_df, x="std_across_models", y="target", color=PRIMARY_BLUE, ax=axes[1])
    axes[1].set_title("Classification Model Spread by Target")
    axes[1].set_xlabel("Std of AUC Across Models")
    axes[1].set_ylabel("Target")
    _save(fig, output_path)


def plot_claim_feature_set_impact(df: pd.DataFrame, output_path: Path) -> None:
    """Feature-set impact scatter: regression quality vs classification quality."""
    apply_publication_theme()
    required = {"feature_set", "reg_best_target_r2_mean", "cls_best_target_auc_mean"}
    if df.empty or not required.issubset(df.columns):
        return
    plot_df = df.copy()
    fig, ax = plt.subplots(figsize=(8.5, 6))
    sns.scatterplot(
        data=plot_df,
        x="reg_best_target_r2_mean",
        y="cls_best_target_auc_mean",
        s=85,
        color=PRIMARY_BLUE,
        ax=ax,
    )
    for row in plot_df.itertuples(index=False):
        ax.text(
            float(getattr(row, "reg_best_target_r2_mean")) + 0.002,
            float(getattr(row, "cls_best_target_auc_mean")) + 0.001,
            str(getattr(row, "feature_set")),
            fontsize=8,
            color=NEUTRAL_DARK,
        )
    ax.axvline(0.0, color=NEUTRAL_DARK, linestyle="--", linewidth=1)
    ax.axhline(0.5, color=NEUTRAL_DARK, linestyle=":", linewidth=1)
    ax.set_title("Feature-Set Impact Across Tracks")
    ax.set_xlabel("Regression Mean Best-Target R2")
    ax.set_ylabel("Classification Mean Best-Target AUC")
    _save(fig, output_path)

