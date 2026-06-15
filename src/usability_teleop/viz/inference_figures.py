"""Figure builders for inference bundle outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from usability_teleop.viz.theme import apply_publication_theme


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_inference_regression_ci(inf_reg_df: pd.DataFrame, output_path: Path) -> None:
    """Point-range plot for regression R2 with bootstrap CI per target."""
    apply_publication_theme()
    if inf_reg_df.empty:
        return
    plot_df = inf_reg_df.sort_values("r2_observed", ascending=True).copy()
    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(plot_df) + 1.5)))
    ax.hlines(plot_df["target"], plot_df["r2_ci_low"], plot_df["r2_ci_high"], color="#9ca3af", linewidth=2)
    ax.scatter(plot_df["r2_observed"], plot_df["target"], c="#2563eb", s=52, zorder=3)
    ax.axvline(0.0, color="#1f2937", linestyle="--", linewidth=1)
    ax.set_title("Inference: Regression R2 with 95% Bootstrap CI")
    ax.set_xlabel("R2")
    ax.set_ylabel("Target")
    _save(fig, output_path)


def plot_inference_classification_ci(inf_cls_df: pd.DataFrame, output_path: Path) -> None:
    """Point-range plot for classification AUC with bootstrap CI per target."""
    apply_publication_theme()
    if inf_cls_df.empty:
        return
    plot_df = inf_cls_df.sort_values("auc_observed", ascending=True).copy()
    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(plot_df) + 1.5)))
    ax.hlines(plot_df["target"], plot_df["auc_ci_low"], plot_df["auc_ci_high"], color="#9ca3af", linewidth=2)
    ax.scatter(plot_df["auc_observed"], plot_df["target"], c="#2563eb", s=52, zorder=3)
    ax.axvline(0.5, color="#1f2937", linestyle="--", linewidth=1)
    ax.set_title("Inference: Classification AUC with 95% Bootstrap CI")
    ax.set_xlabel("AUC")
    ax.set_ylabel("Target")
    _save(fig, output_path)
