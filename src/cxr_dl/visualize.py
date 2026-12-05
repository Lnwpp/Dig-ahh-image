"""Visualization helpers for Part C training curves, confusion matrices, and Slide Part 4/5."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .evaluate import compute_confusion_matrix_df


def plot_training_curves(
    histories: dict[str, pd.DataFrame],
    out_path: Path,
) -> Path:
    """Plot Train/Val Loss and Val Macro-F1 curves across epochs for M2 & M3."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    for model_name, df in histories.items():
        if df.empty:
            continue
        axes[0].plot(df["epoch"], df["train_loss"], linestyle="--", marker="o", markersize=4, label=f"{model_name} Train")
        axes[0].plot(df["epoch"], df["val_loss"], linestyle="-", marker="s", markersize=4, label=f"{model_name} Val")
        axes[1].plot(df["epoch"], df["val_macro_f1"], linestyle="-", marker="s", markersize=5, label=f"{model_name} Val Macro-F1")

    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Validation Macro-F1 (Early Stopping Criterion)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    df_pred: pd.DataFrame,
    title: str,
    out_path: Path,
) -> Path:
    """Plot confusion matrix with raw counts and row-normalized recall percentages."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cm_df = compute_confusion_matrix_df(df_pred)
    cm = cm_df.to_numpy(dtype=float)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm / row_sums

    annot = np.empty_like(cm, dtype=object)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            annot[r, c] = f"{int(cm[r, c])}\n({cm_norm[r, c] * 100:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=150)
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        xticklabels=cm_df.columns,
        yticklabels=cm_df.index,
        cbar_kws={"label": "Row-Normalized Recall"},
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_severity_breakdown(
    breakdowns: dict[str, pd.DataFrame],
    out_path: Path,
) -> Path:
    """Compare M2 vs M3 accuracy across degradation classes split by mild vs strong."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for model_name, df in breakdowns.items():
        degraded = df[df["level"].isin(["mild", "strong"])].copy()
        degraded["model"] = model_name
        degraded["class_level"] = degraded["true"] + "\n(" + degraded["level"] + ")"
        rows.append(degraded)

    if not rows:
        fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
        ax.text(0.5, 0.5, "No mild/strong rows found", ha="center", va="center")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return out_path

    combined = pd.concat(rows, ignore_index=True)
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    sns.barplot(
        data=combined,
        x="class_level",
        y="accuracy",
        hue="model",
        ax=ax,
    )
    ax.set_title("Test Accuracy by Degradation Type & Severity (M2 vs M3)")
    ax.set_xlabel("Degradation Class & Severity Level")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.08)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Model")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(results_by_model: dict[str, dict], figures_dir: Path) -> list[Path]:
    """Create training curves, confusion matrices, and severity breakdown plots."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    histories = {name: res["history"] for name, res in results_by_model.items()}
    generated.append(plot_training_curves(histories, figures_dir / "dl_training_curves.png"))

    for name, res in results_by_model.items():
        acc = res["test_metrics"]["accuracy"]
        f1 = res["test_metrics"]["macro_f1"]
        title = f"{name} Confusion Matrix (Acc={acc:.3f}, Macro-F1={f1:.3f})"
        generated.append(
            plot_confusion_matrix(
                res["test_predictions"],
                title=title,
                out_path=figures_dir / f"{name}_confusion_matrix.png",
            )
        )

    breakdowns = {name: res["severity_breakdown"] for name, res in results_by_model.items()}
    generated.append(plot_severity_breakdown(breakdowns, figures_dir / "dl_severity_breakdown.png"))
    return generated
