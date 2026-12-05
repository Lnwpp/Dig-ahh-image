"""Evaluation metrics, severity breakdown, and team-contract CSV export."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .config import CLASSES, CLASS_TO_IDX, PRED_COLUMNS, PROB_COLUMNS


def compute_classification_metrics(
    y_true: Iterable[str],
    y_pred: Iterable[str],
    y_prob: np.ndarray,
) -> dict[str, float]:
    """Compute Accuracy, Macro Precision/Recall/F1, and One-vs-Rest ROC-AUC."""
    y_true_list = list(y_true)
    y_pred_list = list(y_pred)
    labels = list(CLASSES)

    acc = float(accuracy_score(y_true_list, y_pred_list))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true_list,
        y_pred_list,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    y_true_idx = np.array([CLASS_TO_IDX[lbl] for lbl in y_true_list])
    present_classes = np.unique(y_true_idx)
    if len(present_classes) == len(CLASSES):
        auc_ovr = float(
            roc_auc_score(
                y_true_idx,
                y_prob,
                multi_class="ovr",
                average="macro",
                labels=list(range(len(CLASSES))),
            )
        )
    elif len(present_classes) >= 2:
        # Handle tiny synthetic test splits where not every class appears.
        per_class_aucs = []
        for cls_idx in present_classes:
            binary_true = (y_true_idx == cls_idx).astype(int)
            per_class_aucs.append(float(roc_auc_score(binary_true, y_prob[:, cls_idx])))
        auc_ovr = float(np.mean(per_class_aucs))
    else:
        auc_ovr = float("nan")

    return {
        "accuracy": acc,
        "macro_precision": float(prec),
        "macro_recall": float(rec),
        "macro_f1": float(f1),
        "auc_ovr": auc_ovr,
    }


def compute_per_class_report(df_pred: pd.DataFrame) -> pd.DataFrame:
    """Return per-class Precision, Recall, F1, and support as a DataFrame."""
    report = classification_report(
        df_pred["true"],
        df_pred["pred"],
        labels=list(CLASSES),
        output_dict=True,
        zero_division=0,
    )
    rows = []
    for cls in CLASSES:
        stats = report[cls]
        rows.append(
            {
                "class": cls,
                "precision": float(stats["precision"]),
                "recall": float(stats["recall"]),
                "f1": float(stats["f1-score"]),
                "support": int(stats["support"]),
            }
        )
    return pd.DataFrame(rows)


def compute_confusion_matrix_df(df_pred: pd.DataFrame) -> pd.DataFrame:
    """Return confusion matrix indexed by true class and columned by predicted class."""
    cm = confusion_matrix(df_pred["true"], df_pred["pred"], labels=list(CLASSES))
    return pd.DataFrame(cm, index=list(CLASSES), columns=list(CLASSES))


def compute_severity_breakdown(df_pred: pd.DataFrame, df_labels: pd.DataFrame) -> pd.DataFrame:
    """Break down accuracy by `(true label, severity level)` and overall by `level`."""
    merged = df_pred.merge(df_labels[["path", "level"]], on="path", how="left")
    merged["correct"] = merged["true"] == merged["pred"]

    grouped = (
        merged.groupby(["true", "level"], as_index=False)
        .agg(count=("correct", "size"), accuracy=("correct", "mean"))
        .sort_values(["true", "level"])
    )
    return grouped.reset_index(drop=True)


def validate_and_save_predictions(
    df_pred: pd.DataFrame,
    out_path: Path,
    expected_paths: Iterable[str] | None = None,
) -> Path:
    """Validate `<model>_test_pred.csv` against the team contract and write to disk."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    missing_cols = [col for col in PRED_COLUMNS if col not in df_pred.columns]
    if missing_cols:
        raise ValueError(f"Prediction DataFrame missing required columns: {missing_cols}")

    ordered = df_pred[list(PRED_COLUMNS)].copy()

    for col in ("true", "pred"):
        invalid = set(ordered[col].unique()) - set(CLASSES)
        if invalid:
            raise ValueError(f"Invalid label(s) in column '{col}': {sorted(invalid)}")

    probs = ordered[list(PROB_COLUMNS)].to_numpy(dtype=float)
    if np.any(np.isnan(probs)) or np.any(probs < -1e-6) or np.any(probs > 1.0 + 1e-6):
        raise ValueError("Probability columns contain NaN or out-of-range values.")

    row_sums = probs.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-3):
        raise ValueError(f"Predicted probability rows do not sum to 1.0 (min={row_sums.min()}, max={row_sums.max()}).")

    if expected_paths is not None:
        expected_list = list(expected_paths)
        if list(ordered["path"]) != expected_list:
            raise ValueError("Prediction paths do not match expected test split order.")

    ordered.to_csv(out_path, index=False)
    return out_path
