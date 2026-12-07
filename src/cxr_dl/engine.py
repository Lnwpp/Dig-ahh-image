"""Reproducible training, early stopping, and 5-crop inference engine."""

from __future__ import annotations

import copy
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import CLASSES, PRED_COLUMNS, PROB_COLUMNS, SEED, TrainConfig
from .data import build_dataloaders
from .evaluate import (
    compute_classification_metrics,
    compute_severity_breakdown,
    validate_and_save_predictions,
)
from .model import build_resnet18


def seed_everything(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def predict_probs(
    model: nn.Module,
    inputs: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run forward pass supporting standard 4D (B,3,H,W) and 5D FiveCrop (B,N,3,H,W) batches.

    Returns:
        probs: Tensor of shape (B, num_classes) summing to 1 along dim=-1.
        logits_for_loss: Tensor of shape (B, num_classes) suitable for CrossEntropyLoss.
    """
    if inputs.ndim == 4:
        logits = model(inputs.to(device))
        probs = F.softmax(logits, dim=-1)
        return probs, logits

    if inputs.ndim == 5:
        batch_size, n_crops, channels, height, width = inputs.shape
        flat_inputs = inputs.view(batch_size * n_crops, channels, height, width).to(device)
        flat_logits = model(flat_inputs)
        crop_probs = F.softmax(flat_logits, dim=-1).view(batch_size, n_crops, -1)
        probs = crop_probs.mean(dim=1)
        # Log of mean probabilities acts as log-likelihood for NLLLoss / reporting consistency.
        mean_logits = flat_logits.view(batch_size, n_crops, -1).mean(dim=1)
        return probs, mean_logits

    raise ValueError(f"Expected 4D or 5D input tensor, got shape {tuple(inputs.shape)}")


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, float], pd.DataFrame]:
    """Evaluate model on a val/test DataLoader and assemble prediction DataFrame."""
    model.eval()
    total_loss = 0.0
    total_samples = 0

    records: list[dict[str, Any]] = []
    all_probs: list[np.ndarray] = []
    all_true: list[str] = []
    all_pred: list[str] = []

    for inputs, targets, meta in loader:
        targets = targets.to(device)
        probs, logits = predict_probs(model, inputs, device)

        if inputs.ndim == 5:
            loss = F.nll_loss(torch.log(probs.clamp_min(1e-8)), targets)
        else:
            loss = criterion(logits, targets)

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        probs_np = probs.cpu().numpy()
        pred_indices = probs_np.argmax(axis=1)

        all_probs.append(probs_np)
        for i in range(batch_size):
            true_lbl = str(meta["true"][i])
            pred_lbl = CLASSES[int(pred_indices[i])]
            all_true.append(true_lbl)
            all_pred.append(pred_lbl)

            row: dict[str, Any] = {
                "path": str(meta["path"][i]),
                "true": true_lbl,
                "pred": pred_lbl,
            }
            for cls_idx, prob_col in enumerate(PROB_COLUMNS):
                row[prob_col] = float(probs_np[i, cls_idx])
            records.append(row)

    avg_loss = total_loss / max(1, total_samples)
    prob_matrix = np.vstack(all_probs) if all_probs else np.empty((0, len(CLASSES)))
    metrics = compute_classification_metrics(all_true, all_pred, prob_matrix)
    pred_df = pd.DataFrame(records, columns=list(PRED_COLUMNS))
    return avg_loss, metrics, pred_df


def train_model(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    config: TrainConfig,
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[nn.Module, pd.DataFrame, dict[str, Any]]:
    """Train ResNet18 with CrossEntropy, Adam, and early stopping on `val macro-F1`."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_f1 = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    best_state = copy.deepcopy(model.state_dict())
    history_rows: list[dict[str, Any]] = []

    for epoch in range(1, config.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        total_train = 0

        for inputs, targets, _ in loaders["train"]:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            bs = targets.size(0)
            running_loss += float(loss.item()) * bs
            running_correct += int((logits.argmax(dim=1) == targets).sum().item())
            total_train += bs

        train_loss = running_loss / max(1, total_train)
        train_acc = running_correct / max(1, total_train)

        val_loss, val_metrics, _ = evaluate_loader(model, loaders["val"], criterion, device)
        val_f1 = val_metrics["macro_f1"]

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_metrics["accuracy"],
                "val_macro_f1": val_f1,
                "val_auc_ovr": val_metrics["auc_ovr"],
            }
        )

        improved = val_f1 > best_val_f1
        elapsed = time.perf_counter() - t0
        print(
            f"[{config.model_name}] Epoch {epoch:02d}/{config.epochs} ({elapsed:.1f}s) | "
            f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} macro_f1={val_f1:.4f} auc={val_metrics['auc_ovr']:.4f}"
            f"{' *best' if improved else ''}",
            flush=True,
        )

        if improved:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_without_improve = 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "model_name": config.model_name,
                    "epoch": epoch,
                    "val_macro_f1": best_val_f1,
                    "classes": list(CLASSES),
                    "seed": config.seed,
                    "config": config.__dict__,
                    "model_state_dict": best_state,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= config.patience:
                print(f"[{config.model_name}] Early stopping at epoch {epoch} (best epoch {best_epoch}).", flush=True)
                break

    model.load_state_dict(best_state)
    history_df = pd.DataFrame(history_rows)
    summary = {
        "model_name": config.model_name,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "epochs_ran": len(history_rows),
        "checkpoint_path": str(checkpoint_path),
    }
    return model, history_df, summary


def run_experiment(
    data_root: Path,
    config: TrainConfig,
    device: torch.device | None = None,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Execute full train -> checkpoint -> test evaluation -> CSV export for M2 or M3."""
    data_root = Path(data_root)
    target_root = Path(output_root) if output_root is not None else data_root
    seed_everything(config.seed)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaders, labels_df = build_dataloaders(
        data_root=data_root,
        model_name=config.model_name,
        batch_size=config.batch_size,
        img_size=config.img_size,
        num_workers=config.num_workers,
        seed=config.seed,
        pin_memory=(device.type == "cuda"),
    )

    model = build_resnet18(num_classes=len(CLASSES), pretrained=config.pretrained).to(device)
    checkpoint_path = target_root / "checkpoints" / f"{config.model_name}_best.pt"
    results_dir = target_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    model, history_df, train_summary = train_model(
        model=model,
        loaders=loaders,
        config=config,
        checkpoint_path=checkpoint_path,
        device=device,
    )
    history_df.to_csv(results_dir / f"{config.model_name}_history.csv", index=False)

    criterion = nn.CrossEntropyLoss()
    test_loss, test_metrics, test_pred_df = evaluate_loader(model, loaders["test"], criterion, device)

    test_paths = labels_df.loc[labels_df["split"] == "test", "path"].astype(str).tolist()
    pred_csv_path = validate_and_save_predictions(
        test_pred_df,
        out_path=results_dir / f"{config.model_name}_test_pred.csv",
        expected_paths=test_paths,
    )

    severity_df = compute_severity_breakdown(test_pred_df, labels_df)
    severity_df.to_csv(results_dir / f"{config.model_name}_severity_breakdown.csv", index=False)

    return {
        "model_name": config.model_name,
        "device": str(device),
        "train_summary": train_summary,
        "history": history_df,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "test_predictions": test_pred_df,
        "pred_csv_path": str(pred_csv_path),
        "severity_breakdown": severity_df,
    }
