"""CLI script to train, evaluate, and plot ResNet18 M2/M3 models."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cxr_dl.config import SEED, TrainConfig
from cxr_dl.engine import run_experiment
from cxr_dl.visualize import generate_all_figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Part C Deep Learning models (M2, M3).")
    parser.add_argument("--data-root", type=Path, default=Path("mock_cxr"))
    parser.add_argument("--models", nargs="+", choices=["M2", "M3"], default=["M2", "M3"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable IMAGENET1K_V1 download for offline tests.")
    args = parser.parse_args()

    results_by_model = {}
    summary_rows = []

    for model_name in args.models:
        cfg = TrainConfig(
            model_name=model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            num_workers=args.num_workers,
            pretrained=not args.no_pretrained,
            seed=args.seed,
        )
        print(f"\n=== Running {model_name} (pretrained={cfg.pretrained}, epochs={cfg.epochs}) ===")
        res = run_experiment(data_root=args.data_root, config=cfg)
        results_by_model[model_name] = res

        metrics = res["test_metrics"]
        summary_rows.append(
            {
                "model": model_name,
                "best_epoch": res["train_summary"]["best_epoch"],
                "best_val_macro_f1": res["train_summary"]["best_val_macro_f1"],
                **metrics,
            }
        )
        print(
            f"[{model_name}] Test Acc={metrics['accuracy']:.4f} | "
            f"Macro-P={metrics['macro_precision']:.4f} | Macro-R={metrics['macro_recall']:.4f} | "
            f"Macro-F1={metrics['macro_f1']:.4f} | AUC-OVR={metrics['auc_ovr']:.4f}"
        )
        print(f"[{model_name}] Saved predictions -> {res['pred_csv_path']}")

    results_dir = args.data_root / "results"
    summary_df = pd.DataFrame(summary_rows)
    summary_path = results_dir / "dl_metrics_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    figures = generate_all_figures(results_by_model, results_dir / "figures")
    print(f"\nSaved metrics summary -> {summary_path}")
    for fig_path in figures:
        print(f"Saved figure -> {fig_path}")


if __name__ == "__main__":
    main()
