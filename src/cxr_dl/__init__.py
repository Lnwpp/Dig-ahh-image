"""Core Deep Learning package for Chest X-ray Quality Classification (Part C)."""

from .config import CLASSES, CLASS_TO_IDX, PRED_COLUMNS, PROB_COLUMNS, SEED, TrainConfig
from .data import CXRQualityDataset, build_dataloaders, build_transforms, load_and_validate_labels
from .engine import evaluate_loader, run_experiment, seed_everything, train_model
from .evaluate import (
    compute_classification_metrics,
    compute_severity_breakdown,
    validate_and_save_predictions,
)
from .mock_data import generate_mock_dataset
from .model import build_resnet18, get_architecture_summary
from .shenzhen_sandbox import compute_ssim_gray, fetch_shenzhen_filenames, prepare_shenzhen_sandbox
from .visualize import generate_all_figures

__all__ = [
    "CLASSES",
    "CLASS_TO_IDX",
    "CXRQualityDataset",
    "PRED_COLUMNS",
    "PROB_COLUMNS",
    "SEED",
    "TrainConfig",
    "build_dataloaders",
    "build_resnet18",
    "build_transforms",
    "compute_classification_metrics",
    "compute_severity_breakdown",
    "compute_ssim_gray",
    "evaluate_loader",
    "fetch_shenzhen_filenames",
    "generate_all_figures",
    "generate_mock_dataset",
    "get_architecture_summary",
    "load_and_validate_labels",
    "prepare_shenzhen_sandbox",
    "run_experiment",
    "seed_everything",
    "train_model",
    "validate_and_save_predictions",
]
