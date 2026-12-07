"""Black-box contract and pipeline tests for Part C Deep Learning (`cxr_dl`)."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cxr_dl.config import (
    CLASSES,
    CLASS_TO_IDX,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LABEL_COLUMNS,
    PRED_COLUMNS,
    PROB_COLUMNS,
    SEED,
    VALID_LEVELS,
    VALID_SPLITS,
    TrainConfig,
)
from cxr_dl.data import (
    CXRQualityDataset,
    FiveCropToTensor,
    PadIfSmaller,
    build_transforms,
    load_and_validate_labels,
)
from cxr_dl.engine import run_experiment
from cxr_dl.evaluate import validate_and_save_predictions
from cxr_dl.mock_data import generate_mock_dataset
from cxr_dl.model import build_resnet18, get_architecture_summary
from cxr_dl.shenzhen_sandbox import _degrade_with_ssim, _resize_long_edge_gray, compute_ssim_gray
from cxr_dl.visualize import generate_all_figures


FORBIDDEN_TRANSFORM_TYPES = tuple(
    cls
    for cls in (
        getattr(transforms, "ColorJitter", None),
        getattr(transforms, "GaussianBlur", None),
        getattr(transforms, "RandomAdjustSharpness", None),
        getattr(transforms, "RandomAutocontrast", None),
        getattr(transforms, "RandomEqualize", None),
        getattr(transforms, "RandomRotation", None),
        getattr(transforms, "RandomAffine", None),
        getattr(transforms, "RandomPerspective", None),
        getattr(transforms, "RandomErasing", None),
        getattr(transforms, "RandomVerticalFlip", None),
        getattr(transforms, "RandomGrayscale", None),
        getattr(transforms, "RandomInvert", None),
        getattr(transforms, "RandomPosterize", None),
        getattr(transforms, "RandomSolarize", None),
    )
    if cls is not None
)


def _iter_transform_ops(tf: object) -> list[object]:
    """Flatten Compose / FiveCropToTensor transform sequences for policy inspection."""
    ops: list[object] = []
    if hasattr(tf, "transforms"):
        for item in tf.transforms:
            ops.extend(_iter_transform_ops(item))
    elif isinstance(tf, FiveCropToTensor):
        ops.append(tf)
        ops.extend(_iter_transform_ops(tf.to_tensor_norm))
    else:
        ops.append(tf)
    return ops


@pytest.fixture(scope="module")
def smoke_results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Generate a temporary mock dataset and run 1-epoch M2 and M3 experiments."""
    data_root = tmp_path_factory.mktemp("smoke_pipeline") / "mock_cxr"
    generate_mock_dataset(data_root, num_sources=12, seed=SEED)
    labels_df = load_and_validate_labels(data_root, check_files_exist=True)

    results_by_model = {}
    for model_name in ("M2", "M3"):
        cfg = TrainConfig(
            model_name=model_name,
            epochs=1,
            batch_size=8,
            num_workers=0,
            pretrained=False,
            seed=SEED,
        )
        results_by_model[model_name] = run_experiment(
            data_root=data_root,
            config=cfg,
            device=torch.device("cpu"),
        )

    return {
        "data_root": data_root,
        "labels_df": labels_df,
        "results_by_model": results_by_model,
    }


def test_mock_dataset_and_split_leakage_contract(tmp_path: Path) -> None:
    """Verify mock dataset schema, class balance, valid values, and leakage rejection."""
    mock_root = tmp_path / "mock_cxr"
    labels_path = generate_mock_dataset(mock_root, num_sources=12, seed=42)
    assert labels_path.exists()

    df = load_and_validate_labels(mock_root, check_files_exist=True)
    assert list(df.columns) == list(LABEL_COLUMNS)
    assert len(df) == 12 * len(CLASSES)

    assert set(df["label"].unique()) == set(CLASSES)
    assert set(df["split"].unique()) == VALID_SPLITS
    assert set(df["level"].astype(str).unique()).issubset(VALID_LEVELS)

    good_levels = set(df.loc[df["label"] == "good", "level"].astype(str).unique())
    degraded_levels = set(df.loc[df["label"] != "good", "level"].astype(str).unique())
    assert good_levels == {"-"}
    assert degraded_levels.issubset({"mild", "strong"})

    # Equal class counts within every split
    for split in ("train", "val", "test"):
        split_df = df[df["split"] == split]
        assert not split_df.empty
        counts = split_df["label"].value_counts().to_dict()
        assert set(counts.keys()) == set(CLASSES)
        assert len(set(counts.values())) == 1

    # Zero source_id overlap across splits
    train_sids = set(df.loc[df["split"] == "train", "source_id"])
    val_sids = set(df.loc[df["split"] == "val", "source_id"])
    test_sids = set(df.loc[df["split"] == "test", "source_id"])
    assert train_sids.isdisjoint(val_sids)
    assert train_sids.isdisjoint(test_sids)
    assert val_sids.isdisjoint(test_sids)

    # Negative test: injecting source_id leakage across splits must raise ValueError
    leaked_df = df.copy()
    first_train_idx = leaked_df.index[leaked_df["split"] == "train"][0]
    leaked_df.loc[first_train_idx, "split"] = "val"
    leaked_df.to_csv(mock_root / "labels.csv", index=False)

    with pytest.raises(ValueError, match="leakage"):
        load_and_validate_labels(mock_root, check_files_exist=True)


def test_dataset_and_transform_shapes_and_policy(tmp_path: Path) -> None:
    """Verify M2/M3 tensor shapes, grayscale-to-3ch replication, and flip+crop-only policy."""
    mock_root = tmp_path / "mock_cxr"
    generate_mock_dataset(mock_root, num_sources=12, seed=42)
    df = load_and_validate_labels(mock_root, check_files_exist=True)

    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

    # Verify M2 (train/val/test) and M3 (train/val/test) shapes and channel replication
    expected_shapes = {
        ("M2", "train"): (3, 224, 224),
        ("M2", "val"): (3, 224, 224),
        ("M2", "test"): (3, 224, 224),
        ("M3", "train"): (3, 224, 224),
        ("M3", "val"): (5, 3, 224, 224),
        ("M3", "test"): (5, 3, 224, 224),
    }

    for (model_name, split), expected_shape in expected_shapes.items():
        split_df = df[df["split"] == split].reset_index(drop=True)
        tf = build_transforms(model_name=model_name, split=split, img_size=224)
        ds = CXRQualityDataset(data_root=mock_root, df=split_df, transform=tf)

        tensor, label_idx, meta = ds[0]
        assert tensor.shape == expected_shape
        assert isinstance(label_idx, int)
        assert label_idx == CLASS_TO_IDX[meta["true"]]
        assert set(meta.keys()) == {"path", "true", "level", "source_id"}

        # Check channel replication after undoing per-channel ImageNet normalization
        if tensor.ndim == 3:
            unnorm = tensor * std + mean
            assert torch.allclose(unnorm[0], unnorm[1], atol=1e-5)
            assert torch.allclose(unnorm[0], unnorm[2], atol=1e-5)
        else:
            unnorm = tensor * std.unsqueeze(0) + mean.unsqueeze(0)
            assert torch.allclose(unnorm[:, 0], unnorm[:, 1], atol=1e-5)
            assert torch.allclose(unnorm[:, 0], unnorm[:, 2], atol=1e-5)

        # Verify strict crop/flip-only augmentation policy
        ops = _iter_transform_ops(tf)
        assert not any(isinstance(op, FORBIDDEN_TRANSFORM_TYPES) for op in ops)

        if model_name == "M2" and split == "train":
            allowed = (transforms.Resize, transforms.RandomHorizontalFlip, transforms.ToTensor, transforms.Normalize)
        elif model_name == "M2":
            allowed = (transforms.Resize, transforms.ToTensor, transforms.Normalize)
        elif model_name == "M3" and split == "train":
            allowed = (transforms.RandomCrop, transforms.RandomHorizontalFlip, transforms.ToTensor, transforms.Normalize)
        else:
            allowed = (PadIfSmaller, transforms.FiveCrop, FiveCropToTensor, transforms.ToTensor, transforms.Normalize)

        assert all(isinstance(op, allowed) for op in ops)

    # Verify raw CXRQualityDataset (without normalization) replicates even an RGB source image to 3 identical channels
    rgb_arr = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb_arr[..., 0] = 200
    rgb_arr[..., 1] = 80
    rgb_arr[..., 2] = 20
    rgb_path = mock_root / "rgb_test.png"
    Image.fromarray(rgb_arr, mode="RGB").save(rgb_path)
    rgb_df = pd.DataFrame(
        [{"path": "rgb_test.png", "label": "good", "level": "-", "split": "test", "source_id": "RGB_001"}]
    )
    raw_ds = CXRQualityDataset(data_root=mock_root, df=rgb_df, transform=None)
    raw_tensor, _, _ = raw_ds[0]
    assert raw_tensor.shape == (3, 64, 64)
    assert torch.allclose(raw_tensor[0], raw_tensor[1])
    assert torch.allclose(raw_tensor[0], raw_tensor[2])


def test_resnet18_instantiation_and_pretrained_forward() -> None:
    """Verify ResNet18 head dimensions, summary text, and pretrained forward pass."""
    model_scratch = build_resnet18(num_classes=5, pretrained=False)
    assert model_scratch.fc.in_features == 512
    assert model_scratch.fc.out_features == 5

    summary = get_architecture_summary(model_scratch)
    assert "512" in summary
    assert "5" in summary

    model_pretrained = build_resnet18(num_classes=5, pretrained=True)
    assert model_pretrained.fc.in_features == 512
    assert model_pretrained.fc.out_features == 5
    model_pretrained.eval()

    with torch.no_grad():
        x = torch.randn(2, 3, 224, 224)
        out = model_pretrained(x)

    assert out.shape == (2, 5)
    assert torch.isfinite(out).all()


def test_smoke_train_eval_m2_and_m3(smoke_results: dict[str, object]) -> None:
    """Verify 1-epoch M2 & M3 smoke training, checkpoints, and prediction CSV contract."""
    data_root = smoke_results["data_root"]
    labels_df = smoke_results["labels_df"]
    results_by_model = smoke_results["results_by_model"]
    assert isinstance(data_root, Path)
    assert isinstance(labels_df, pd.DataFrame)
    assert isinstance(results_by_model, dict)

    expected_test_paths = labels_df.loc[labels_df["split"] == "test", "path"].astype(str).tolist()
    assert len(expected_test_paths) > 0

    for model_name in ("M2", "M3"):
        ckpt_path = data_root / "checkpoints" / f"{model_name}_best.pt"
        assert ckpt_path.exists()
        assert ckpt_path.stat().st_size > 0

        pred_path = data_root / "results" / f"{model_name}_test_pred.csv"
        history_path = data_root / "results" / f"{model_name}_history.csv"
        severity_path = data_root / "results" / f"{model_name}_severity_breakdown.csv"
        assert pred_path.exists() and pred_path.stat().st_size > 0
        assert history_path.exists() and history_path.stat().st_size > 0
        assert severity_path.exists() and severity_path.stat().st_size > 0

        pred_df = pd.read_csv(pred_path)
        assert list(pred_df.columns) == list(PRED_COLUMNS)
        assert len(pred_df) == len(expected_test_paths)
        assert pred_df["path"].astype(str).tolist() == expected_test_paths

        assert set(pred_df["true"].unique()).issubset(set(CLASSES))
        assert set(pred_df["pred"].unique()).issubset(set(CLASSES))

        probs = pred_df[list(PROB_COLUMNS)].to_numpy(dtype=float)
        assert not np.any(np.isnan(probs))
        assert np.all(probs >= 0.0)
        assert np.all(probs <= 1.0)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-3)

        metrics = results_by_model[model_name]["test_metrics"]
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "auc_ovr"):
            assert key in metrics
            assert np.isfinite(metrics[key])


def test_validate_and_save_predictions_negative(tmp_path: Path) -> None:
    """Verify validate_and_save_predictions rejects corrupted probabilities, missing cols, and path mismatches."""
    valid_df = pd.DataFrame(
        [
            {
                "path": "dataset/test/good/MOCK_0001_good.png",
                "true": "good",
                "pred": "good",
                "prob_good": 0.6,
                "prob_noise": 0.1,
                "prob_blur": 0.1,
                "prob_dark": 0.1,
                "prob_jpeg": 0.1,
            },
            {
                "path": "dataset/test/noise/MOCK_0001_noise.png",
                "true": "noise",
                "pred": "noise",
                "prob_good": 0.1,
                "prob_noise": 0.6,
                "prob_blur": 0.1,
                "prob_dark": 0.1,
                "prob_jpeg": 0.1,
            },
        ]
    )

    # Corrupted probability row sum
    bad_sum_df = valid_df.copy()
    bad_sum_df.loc[0, "prob_good"] = 0.2
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_and_save_predictions(bad_sum_df, tmp_path / "bad_sum.csv")

    # Missing required column
    missing_col_df = valid_df.drop(columns=["prob_jpeg"])
    with pytest.raises(ValueError, match="missing required columns"):
        validate_and_save_predictions(missing_col_df, tmp_path / "missing_col.csv")

    # Path order mismatch
    with pytest.raises(ValueError, match="expected test split order"):
        validate_and_save_predictions(
            valid_df,
            tmp_path / "bad_order.csv",
            expected_paths=list(reversed(valid_df["path"].tolist())),
        )


def test_generate_all_figures(smoke_results: dict[str, object]) -> None:
    """Verify generate_all_figures creates all expected non-empty PNG plots."""
    data_root = smoke_results["data_root"]
    results_by_model = smoke_results["results_by_model"]
    assert isinstance(data_root, Path)
    assert isinstance(results_by_model, dict)

    figures_dir = data_root / "results" / "figures"
    generated = generate_all_figures(results_by_model, figures_dir)
    assert len(generated) == 4

    expected_filenames = [
        "dl_training_curves.png",
        "M2_confusion_matrix.png",
        "M3_confusion_matrix.png",
        "dl_severity_breakdown.png",
    ]
    for filename in expected_filenames:
        fig_path = figures_dir / filename
        assert fig_path.exists(), f"Missing generated figure: {fig_path}"
        assert fig_path.stat().st_size > 0, f"Empty generated figure: {fig_path}"


def test_shenzhen_degradation_and_ssim() -> None:
    """Verify Shenzhen resizer and SSIM < 0.9 constraint across all 4 degradations."""
    rng = np.random.default_rng(SEED)
    y = np.linspace(0.05, 0.95, 600)[:, None]
    x = np.linspace(0.05, 0.95, 500)[None, :]
    textured = np.clip(
        0.45 * (x + y)
        + 0.18 * np.sin(x * 180.0) * np.cos(y * 180.0)
        + 0.12 * ((np.sin(y * 90.0) > 0).astype(np.float32)),
        0.0,
        1.0,
    )
    rgb_arr = np.repeat((textured * 255.0).round().astype(np.uint8)[:, :, None], 3, axis=2)
    raw_pil = Image.fromarray(rgb_arr, mode="RGB")

    resized = _resize_long_edge_gray(raw_pil, long_edge=1024)
    assert resized.mode == "L"
    assert max(resized.size) == 1024

    clean_arr = np.asarray(resized, dtype=np.float32) / 255.0
    assert compute_ssim_gray(clean_arr, clean_arr) == pytest.approx(1.0, abs=1e-4)

    for cls in ("noise", "blur", "dark", "jpeg"):
        for level in ("mild", "strong"):
            deg_pil, ssim_val = _degrade_with_ssim(resized, label=cls, level=level, rng=rng)
            assert deg_pil.size == resized.size
            assert ssim_val < 0.9, f"Expected SSIM < 0.9 for {cls}/{level}, got {ssim_val}"


def test_run_experiment_separate_output_root(tmp_path: Path) -> None:
    """Verify output_root writes checkpoints/results separately without mutating data_root."""
    data_root = tmp_path / "readonly_drive_mock"
    output_root = tmp_path / "local_outputs"
    generate_mock_dataset(data_root, num_sources=10, seed=SEED)

    cfg = TrainConfig(
        model_name="M2",
        epochs=1,
        batch_size=8,
        num_workers=0,
        pretrained=False,
        seed=SEED,
    )
    res = run_experiment(
        data_root=data_root,
        config=cfg,
        device=torch.device("cpu"),
        output_root=output_root,
    )

    assert not (data_root / "checkpoints").exists()
    assert not (data_root / "results").exists()
    assert (output_root / "checkpoints" / "M2_best.pt").exists()
    assert (output_root / "results" / "M2_test_pred.csv").exists()
    assert Path(res["pred_csv_path"]).parent == output_root / "results"
