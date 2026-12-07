"""Dataset loading, contract validation, and M2/M3 transforms."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from .config import (
    CLASSES,
    CLASS_TO_IDX,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LABEL_COLUMNS,
    SEED,
    VALID_LEVELS,
    VALID_SPLITS,
)


class PadIfSmaller:
    """Pad PIL image so both width and height are at least `min_size`."""

    def __init__(self, min_size: int) -> None:
        self.min_size = min_size

    def __call__(self, img: Image.Image) -> Image.Image:
        width, height = img.size
        pad_w = max(0, self.min_size - width)
        pad_h = max(0, self.min_size - height)
        if pad_w == 0 and pad_h == 0:
            return img
        left = pad_w // 2
        right = pad_w - left
        top = pad_h // 2
        bottom = pad_h - top
        return TF.pad(img, [left, top, right, bottom], fill=0)


class FiveCropToTensor:
    """Convert tuple of 5 PIL crops to a normalized (5, 3, H, W) tensor."""

    def __init__(
        self,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
    ) -> None:
        self.to_tensor_norm = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    def __call__(self, crops: tuple[Image.Image, ...]) -> torch.Tensor:
        return torch.stack([self.to_tensor_norm(crop) for crop in crops], dim=0)


def load_and_validate_labels(data_root: Path, check_files_exist: bool = True) -> pd.DataFrame:
    """Read `labels.csv` and validate schema, class names, and split isolation."""
    data_root = Path(data_root)
    labels_path = data_root / "labels.csv"
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing labels.csv at {labels_path}")

    df = pd.read_csv(labels_path)
    missing_cols = [col for col in LABEL_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"labels.csv missing required columns: {missing_cols}")

    if df.empty:
        raise ValueError("labels.csv is empty.")

    bad_labels = set(df["label"].unique()) - set(CLASSES)
    if bad_labels:
        raise ValueError(f"Unexpected labels in labels.csv: {sorted(bad_labels)}")

    bad_splits = set(df["split"].unique()) - VALID_SPLITS
    if bad_splits:
        raise ValueError(f"Unexpected splits in labels.csv: {sorted(bad_splits)}")

    bad_levels = set(df["level"].astype(str).unique()) - VALID_LEVELS
    if bad_levels:
        raise ValueError(f"Unexpected levels in labels.csv: {sorted(bad_levels)}")

    # Ensure zero source_id leakage across train / val / test splits.
    splits_per_source = df.groupby("source_id")["split"].nunique()
    leaked = splits_per_source[splits_per_source > 1]
    if not leaked.empty:
        raise ValueError(
            f"Data leakage detected: {len(leaked)} source_id(s) appear across multiple splits "
            f"(e.g. {list(leaked.index[:5])})."
        )

    if check_files_exist:
        missing_files = [
            rel_path
            for rel_path in df["path"].astype(str)
            if not (data_root / rel_path).exists()
        ]
        if missing_files:
            raise FileNotFoundError(
                f"{len(missing_files)} image(s) listed in labels.csv do not exist under {data_root}. "
                f"First missing: {missing_files[0]}"
            )

    return df


def build_transforms(model_name: str, split: str, img_size: int = 224) -> Callable:
    """Build M2 (global resize) or M3 (native-res crop) transforms.

    Strict augmentation rule: horizontal flip and crop only.
    """
    if model_name not in ("M2", "M3"):
        raise ValueError(f"Unsupported model_name '{model_name}'.")
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split '{split}'.")

    norm = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    if model_name == "M2":
        ops: list[Callable] = [transforms.Resize((img_size, img_size))]
        if split == "train":
            ops.append(transforms.RandomHorizontalFlip(p=0.5))
        ops.extend([transforms.ToTensor(), norm])
        return transforms.Compose(ops)

    # M3: native 1024-resolution crop
    if split == "train":
        return transforms.Compose(
            [
                transforms.RandomCrop(img_size, pad_if_needed=True),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                norm,
            ]
        )

    return transforms.Compose(
        [
            PadIfSmaller(img_size),
            transforms.FiveCrop(img_size),
            FiveCropToTensor(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class CXRQualityDataset(Dataset):
    """PyTorch Dataset reading grayscale CXR images as 3-channel RGB tensors."""

    def __init__(
        self,
        data_root: Path,
        df: pd.DataFrame,
        transform: Callable | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, dict[str, str]]:
        row = self.df.iloc[idx]
        rel_path = str(row["path"])
        img_path = self.data_root / rel_path

        # Explicitly force grayscale ('L') first, then replicate across 3 RGB channels.
        with Image.open(img_path) as img:
            rgb_img = img.convert("L").convert("RGB")

        tensor = self.transform(rgb_img) if self.transform is not None else transforms.ToTensor()(rgb_img)
        label_str = str(row["label"])
        label_idx = CLASS_TO_IDX[label_str]
        meta = {
            "path": rel_path,
            "true": label_str,
            "level": str(row["level"]),
            "source_id": str(row["source_id"]),
        }
        return tensor, label_idx, meta


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)


def build_dataloaders(
    data_root: Path,
    model_name: str,
    batch_size: int = 32,
    img_size: int = 224,
    num_workers: int = 2,
    seed: int = SEED,
    pin_memory: bool = False,
) -> tuple[dict[str, DataLoader], pd.DataFrame]:
    """Create train, val, and test DataLoaders for either M2 or M3."""
    df = load_and_validate_labels(data_root, check_files_exist=True)
    loaders: dict[str, DataLoader] = {}

    generator = torch.Generator()
    generator.manual_seed(seed)

    for split in ("train", "val", "test"):
        split_df = df[df["split"] == split].reset_index(drop=True)
        if split_df.empty:
            raise ValueError(f"Split '{split}' in labels.csv has 0 rows.")

        tf = build_transforms(model_name=model_name, split=split, img_size=img_size)
        ds = CXRQualityDataset(data_root=data_root, df=split_df, transform=tf)

        # FiveCrop batches multiply memory by 5; keep val/test batch_size bounded cleanly.
        effective_bs = batch_size if (model_name == "M2" or split == "train") else max(1, batch_size // 4)
        loaders[split] = DataLoader(
            ds,
            batch_size=effective_bs,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=(num_workers > 0),
            worker_init_fn=_seed_worker if num_workers > 0 else None,
            generator=generator if split == "train" else None,
        )

    return loaders, df
