"""Synthetic Chest X-ray dataset generator matching the team's shared contract."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from .config import CLASSES, SEED


def _make_synthetic_cxr_phantom(
    rng: np.random.Generator,
    height: int = 1024,
    width: int = 920,
) -> np.ndarray:
    """Create a smooth grayscale CXR-like phantom image in [0, 1]."""
    y = np.linspace(-1.0, 1.0, height)[:, None]
    x = np.linspace(-1.0, 1.0, width)[None, :]

    # Torso silhouette
    torso = np.exp(-((x / 0.72) ** 2 + (y / 0.85) ** 2) * 1.4)

    # Bilateral lung fields (darker air-filled ovals)
    left_lung = np.exp(-(((x + 0.28) / 0.22) ** 2 + ((y + 0.05) / 0.45) ** 2) * 2.2)
    right_lung = np.exp(-(((x - 0.28) / 0.22) ** 2 + ((y + 0.05) / 0.45) ** 2) * 2.2)

    # Rib arcs & spine column
    ribs = 0.04 * np.sin(y * np.pi * 10.0) * (left_lung + right_lung)
    spine = 0.22 * np.exp(-((x / 0.08) ** 2))

    # Subtle patient-specific texture variation
    low_freq_bias = rng.normal(0.0, 0.015)
    img = 0.15 + 0.55 * torso - 0.34 * (left_lung + right_lung) + spine + ribs + low_freq_bias
    return np.clip(img, 0.02, 0.96).astype(np.float32)


def _apply_degradation(
    clean: np.ndarray,
    label: str,
    level: str,
    rng: np.random.Generator,
) -> Image.Image:
    """Apply one of the 5 team-contract quality states to a clean [0, 1] phantom."""
    if label == "good":
        arr = (clean * 255.0).round().astype(np.uint8)
        return Image.fromarray(arr, mode="L")

    if label == "noise":
        sigma = rng.uniform(0.04, 0.06) if level == "mild" else rng.uniform(0.10, 0.14)
        noisy = np.clip(clean + rng.normal(0.0, sigma, size=clean.shape), 0.0, 1.0)
        return Image.fromarray((noisy * 255.0).round().astype(np.uint8), mode="L")

    if label == "blur":
        radius = float(rng.uniform(1.4, 2.0) if level == "mild" else rng.uniform(3.2, 4.5))
        pil_img = Image.fromarray((clean * 255.0).round().astype(np.uint8), mode="L")
        return pil_img.filter(ImageFilter.GaussianBlur(radius=radius))

    if label == "dark":
        gamma = float(rng.uniform(1.6, 2.0) if level == "mild" else rng.uniform(2.5, 3.0))
        darkened = np.clip(np.power(clean, gamma), 0.0, 1.0)
        return Image.fromarray((darkened * 255.0).round().astype(np.uint8), mode="L")

    if label == "jpeg":
        quality = int(rng.integers(18, 28) if level == "mild" else rng.integers(5, 13))
        pil_img = Image.fromarray((clean * 255.0).round().astype(np.uint8), mode="L")
        buf = BytesIO()
        pil_img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("L")

    raise ValueError(f"Unknown label: {label}")


def generate_mock_dataset(
    output_dir: Path,
    num_sources: int = 40,
    img_size: tuple[int, int] = (1024, 920),
    seed: int = SEED,
) -> Path:
    """Create a synthetic `cxr/` folder matching `labels.csv` and `dataset/` contract.

    Splits source_ids 70/15/15 across train/val/test without leakage, and creates
    all 5 classes (`good`, `noise`, `blur`, `dark`, `jpeg`) per source image.
    """
    if num_sources < 10:
        raise ValueError("num_sources must be >= 10 to allow non-empty train/val/test splits.")

    output_dir = Path(output_dir)
    rng = np.random.default_rng(seed)

    source_ids = [f"MOCK_{i + 1:04d}" for i in range(num_sources)]
    shuffled = list(source_ids)
    rng.shuffle(shuffled)

    n_train = max(1, int(round(num_sources * 0.70)))
    n_val = max(1, int(round(num_sources * 0.15)))
    if n_train + n_val >= num_sources:
        n_train = num_sources - 2
        n_val = 1

    split_map: dict[str, str] = {}
    for idx, sid in enumerate(shuffled):
        if idx < n_train:
            split_map[sid] = "train"
        elif idx < n_train + n_val:
            split_map[sid] = "val"
        else:
            split_map[sid] = "test"

    raw_dir = output_dir / "raw_1024"
    raw_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    height, width = img_size

    for sid_idx, sid in enumerate(source_ids):
        split = split_map[sid]
        clean = _make_synthetic_cxr_phantom(rng, height=height, width=width)
        clean_pil = Image.fromarray((clean * 255.0).round().astype(np.uint8), mode="L")
        clean_pil.save(raw_dir / f"{sid}.png")

        for cls in CLASSES:
            level = "-" if cls == "good" else ("mild" if (sid_idx + CLASSES.index(cls)) % 2 == 0 else "strong")
            degraded_pil = _apply_degradation(clean, label=cls, level=level, rng=rng)

            rel_path = f"dataset/{split}/{cls}/{sid}_{cls}.png"
            dest = output_dir / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            degraded_pil.save(dest)

            rows.append(
                {
                    "path": rel_path,
                    "label": cls,
                    "level": level,
                    "split": split,
                    "source_id": sid,
                }
            )

    labels_df = pd.DataFrame(rows)
    labels_path = output_dir / "labels.csv"
    labels_df.to_csv(labels_path, index=False)
    return labels_path
