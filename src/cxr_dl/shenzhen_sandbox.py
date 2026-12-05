"""Download and prepare real Shenzhen CXR images from NLM for Part C trials."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
import re
import urllib.request

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import torch
import torch.nn.functional as F

from .config import CLASSES, SEED

NLM_SHENZHEN_CXR_URL = (
    "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/"
    "Shenzhen-Hospital-CXR-Set/CXR_png/"
)


def fetch_shenzhen_filenames(timeout: float = 20.0) -> list[str]:
    """Fetch and validate the 662 official Shenzhen CXR PNG filenames from NLM."""
    index_url = f"{NLM_SHENZHEN_CXR_URL}index.html"
    with urllib.request.urlopen(index_url, timeout=timeout) as resp:
        html = resp.read().decode("utf-8")
    files = sorted(set(re.findall(r"CHNCXR_[0-9]+_[01]\.png", html)))
    if len(files) != 662:
        raise RuntimeError(f"Expected 662 Shenzhen CXR files from NLM, found {len(files)}.")
    return files


def _resize_long_edge_gray(img: Image.Image, long_edge: int = 1024) -> Image.Image:
    """Convert image to grayscale ('L') and resize its long edge to `long_edge`."""
    gray = img.convert("L")
    width, height = gray.size
    if max(width, height) == long_edge:
        return gray
    scale = long_edge / float(max(width, height))
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return gray.resize((new_w, new_h), Image.Resampling.LANCZOS)


def compute_ssim_gray(ref: np.ndarray, deg: np.ndarray) -> float:
    """Compute Wang et al. SSIM for two uint8/float32 grayscale images in [0, 1]."""
    ref_f = np.asarray(ref, dtype=np.float32)
    deg_f = np.asarray(deg, dtype=np.float32)
    if ref_f.max() > 1.0 or deg_f.max() > 1.0:
        ref_f = ref_f / 255.0
        deg_f = deg_f / 255.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_ref = torch.from_numpy(ref_f).to(device).unsqueeze(0).unsqueeze(0)
    t_deg = torch.from_numpy(deg_f).to(device).unsqueeze(0).unsqueeze(0)

    coords = torch.arange(11, dtype=torch.float32, device=device) - 5.0
    g1d = torch.exp(-(coords**2) / (2.0 * 1.5**2))
    g1d = g1d / g1d.sum()
    wx = g1d.view(1, 1, 1, 11)
    wy = g1d.view(1, 1, 11, 1)

    def _blur11(x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.conv2d(x, wx, padding=(0, 5)), wy, padding=(5, 0))

    mu1 = _blur11(t_ref)
    mu2 = _blur11(t_deg)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = _blur11(t_ref * t_ref) - mu1_sq
    sigma2_sq = _blur11(t_deg * t_deg) - mu2_sq
    sigma12 = _blur11(t_ref * t_deg) - mu1_mu2

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean().item())


def _degrade_with_ssim(
    clean_pil: Image.Image,
    label: str,
    level: str,
    rng: np.random.Generator,
) -> tuple[Image.Image, float]:
    """Apply team-spec degradation and resample until SSIM < 0.9."""
    if label == "good":
        return clean_pil, 1.0

    clean_arr = np.asarray(clean_pil, dtype=np.float32) / 255.0
    best_pil = clean_pil
    best_ssim = 1.0

    for attempt in range(20):
        scale = 1.0 if attempt < 2 else (1.30 ** (attempt - 1))

        if label == "noise":
            base_lo, base_hi = (0.008, 0.018) if level == "mild" else (0.025, 0.050)
            sigma = rng.uniform(base_lo, base_hi) * min(scale, 4.0)
            noisy = np.clip(clean_arr + rng.normal(0.0, sigma, size=clean_arr.shape), 0.0, 1.0)
            cand_pil = Image.fromarray((noisy * 255.0).round().astype(np.uint8), mode="L")
        elif label == "blur":
            base_lo, base_hi = (2.5, 5.5) if level == "mild" else (6.5, 11.0)
            radius = float(rng.uniform(base_lo, base_hi) * min(scale, 12.0))
            cand_pil = clean_pil.filter(ImageFilter.GaussianBlur(radius=radius))
        elif label == "dark":
            base_lo, base_hi = (1.5, 2.0) if level == "mild" else (2.3, 3.0)
            gamma = float(rng.uniform(base_lo, base_hi) + max(0, attempt - 2) * 0.25)
            darkened = np.clip(np.power(clean_arr, gamma), 0.0, 1.0)
            cand_pil = Image.fromarray((darkened * 255.0).round().astype(np.uint8), mode="L")
        elif label == "jpeg":
            if attempt < 4:
                quality = int(rng.integers(12, 28) if level == "mild" else rng.integers(5, 13))
            else:
                quality = max(1, int((10 if level == "mild" else 5) - (attempt - 4)))
            cand_pil = clean_pil
            passes = 1 if attempt < 8 else 2
            for _ in range(passes):
                buf = BytesIO()
                cand_pil.save(buf, format="JPEG", quality=quality)
                buf.seek(0)
                cand_pil = Image.open(buf).convert("L")
        else:
            raise ValueError(f"Unsupported degradation label: {label}")

        cand_arr = np.asarray(cand_pil, dtype=np.float32) / 255.0
        ssim_val = compute_ssim_gray(clean_arr, cand_arr)
        if ssim_val < best_ssim:
            best_ssim = ssim_val
            best_pil = cand_pil

        if ssim_val < 0.9:
            if level == "strong" and attempt < 3 and ssim_val > 0.85:
                continue
            return cand_pil, ssim_val

    return best_pil, best_ssim


def _download_and_resize_one(filename: str, raw_dir: Path, long_edge: int = 1024) -> tuple[str, Path]:
    """Download one Shenzhen PNG from NLM, resize long edge to 1024 grayscale, and save."""
    source_id = "_".join(filename.split("_")[:2])  # e.g. CHNCXR_0001
    out_path = raw_dir / f"{source_id}.png"
    if not out_path.exists():
        url = f"{NLM_SHENZHEN_CXR_URL}{filename}"
        with urllib.request.urlopen(url, timeout=30.0) as resp:
            data = resp.read()
        with Image.open(BytesIO(data)) as img:
            resized = _resize_long_edge_gray(img, long_edge=long_edge)
            resized.save(out_path, format="PNG", compress_level=1)
    return source_id, out_path


def prepare_shenzhen_sandbox(
    output_dir: Path,
    num_sources: int = 40,
    long_edge: int = 1024,
    seed: int = SEED,
    max_workers: int = 16,
) -> Path:
    """Download real Shenzhen CXR images from NLM and build a contract-compliant `cxr/` tree.

    Args:
        output_dir: Target dataset root (e.g. `/content/shenzhen_cxr`).
        num_sources: Number of source CXRs to download (up to 662). Defaults to 40 (200 images).
        long_edge: Target long-edge resolution (1024 per team contract).
        seed: Reproducibility seed (42).
        max_workers: Parallel download threads.
    """
    if num_sources < 10 or num_sources > 662:
        raise ValueError("num_sources must be between 10 and 662.")

    output_dir = Path(output_dir)
    raw_dir = output_dir / "raw_1024"
    raw_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    all_files = fetch_shenzhen_filenames()

    if num_sources < len(all_files):
        chosen_indices = sorted(rng.choice(len(all_files), size=num_sources, replace=False).tolist())
        selected_files = [all_files[i] for i in chosen_indices]
    else:
        selected_files = all_files

    downloaded: list[tuple[str, Path]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_download_and_resize_one, fn, raw_dir, long_edge): fn for fn in selected_files}
        for idx, fut in enumerate(as_completed(futures), start=1):
            downloaded.append(fut.result())
            if idx % 10 == 0 or idx == len(selected_files):
                print(f"[Shenzhen] Downloaded & resized {idx}/{len(selected_files)} source CXRs")

    downloaded.sort(key=lambda item: item[0])
    source_ids = [sid for sid, _ in downloaded]

    # 70 / 15 / 15 split by source_id before degradation
    shuffled = list(source_ids)
    rng.shuffle(shuffled)
    n_train = max(1, int(round(len(shuffled) * 0.70)))
    n_val = max(1, int(round(len(shuffled) * 0.15)))
    if n_train + n_val >= len(shuffled):
        n_train = len(shuffled) - 2
        n_val = 1

    split_map: dict[str, str] = {}
    for idx, sid in enumerate(shuffled):
        if idx < n_train:
            split_map[sid] = "train"
        elif idx < n_train + n_val:
            split_map[sid] = "val"
        else:
            split_map[sid] = "test"

    rows: list[dict[str, object]] = []
    for sid_idx, (sid, raw_path) in enumerate(downloaded):
        split = split_map[sid]
        with Image.open(raw_path) as clean_pil:
            clean_gray = clean_pil.convert("L")
            for cls in CLASSES:
                level = "-" if cls == "good" else ("mild" if (sid_idx + CLASSES.index(cls)) % 2 == 0 else "strong")
                deg_pil, ssim_val = _degrade_with_ssim(clean_gray, label=cls, level=level, rng=rng)

                rel_path = f"dataset/{split}/{cls}/{sid}_{cls}.png"
                dest = output_dir / rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                deg_pil.save(dest, format="PNG", compress_level=1)

                rows.append(
                    {
                        "path": rel_path,
                        "label": cls,
                        "level": level,
                        "split": split,
                        "source_id": sid,
                        "ssim": round(ssim_val, 4),
                    }
                )

        if (sid_idx + 1) % 10 == 0 or (sid_idx + 1) == len(downloaded):
            print(f"[Shenzhen] Degraded {sid_idx + 1}/{len(downloaded)} sources ({len(rows)} images)")

    df = pd.DataFrame(rows)
    labels_path = output_dir / "labels.csv"
    df[["path", "label", "level", "split", "source_id"]].to_csv(labels_path, index=False)
    df.to_csv(output_dir / "labels_with_ssim.csv", index=False)
    return labels_path
