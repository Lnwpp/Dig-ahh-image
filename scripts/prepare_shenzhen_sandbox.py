"""CLI script to download and prepare real Shenzhen CXR images for Part C sandbox runs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cxr_dl.config import SEED
from cxr_dl.shenzhen_sandbox import prepare_shenzhen_sandbox


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real Shenzhen CXR images from NLM for Part C.")
    parser.add_argument("--output-dir", type=Path, default=Path("shenzhen_cxr"))
    parser.add_argument("--num-sources", type=int, default=120, help="Number of source CXRs (10..662).")
    parser.add_argument("--long-edge", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    labels_path = prepare_shenzhen_sandbox(
        output_dir=args.output_dir,
        num_sources=args.num_sources,
        long_edge=args.long_edge,
        seed=args.seed,
        max_workers=args.max_workers,
    )
    print(f"Prepared real Shenzhen CXR sandbox at: {args.output_dir.resolve()}")
    print(f"labels.csv written to: {labels_path.resolve()}")


if __name__ == "__main__":
    main()
