"""CLI script to generate a contract-compliant synthetic CXR dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cxr_dl.config import SEED
from cxr_dl.mock_data import generate_mock_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate mock cxr/ dataset for Part C testing.")
    parser.add_argument("--output-dir", type=Path, default=Path("mock_cxr"))
    parser.add_argument("--num-sources", type=int, default=40)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=920)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    labels_path = generate_mock_dataset(
        output_dir=args.output_dir,
        num_sources=args.num_sources,
        img_size=(args.height, args.width),
        seed=args.seed,
    )
    print(f"Generated mock dataset at: {args.output_dir.resolve()}")
    print(f"labels.csv written to: {labels_path.resolve()}")


if __name__ == "__main__":
    main()
