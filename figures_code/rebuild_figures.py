"""Regenerate manuscript figures offline from the derived study tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import controls
import paired
import rate_distortion
import topography


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "data",
                        help="Root containing confirmation and topography tables")
    parser.add_argument("--output-dir", type=Path, default=root / "regenerated_figures",
                        help="Directory for the seven regenerated PDFs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    matplotlib.rcdefaults()
    confirmation = args.data_dir / "confirmation"
    paired.render(confirmation, args.output_dir)
    rate_distortion.render(confirmation, args.output_dir)
    controls.render(confirmation, args.output_dir)
    topography.render(args.data_dir / "topography", args.output_dir)
    print(f"Regenerated seven figures in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
