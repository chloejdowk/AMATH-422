"""Train and analyze the three matched protocols, or reuse saved weights."""

import argparse
from pathlib import Path

import numpy as np

from analyze import analyze
from train import CONDITIONS, model, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "train", "analyze"), default="all")
    args = parser.parse_args()
    root = args.run_dir
    paths = {name: root / name / "trained_weights.bin" for name in CONDITIONS}
    if args.stage != "analyze":
        if any(path.parent.exists() for path in paths.values()):
            parser.error("Choose a fresh training directory or use --stage analyze.")
        for name, path in paths.items():
            print(f"Training {name}", flush=True)
            counts = train(name, path.parent)
            if name == "original":
                reference = counts
            else:
                np.testing.assert_array_equal(counts, reference)
        print(f"Verified {reference.sum():,} matched stimulus pulses per condition.")

    if args.stage != "train":
        for path in paths.values():
            if not path.is_file() or path.stat().st_size != 8 * model.N**2:
                parser.error(f"Missing or incomplete full-scale weights: {path}")
        analyze(model.AUTHOR, paths, root / "results.csv", model.N, model.NE, model.SEED)


if __name__ == "__main__":
    main()
