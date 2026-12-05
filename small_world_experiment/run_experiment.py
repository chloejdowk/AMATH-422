"""Reproduce the six-round compression experiment, control arms, and spike raster."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SEEDS = (425, 426, 427)
DENSITIES = (0.01, 0.015, 0.02, 0.025, 0.05)


@dataclass(frozen=True)
class Condition:
    name: str
    timing: str
    bias: int
    duration_ms: int
    delay_ms: int = 0


CONDITIONS = (
    Condition("shared_f0", "shared", 0, 1000),
    Condition("shared_f0_g1", "shared", 1, 1000),
    Condition("shared_f0_m500", "shared", 0, 500),
    Condition("shared_f0_g1_m500", "shared", 1, 500),
    Condition("uniform_f0_g1_m500", "uniform", 1, 500),
    Condition("shared_f0_g1_m500_d1000", "shared", 1, 500, 1000),
)
CANDIDATE = "shared_f0_g1_m500"
RASTER_SEED = 425


def train(run_dir, seed, condition):
    folder = run_dir / condition.name
    folder.mkdir(parents=True, exist_ok=True)
    record = seed == RASTER_SEED and condition.name == CANDIDATE
    snapshot = folder / f"seed{seed}_stimulus.npz"
    if snapshot.exists():
        if not record:
            return f"Reusing {snapshot}"
        import numpy as np

        with np.load(snapshot) as data:
            if "spike_step" in data:
                return f"Reusing {snapshot}"
        # Keep the existing weight snapshots and replay into a separate folder.
        folder = run_dir / "raster-trace"
        folder.mkdir(exist_ok=True)
        if (folder / snapshot.name).exists():
            return f"Reusing raster replay for seed {seed}"

    command = [
        sys.executable, "-u", str(ROOT / "train.py"), "--n-exc", "800", "--repeats", "6",
        "--seeds", str(seed), "--arms", "stimulus", "--noise-amplitude", "0.5",
        "--stimulus-timing", condition.timing, "--stimulus-contrast", "0.9",
        "--ee-plasticity-bias", str(condition.bias), "--main-stimulus-ms", str(condition.duration_ms),
        "--ee-window-delay-ms", str(condition.delay_ms), "--out", str(folder),
    ]
    if record:
        command.append("--record-spikes")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    log_path = folder / f"seed{seed}_stimulus.log"
    with log_path.open("a", encoding="utf-8") as log:
        print(subprocess.list2cmdline(command), file=log, flush=True)
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{condition.name}, seed {seed} exited {result.returncode}. See {log_path}")
    return f"Trained {condition.name}, seed {seed}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "train", "analyze", "raster"), default="all")
    parser.add_argument("--run-dir", type=Path, default=Path("run"))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--densities", type=float, nargs="+", default=DENSITIES)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose a positive worker count and distinct nonnegative seeds")
    if args.stage == "raster" and RASTER_SEED not in args.seeds:
        parser.error(f"The published raster uses seed {RASTER_SEED}")
    if args.stage in ("all", "train"):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(train, args.run_dir, seed, condition)
                    for seed in args.seeds for condition in CONDITIONS]
            for job in as_completed(jobs):
                print(job.result(), flush=True)
    if args.stage in ("all", "analyze"):
        from analyze import write_scores

        write_scores(args.run_dir, args.seeds, CONDITIONS, args.densities, args.workers)
    if args.stage in ("all", "raster") and RASTER_SEED in args.seeds:
        from plot_raster import plot_raster

        snapshot = f"seed{RASTER_SEED}_stimulus.npz"
        original = args.run_dir / CANDIDATE / snapshot
        replay = args.run_dir / "raster-trace" / snapshot
        trace = replay if replay.exists() else original
        plot_raster(trace, args.run_dir / "spike-raster.png", original)


if __name__ == "__main__":
    main()
