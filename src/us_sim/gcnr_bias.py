"""Measure how much gCNR and the KS distance overstate the contrast of small regions.

Both scores ask how far apart two sets of pixels are. With few independent speckle cells the
two sets also differ by chance, and the scores count that as contrast. This command scores many
pairs of simulated speckle regions, whose exact score is known:

    python -m us_sim.gcnr_bias            # 2000 pairs per case
    python -m us_sim.gcnr_bias --quick    # 50 pairs, only to see that the command works

It writes scores.csv (one row per scored pair) and manifest.json (settings, code version and a
checksum) into a new folder under data/ml_beamforming/. us_sim.gcnr_bias_analysis turns that
folder into tables.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from scipy.ndimage import gaussian_filter

from .image import gcnr, ks_distance

DATA_FOLDER = Path("data/ml_beamforming")  # default place for results, from the repository root
RUN_VERSION = "gcnr-bias-v1"  # change it whenever the measurement changes
COLUMNS = ("cells", "pixels_per_cell", "power_ratio", "pair", "gcnr", "ks_distance")

POWER_RATIOS = (1, 2, 4, 10, 100)  # echo power of the background over the lesion: 0 to 20 dB
# One case per line: speckle cells per region, speckle blur in pixels, power ratios
CASES = (
    # Three region sizes at every contrast
    (16, 3.0, POWER_RATIOS),
    (30, 3.0, POWER_RATIOS),
    (60, 3.0, POWER_RATIOS),
    # The smallest region without contrast, sampled more coarsely and more finely
    (16, 0.4, (1,)),
    (16, 0.8, (1,)),
    (16, 1.5, (1,)),
    (16, 6.0, (1,)),
)


def exact_score(power_ratio: float) -> float:
    """Exact score, the same for both measures, of speckle with this ratio of echo powers (>= 1)."""
    if power_ratio == 1:
        return 0.0  # identical regions
    # Speckle power is exponentially distributed. The two densities cross once, and the score is
    # the gap between the two cumulative distributions at the crossing.
    r = power_ratio
    return r ** (-1 / (r - 1)) * (1 - 1 / r)


def pixels_per_cell(blur_px: float) -> float:
    """Area in pixels over which speckle with a Gaussian blur of ``blur_px`` stays correlated."""
    return 2.0 * np.pi * blur_px**2


def speckle_region(rng: np.random.Generator, cells: int, blur_px: float = 3.0) -> np.ndarray:
    """Envelope pixels of a round region that holds ``cells`` independent speckle cells."""
    n_pixels = round(cells * pixels_per_cell(blur_px))
    # Half width of a noise patch around the region, with a margin for the edge of the blur
    half = int(np.sqrt(n_pixels / np.pi) + 4.0 * blur_px) + 1
    y, x = np.mgrid[-half : half + 1, -half : half + 1]  # pixel offsets from the centre
    # Speckle is blurred complex noise: blur the real and the imaginary part separately
    real, imaginary = gaussian_filter(rng.standard_normal((2, *x.shape)), (0, blur_px, blur_px))
    envelope = np.hypot(real, imaginary)
    # The n_pixels pixels nearest to the centre form the round region
    nearest = np.argsort(np.hypot(x, y), axis=None, kind="stable")[:n_pixels]
    return envelope.ravel()[nearest]


def measure(cells: int, power_ratios, pairs: int, blur_px: float = 3.0, seed: int = 0):
    """Scores ``(pairs, len(power_ratios), 2)`` of simulated region pairs: gCNR, KS distance.

    Both regions of a pair hold ``cells`` speckle cells.
    """
    rng = np.random.default_rng([seed, cells])
    scores = np.zeros((pairs, len(power_ratios), 2))
    for k in range(pairs):
        lesion = speckle_region(rng, cells, blur_px)
        background = speckle_region(rng, cells, blur_px)
        for i, ratio in enumerate(power_ratios):
            # Darken the lesion: the amplitude falls with the square root of the power ratio
            dark = lesion / np.sqrt(ratio)
            scores[k, i] = gcnr(dark, background), ks_distance(dark, background)
    return scores


def code_version() -> str | None:
    """Git commit of this code, ending in -dirty if files were changed since; None without git."""
    command = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    try:
        folder = Path(__file__).parent
        run = subprocess.run(command, cwd=folder, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None  # git is missing, or the code is not in a repository
    return run.stdout.strip()


def write_run(output: Path, pairs: int, seed: int, workers: int) -> None:
    """Measure every case and write scores.csv and manifest.json into the new folder ``output``."""
    if output.exists():  # never overwrite or mix results
        raise FileExistsError(f"{output} already exists: choose a new folder, or delete it first")
    rows = []
    with ProcessPoolExecutor(workers) as pool:  # measure several cases at the same time
        jobs = [pool.submit(measure, cells, ratios, pairs, blur, seed)
                for cells, blur, ratios in CASES]
        for (cells, blur, ratios), job in zip(CASES, jobs):
            scores = job.result()  # waits until this case is done
            sampling = round(pixels_per_cell(blur), 2)
            print(f"done: {cells} cells, {sampling} pixels per cell", flush=True)
            # One row per contrast and pair
            for i, ratio in enumerate(ratios):
                for k, (g, ks) in enumerate(scores[:, i]):
                    rows.append((cells, sampling, ratio, k, f"{g:.6f}", f"{ks:.6f}"))
    # The folder is created last, so an interrupted run leaves nothing behind
    output.mkdir(parents=True)
    with (output / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    # Everything needed to repeat the run and to notice a changed or cut-off file
    manifest = {
        "run_version": RUN_VERSION,
        "commit": code_version(),
        "pairs": pairs,
        "seed": seed,
        "cases": [{"cells": cells, "blur_px": blur, "power_ratios": ratios}
                  for cells, blur, ratios in CASES],
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__},
        "scores_sha256": hashlib.sha256((output / "scores.csv").read_bytes()).hexdigest(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Measure the bias of gCNR and KS distance")
    parser.add_argument("--output", type=Path, help="new folder for the results (default: "
                        "gcnr-bias-v1 or gcnr-bias-quick under data/ml_beamforming)")
    parser.add_argument("--quick", action="store_true",
                        help="50 pairs per case instead of 2000; not for analysis")
    parser.add_argument("--seed", type=int, default=0,
                        help="another seed gives an independent run (default: 0)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="parallel processes (default: CPU count minus one)")
    args = parser.parse_args(argv)
    output = args.output or DATA_FOLDER / ("gcnr-bias-quick" if args.quick else "gcnr-bias-v1")
    write_run(output, pairs=50 if args.quick else 2000, seed=args.seed, workers=args.workers)
    print(f"Wrote {output}. Next: python -m us_sim.gcnr_bias_analysis {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
