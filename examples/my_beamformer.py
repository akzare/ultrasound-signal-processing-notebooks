"""A simple beamformer, scored beside our delay-and-sum (DAS). Replace it with your own.

    python examples/my_beamformer.py                        # simulated data, no download
    python examples/my_beamformer.py --seed 1               # the same phantom with other speckle
    python examples/my_beamformer.py --picmus data/picmus   # real phantom, after fetch_picmus

Tune your beamformer on the simulated data, with several seeds. Keep PICMUS for one test at the
end: it holds a single phantom, and a method that was tuned on it says little about other data.

``us_sim.beamformer_score`` explains what your function receives.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

from us_sim import beamformer_score


def my_beamformer(rf, elements, angle, fs, c, pixels):
    """Delay-and-sum with all elements at every depth and equal weights.

    One wave goes in, one complex value per pixel comes out.
    """
    signals = hilbert(rf, axis=1)  # complex signals, whose magnitude is the strength of the echo
    numbers = np.arange(rf.shape[1])  # of the samples
    x, z = pixels[:, 0], pixels[:, 2]
    # Time from sample 0 until the plane wave reaches each pixel, s
    way_there = (x * np.sin(angle) + z * np.cos(angle)) / c
    total = np.zeros(len(pixels), dtype=complex)
    for signal, element in zip(signals, elements):
        # Time from each pixel back to this element, s
        way_back = np.hypot(x - element[0], z - element[2]) / c
        # Read the signal at the moment when the echo of each pixel arrives
        total += np.interp((way_there + way_back) * fs, numbers, signal)
    return total


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Score my_beamformer beside our DAS")
    parser.add_argument("--seed", type=int, default=0, help="random numbers of the simulated data")
    parser.add_argument("--picmus", type=Path, metavar="FOLDER",
                        help="use the real phantom: folder of the files of us_sim.fetch_picmus")
    args = parser.parse_args(argv)
    start = time.perf_counter()
    scores = beamformer_score.score_beamformer(my_beamformer, args.picmus, args.seed)
    print(beamformer_score.format_scores(scores))
    print(f"Done in {time.perf_counter() - start:.0f} s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
