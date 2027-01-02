"""Check the noise measurement of us_sim.channel_noise on phantoms whose noise is known.

Nobody knows the true noise of the PICMUS phantom data. So the measurement is first tried on
simulated phantoms of the same kind (array, angles, record length, loss, cysts), with noise of a
known level:

    python -m us_sim.noise_check             # 4 phantoms, 6 noise levels
    python -m us_sim.noise_check --quick     # 1 sparse phantom, only to see that it works
    python -m us_sim.noise_check --resume    # continue a stopped run of the same command

Each level is measured in three cases:

* constant: white noise, equally strong at all depths
* gain: noise that is weaker at high frequencies, and a time-gain compensation of 4 dB/cm
* mismatch: constant noise, but the measurement assumes a sound speed that is 2 % too high, and
  the echoes arrive 0.3 us later than it expects

The command also translates the noise level of PR 1 (rms of the noise over rms of the noise-free
record) into the per-channel SNR, for the phantom of the PR 1 table.

It writes results.json and manifest.json into a new folder under data/ml_beamforming/.
us_sim.noise_check_analysis turns that folder into tables.
"""

from __future__ import annotations

import argparse
import os
from functools import partial
from pathlib import Path

import numpy as np

from . import channel_noise as cn
from . import picmus
from .checkpoint import run_tasks
from .probe import linear_array
from .runs import DATA_FOLDER, code_version, in_parallel, software_versions, write_run
from .simulate import channel_data, cyst_phantom, n_samples_for

RUN_VERSION = "noise-check-v1"  # change it whenever the measurement changes

# The simulated phantom, like the PICMUS phantom with its two dark cysts
CYSTS = picmus.CYSTS["phantom-cysts"]
RADIUS = picmus.CYST_RADIUS["phantom-cysts"]  # m
ELEMENTS = linear_array(128, picmus.PITCH)
N_SAMPLES = 3328  # length of the PICMUS records: 123 mm of depth
FIELD = ((-19e-3, 19e-3), (3e-3, 123e-3))  # lateral range and depth range with scatterers, m
LOSS = 0.5  # dB/cm/MHz
BANDWIDTH = 0.33  # of the received pulse, as a fraction of the centre frequency
DEEP = (108e-3, 122e-3)  # depth range where the loss leaves no echo, m

CASES = ("constant", "gain", "mismatch")
SCATTERERS, SPARSE = 11400, 1500  # 2.5 per square millimetre; the quick run takes fewer
PHANTOMS, LEVELS = 4, (0.0, 10.0, 20.0, 25.0, 30.0, 35.0)  # known per-channel SNR, dB
PR1_PHANTOMS = 5  # as in the PR 1 table


def background() -> np.ndarray:
    """Elements beside both cysts, which lie almost exactly under the array centre."""
    return cn.background_elements(ELEMENTS, 0.0, RADIUS)


def transmission(seed: int, scatterers: int, angle: float) -> np.ndarray:
    """Noise-free signals of the background elements for one steered wave."""
    rng = np.random.default_rng(seed)  # the same phantom for every angle
    # Random scatterers over the whole field, as many as asked for
    (x_low, x_high), (z_low, z_high) = FIELD
    x, z = rng.uniform(x_low, x_high, scatterers), rng.uniform(z_low, z_high, scatterers)
    strength = rng.standard_normal(scatterers)
    # The cysts are dark: nothing inside them scatters
    for center_x, center_z in CYSTS:
        strength[np.hypot(x - center_x, z - center_z) < RADIUS] = 0.0
    rf = channel_data(
        ELEMENTS[background()], np.column_stack([x, np.zeros(scatterers), z]), strength,
        picmus.FS, N_SAMPLES, picmus.F0, BANDWIDTH, angle, LOSS, picmus.ELEMENT_WIDTH)
    return rf.astype(np.float32)  # half the memory, still far more precise than the noise


def measure_case(
    clean: np.ndarray, seed: int, case: str, depth: float, levels: tuple[float, ...]
) -> list[dict]:
    """Known and measured SNR of one phantom at one cyst depth (m), one row per noise level."""
    fs, band = picmus.FS, cn.receive_band(picmus.F0)
    # Other noise for every phantom, case and depth, but the same noise for all levels
    rng = np.random.default_rng([seed, CASES.index(case), round(depth * 1e6)])
    noise = rng.standard_normal(clean.shape, dtype=np.float32)  # single precision saves memory
    assumed_c = picmus.C
    if case == "gain":
        # Amplifiers pass less noise at high frequencies: half the power at 6 MHz
        f = np.fft.rfftfreq(N_SAMPLES, 1.0 / fs)
        passed = np.float32(1.0 / np.sqrt(1.0 + (f / 6e6) ** 4))
        noise = np.fft.irfft(np.fft.rfft(noise) * passed, N_SAMPLES).astype(np.float32)
        # The scanner amplifies late echoes and their noise more: 4 dB per cm, at most 40 dB
        depth_cm = 100.0 * np.arange(N_SAMPLES) / fs * picmus.C / 2.0
        gain = np.float32(10.0 ** (np.minimum(4.0 * depth_cm, 40.0) / 20.0))
        clean, noise = clean * gain, noise * gain
    elif case == "mismatch":
        assumed_c = 1.02 * picmus.C  # the measurement believes in a wrong sound speed
        late = round(0.3e-6 * fs)  # samples by which the echoes arrive later than expected
        clean = np.concatenate([np.zeros_like(clean[..., :late]), clean[..., :-late]], axis=-1)
    # The known SNR of the noise as drawn: speckle at the cyst's depth, 0 degree transmission
    gate = cn.depth_gate(N_SAMPLES, fs, depth - RADIUS, depth + RADIUS)
    straight = len(clean) // 2
    drawn_db = cn.known_snr_db(clean[straight : straight + 1], noise, fs, band, gate)
    deep = cn.depth_gate(N_SAMPLES, fs, *DEEP)
    rows = []
    for level in levels:
        # Scale the noise to the wanted SNR, then measure as if only the sum were known
        rf = clean + noise * 10.0 ** ((drawn_db - level) / 20.0)
        measured = cn.measure_snr(
            rf, ELEMENTS[background()], picmus.ANGLES, fs, picmus.F0, depth, RADIUS, deep,
            assumed_c)
        rows.append({"seed": seed, "case": case, "known_snr_db": level, **measured})
    return rows


def measure_phantom(
    seed: int, scatterers: int, levels: tuple[float, ...], workers: int
) -> list[dict]:
    """Simulate one phantom at all 75 angles and measure every case, depth and level."""
    jobs = [(seed, scatterers, angle) for angle in picmus.ANGLES]
    clean = np.stack(list(in_parallel(transmission, jobs, workers)))
    jobs = [(clean, seed, case, z, levels) for case in CASES for _, z in CYSTS]
    return [row for rows in in_parallel(measure_case, jobs, workers) for row in rows]


def pr1_snr(phantoms: int) -> list[float]:
    """Per-channel SNR (dB) of the PR 1 phantom when noise and noise-free record have equal rms."""
    elements, fs, f0 = linear_array(64, 0.3e-3), 40e6, 5e6
    radius, depth = 2e-3, 20e-3  # of the cyst, m
    n_samples = n_samples_for(0.030, fs)
    beside = cn.background_elements(elements, 0.0, radius)
    gate = cn.depth_gate(n_samples, fs, depth - radius, depth + radius)
    levels = []
    for seed in range(phantoms):
        points, strength = cyst_phantom(
            9000, (-12e-3, 12e-3), (10e-3, 28e-3), (0.0, depth), radius, seed)
        rf = channel_data(elements, points, strength, fs, n_samples, f0)
        # White noise with the rms of the whole record. Many records make its power exact.
        rng = np.random.default_rng([seed, 1])
        noise = np.sqrt(np.mean(rf**2)) * rng.standard_normal((50, len(beside), n_samples))
        levels.append(cn.known_snr_db(rf[None, beside], noise, fs, cn.receive_band(f0), gate))
    return levels


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Check the noise measurement at known noise")
    parser.add_argument("--output", type=Path, help="new folder for the results (default: "
                        "noise-check-v1 or noise-check-quick under data/ml_beamforming)")
    parser.add_argument("--quick", action="store_true",
                        help="one sparse phantom and two levels; not for analysis")
    parser.add_argument("--seed", type=int, default=0,
                        help="number of the first phantom; 100 gives independent ones (default: 0)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="parallel processes (default: CPU count minus one)")
    parser.add_argument("--resume", action="store_true",
                        help="continue a stopped run of the same command")
    args = parser.parse_args(argv)
    output = args.output or DATA_FOLDER / ("noise-check-quick" if args.quick else RUN_VERSION)
    phantoms, scatterers, levels = (
        (1, SPARSE, (10.0, 20.0)) if args.quick else (PHANTOMS, SCATTERERS, LEVELS))
    # Everything needed to repeat the run. A stopped run resumes only if all of it is the same.
    manifest = {
        "run_version": RUN_VERSION, "commit": code_version(), "quick": args.quick,
        "seed": args.seed, "phantoms": phantoms, "scatterers": scatterers, "levels_db": levels,
        "cases": CASES, "versions": software_versions(),
    }
    # One task per phantom, so a stopped run loses at most the phantom in work
    seeds = range(args.seed, args.seed + phantoms)
    tasks = {f"phantom-{seed}": partial(measure_phantom, seed, scatterers, levels, args.workers)
             for seed in seeds}
    tasks["pr1"] = partial(pr1_snr, 1 if args.quick else PR1_PHANTOMS)

    def write(results: dict) -> None:
        # The rows of all phantoms in one list, and the levels of the PR 1 phantom
        rows = [row for key in tasks if key != "pr1" for row in results[key]]
        write_run(output, manifest, {"rows": rows, "pr1_snr_at_ratio_1_db": results["pr1"]})

    run_tasks(output, manifest, tasks, args.resume, write)
    print(f"Wrote {output}. Next: python -m us_sim.noise_check_analysis {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
