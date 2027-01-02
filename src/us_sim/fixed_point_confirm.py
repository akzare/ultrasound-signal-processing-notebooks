"""Test the chosen word lengths once on new phantoms, then confirm them once on PICMUS.

    python -m us_sim.fixed_point_confirm             # needs the files of us_sim.fetch_picmus
    python -m us_sim.fixed_point_confirm --quick     # 1 simulated phantom; never opens PICMUS
    python -m us_sim.fixed_point_confirm --resume    # continue a stopped run of the same command

The format and all integer tables come from fixed_point_format.json, which us_sim.fixed_point_study
wrote. No option changes them. The reference is floating-point DAS on the same recording, at 1, 11
and 75 angles. Now the full limits count:

1. Test: 8 simulated phantoms that the study did not use, each without and with noise.
2. Confirmation: the four PICMUS files. If the test fails, they stay closed.

It writes all changes (results.json) and manifest.json into a new folder under data/ml_beamforming/.
us_sim.fixed_point_analysis turns the folder into tables.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import fixed_point, picmus
from .beamform import analytic_signal
from .channel_noise import background_elements, depth_gate, known_snr_db, receive_band
from .checkpoint import Steps
from .fixed_point import Format, Tables, read_format
from .fixed_point_study import (
    CYST_RADIUS, ELEMENTS, LIMITS, QUICK_SEED, Targets, prepare, simulate, targets, try_formats,
    used_share)
from .picmus_validation import check_files
from .runs import (
    DATA_FOLDER, code_version, file_sha256, shared_workers, software_versions, write_run)

RUN_VERSION = "fixed-point-confirm-v1"  # change it whenever the measurement changes
SEEDS = tuple(range(500, 508))  # phantoms of the test. The study chose with others
# The noise: per-channel SNR in the speckle beside the cyst at this depth, after the receive filter
SNR_DB, NOISE_DEPTH = 25.0, 42.5e-3  # dB, m


def add_noise(rf: np.ndarray, seed: int) -> np.ndarray:
    """The recording of a simulated phantom with noise, equally strong everywhere.

    The noise lies in the receive band, because PICMUS was filtered before it was published.
    """
    band = receive_band(picmus.F0)
    rng = np.random.default_rng([seed, 1])
    noise = np.empty_like(rf)
    for wave in range(len(rf)):
        white = rng.standard_normal(rf.shape[1:])
        noise[wave] = analytic_signal(white, picmus.FS, band=band).real
    # Strength of the speckle in the wave without steering, recorded beside the cyst
    straight = list(picmus.ANGLE_SETS[1])
    beside = background_elements(ELEMENTS, 0.0, CYST_RADIUS)
    gate = depth_gate(rf.shape[-1], picmus.FS, NOISE_DEPTH - CYST_RADIUS, NOISE_DEPTH + CYST_RADIUS)
    drawn = known_snr_db(rf[straight][:, beside], noise[:, beside], picmus.FS, band, gate)
    return rf + noise * np.float32(10.0 ** ((drawn - SNR_DB) / 20.0))


def measure(
    rf: np.ndarray, places: Targets, path: Path, fmt: Format, tables: Tables,
    counts: tuple[int, ...], parallel: Callable
) -> list[dict]:
    """Changes of all scores for one recording: one record per number of angles."""
    case = prepare(rf, path, places, {fmt.gain: counts}, parallel)
    [changes] = try_formats([case], [fmt], [tables], counts, parallel)
    path.unlink()  # the copy of the recording is not needed any more
    return changes


def measure_phantom(seed: int, *args) -> dict[str, list[dict]]:
    """Changes for one simulated phantom, without and with noise."""
    parallel = args[-1]
    rf = simulate(seed, parallel)
    return {"without noise": measure(rf, targets(), *args),
            "with noise": measure(add_noise(rf, seed), targets(), *args)}


def measure_picmus(name: str, folder: Path, *args) -> list[dict]:
    """Changes for one PICMUS file."""
    data = picmus.load(folder / picmus.FILES[name].name)
    # The integer tables belong to this array, these angles and this sampling rate
    same = (np.allclose(data.elements, ELEMENTS, atol=1e-7)
            and np.allclose(data.angles, picmus.ANGLES, atol=1e-6)
            and (data.fs, data.c) == (picmus.FS, picmus.C))
    if not same:
        raise ValueError(f"{name}: the integer tables do not fit this recording")
    places = Targets(picmus.POINTS.get(name, ()), picmus.CYSTS.get(name, ()),
                     picmus.CYST_RADIUS.get(name, 0.0))
    return measure(data.rf, places, *args)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Test the chosen word lengths and confirm them")
    parser.add_argument("--data", type=Path, default=picmus.DATA_FOLDER,
                        help="folder with the PICMUS files "
                        f"(default: {picmus.DATA_FOLDER.as_posix()})")
    parser.add_argument("--output", type=Path, help="new folder for the results (default: fixed-"
                        "point-confirm-v1 or fixed-point-confirm-quick under data/ml_beamforming)")
    parser.add_argument("--quick", action="store_true",
                        help="one simulated phantom at 1 and 11 angles; never opens PICMUS")
    parser.add_argument("--workers", type=int, default=max(1, min(5, (os.cpu_count() or 2) - 1)),
                        help="parallel processes (default: CPU count minus one, at most 5)")
    parser.add_argument("--resume", action="store_true",
                        help="continue a stopped run of the same command")
    args = parser.parse_args(argv)
    output = args.output or DATA_FOLDER / (
        "fixed-point-confirm-quick" if args.quick else RUN_VERSION)
    seeds, counts = ((QUICK_SEED,), (1, 11)) if args.quick else (SEEDS, (1, 11, 75))
    fmt, tables = read_format(fixed_point.FORMAT_FILE)
    if not args.quick:
        check_files(args.data)  # before any work, so a missing file does not stop the run later
    # Everything needed to repeat the run. A stopped run resumes only if all of it is the same.
    manifest = {
        "run_version": RUN_VERSION, "commit": code_version(), "quick": args.quick,
        "phantoms": seeds, "angles": counts, "snr_db": SNR_DB, "limits": LIMITS,
        "format_file_sha256": file_sha256(fixed_point.FORMAT_FILE),
        "versions": software_versions(),
        "data": {"commit": picmus.COMMIT,
                 "sha256": {name: file.sha256 for name, file in picmus.FILES.items()}},
    }
    steps = Steps(output, manifest, args.resume)
    copy = steps.checkpoint.folder / "recording.npy"  # the recording in work, for all processes
    with shared_workers(args.workers) as parallel:
        rest = (copy, fmt, tables, counts, parallel)
        test = {str(seed): steps.run(f"phantom-{seed}", lambda: measure_phantom(seed, *rest))
                for seed in seeds}
        share = used_share([record for phantom in test.values() for records in phantom.values()
                            for record in records])
        confirmation = {}
        if args.quick:
            print("Quick run: PICMUS is not used.")
        elif share > 1.0:
            print("The test on simulated phantoms failed. PICMUS stays closed.")
        else:
            confirmation = {name: steps.run(name, lambda: measure_picmus(name, args.data, *rest))
                            for name in picmus.FILES}
    write_run(output, manifest, {"test": test, "picmus": confirmation})
    steps.checkpoint.remove()
    print(f"Wrote {output}. Next: python -m us_sim.fixed_point_analysis {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
