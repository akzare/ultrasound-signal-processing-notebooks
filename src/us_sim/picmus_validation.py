"""Beamform the PICMUS data with us_sim.beamform and measure the noise of the phantom data.

    python -m us_sim.picmus_validation             # 1, 11 and 75 angles, full images
    python -m us_sim.picmus_validation --quick     # 1 and 11 angles, every 4th pixel
    python -m us_sim.picmus_validation --resume    # continue a stopped run of the same command

It needs the four files of us_sim.fetch_picmus and refuses a file with a wrong checksum. Two kinds
of images are formed, both with f/1.75 and the Tukey 25 % window of the published images:

* published: no receive filter and no division by the weights, like the code of the challenge
* filtered: with the receive filter of this project, divided by the sum of the weights

It writes the images (arrays.npz), the noise measurements (results.json) and manifest.json into a
new folder under data/ml_beamforming/. us_sim.picmus_analysis compares them with published values.
"""

from __future__ import annotations

import argparse
import os
from functools import partial
from pathlib import Path

import numpy as np

from . import channel_noise as cn
from . import picmus
from .beamform import das, pixel_grid
from .checkpoint import run_tasks
from .runs import (
    DATA_FOLDER, code_version, file_sha256, in_parallel, software_versions, write_run)

RUN_VERSION = "picmus-v1"  # change it whenever the measurement changes

# Options of das for the two kinds of images. Eight times finer sampling makes the linear
# interpolation as good as the splines of the published images.
IMAGE_KINDS = {
    "published": {"normalise": False},
    "filtered": {"band": cn.receive_band(picmus.F0)},
}
COMMON = {"f_number": picmus.F_NUMBER, "window": "tukey25", "upsample": 8}

# Depths where the noise is measured, m. Phantom: the two cysts and other depths, to see whether
# the noise changes with depth. Simulation: between the rows of cysts.
NOISE_DEPTHS = {
    "phantom-cysts": (10e-3, 15.05e-3, 20e-3, 25e-3, 30e-3, 35e-3, 42.55e-3, 48e-3),
    "simulated-cysts": (24e-3, 36e-3),
}
HALF_DEPTH = 2e-3  # the measurement covers the depth of a phantom cyst, m
DEEP = (108e-3, 122e-3)  # depth range of the phantom records where the loss leaves no echo, m
# Depth ranges for the noise level of PR 1, m. The first 5 mm hold the ringing of the probe.
RECORD_PARTS = {"5 to 50 mm": (5e-3, 50e-3), "5 mm to the end": (5e-3, 1.0)}


def beamform_one(
    rf: np.ndarray, elements: np.ndarray, angle: float, fs: float, c: float, step: int
) -> dict[str, np.ndarray]:
    """Complex images of one transmission, one per kind. ``step`` 4 forms every 4th pixel."""
    x, z = (axis[::step] for axis in picmus.image_axes())
    points = pixel_grid(x, z)
    # Single precision halves the memory and is far more precise than the comparison needs
    return {
        kind: das(rf, elements, points, fs, angle, c=c, **COMMON, **options).astype(np.complex64)
        for kind, options in IMAGE_KINDS.items()
    }


def form_images(
    data: picmus.Recording, counts: tuple[int, ...], step: int, workers: int
) -> dict[str, np.ndarray]:
    """Envelope images for every kind and number of angles, named ``<kind>.<angles>``."""
    # The transmissions that any of the images needs
    needed = sorted({k for count in counts for k in picmus.ANGLE_SETS[count]})
    jobs = [(data.rf[k], data.elements, data.angles[k], data.fs, data.c, step) for k in needed]
    sums = {}
    for k, images in zip(needed, in_parallel(beamform_one, jobs, workers)):
        for count in counts:
            if k not in picmus.ANGLE_SETS[count]:
                continue
            # Compounding: add up the complex images of the transmissions
            for kind, image in images.items():
                name = f"{kind}.{count}"
                sums[name] = sums.get(name, 0) + image
    return {name: np.abs(total).astype(np.float32) for name, total in sums.items()}


def measure_noise(name: str, data: picmus.Recording, workers: int) -> dict:
    """Per-channel SNR at several depths and, for the phantom, the noise level of PR 1."""
    # Elements beside a phantom cyst. The simulated data has no cyst at the depths used here.
    beside = cn.background_elements(data.elements, 0.0, picmus.CYST_RADIUS["phantom-cysts"])
    rf, elements = data.rf[:, beside], data.elements[beside]
    n_samples = data.rf.shape[-1]
    # Only the phantom records are long enough to hold a part without echoes
    deep = cn.depth_gate(n_samples, data.fs, *DEEP, data.c)
    deep = deep if deep.any() else None
    jobs = [(rf, elements, data.angles, data.fs, data.f0, depth, HALF_DEPTH, deep, data.c)
            for depth in NOISE_DEPTHS[name]]
    result = {"depths": list(in_parallel(cn.measure_snr, jobs, workers))}
    if deep is not None:
        # All elements of the 0 degree transmission, as in PR 1
        straight = int(np.argmin(np.abs(data.angles)))
        result["record_ratio"] = {
            part: cn.record_ratio(
                data.rf[straight : straight + 1], data.fs, data.f0,
                cn.depth_gate(n_samples, data.fs, *limits, data.c), deep)
            for part, limits in RECORD_PARTS.items()
        }
    return result


def measure_file(
    name: str, folder: Path, counts: tuple[int, ...], step: int, workers: int
) -> dict[str, dict]:
    """All images of one file and, for the files with cysts, its noise."""
    data = picmus.load(folder / picmus.FILES[name].name)
    return {
        "images": form_images(data, counts, step, workers),
        "noise": measure_noise(name, data, workers) if name in NOISE_DEPTHS else {},
    }


def check_files(folder: Path, names: tuple[str, ...] = tuple(picmus.FILES)) -> None:
    """Stop with a clear message if a data file is missing or has a wrong checksum."""
    # Before any work, so a missing file does not stop the run in the middle
    for file in (picmus.FILES[name] for name in names):
        path = folder / file.name
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run python -m us_sim.fetch_picmus first")
        if file_sha256(path) != file.sha256:
            raise ValueError(f"{path} has a wrong checksum: delete it and download it again")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Beamform PICMUS and measure its channel noise")
    parser.add_argument("--data", type=Path, default=picmus.DATA_FOLDER,
                        help="folder with the PICMUS files "
                        f"(default: {picmus.DATA_FOLDER.as_posix()})")
    parser.add_argument("--output", type=Path, help="new folder for the results (default: "
                        "picmus-v1 or picmus-quick under data/ml_beamforming)")
    parser.add_argument("--quick", action="store_true",
                        help="1 and 11 angles and every 4th pixel; not for analysis")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="parallel processes (default: CPU count minus one)")
    parser.add_argument("--resume", action="store_true",
                        help="continue a stopped run of the same command")
    args = parser.parse_args(argv)
    output = args.output or DATA_FOLDER / ("picmus-quick" if args.quick else RUN_VERSION)
    counts, step = ((1, 11), 4) if args.quick else ((1, 11, 75), 1)
    check_files(args.data)
    # Everything needed to repeat the run. A stopped run resumes only if all of it is the same.
    manifest = {
        "run_version": RUN_VERSION, "commit": code_version(), "quick": args.quick,
        "angles": counts, "pixel_step": step, "common_options": COMMON,
        "image_kinds": IMAGE_KINDS, "versions": software_versions(),
        "data": {"commit": picmus.COMMIT,
                 "sha256": {name: file.sha256 for name, file in picmus.FILES.items()}},
    }
    # One task per file, so a stopped run loses at most the file in work
    tasks = {name: partial(measure_file, name, args.data, counts, step, args.workers)
             for name in picmus.FILES}

    def write(results: dict) -> None:
        # Images get the name <file>.<kind>.<angles>
        images = {f"{name}.{key}": image for name, result in results.items()
                  for key, image in result["images"].items()}
        noise = {name: result["noise"] for name, result in results.items() if result["noise"]}
        write_run(output, manifest, {"noise": noise}, images)

    run_tasks(output, manifest, tasks, args.resume, write)
    print(f"Wrote {output}. Next: python -m us_sim.picmus_analysis {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
