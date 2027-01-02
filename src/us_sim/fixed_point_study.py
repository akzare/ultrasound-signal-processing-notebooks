"""Find the shortest word lengths with which whole-number DAS still gives the same image.

    python -m us_sim.fixed_point_study             # 8 simulated phantoms
    python -m us_sim.fixed_point_study --quick     # 1 phantom, few values: only to see it work
    python -m us_sim.fixed_point_study --resume    # continue a stopped run of the same command

It uses simulated phantoms only and never opens PICMUS. The reference is floating-point DAS on the
same recording. A format passes if no score changes by more than 70 % of these limits:

* contrast 0.5 dB and KS distance 0.01, for every cyst
* lateral and axial width 2 %, for every point, through the same pixel in both images
* gCNR 0.01, for the mean over the cysts of an image

The steps, at 1 and 11 angles:

1. One setting at a time, all others at their finest value.
2. All together: start with the coarsest value of every setting that passed alone. While the
   combination fails, make one setting finer: the one that lowers the largest change most.
3. Make it smaller: try every setting one step coarser, always in the same order, until none can.
4. Check the result at 75 angles too. If that fails, repeat steps 2 and 3 with 75 angles included.

It writes all changes (results.json), the chosen format with its integer tables (format.json) and
manifest.json into a new folder under data/ml_beamforming/. While it runs, the recordings need about
500 MB beside that folder. us_sim.fixed_point_analysis turns the folder into tables.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

from . import picmus
from .beamformer_score import our_das, pixels_around_targets
from .checkpoint import Steps
from .fixed_point import (
    DEPTH_GAIN, N_SAMPLES, Format, Tables, depth_gain, filter_echoes, find_echoes, format_text,
    input_scale, make_tables, quantize, weigh_and_add)
from .image import contrast_db, gcnr, ks_distance, width_at
from .probe import linear_array
from .runs import DATA_FOLDER, code_version, shared_workers, software_versions, write_run
from .simulate import channel_data

RUN_VERSION = "fixed-point-study-v1"  # change it whenever the study changes
SEEDS = tuple(range(400, 408))  # phantoms for choosing. us_sim.fixed_point_confirm tests others
QUICK_SEED = 900  # phantom of the quick runs, used for nothing else

# Largest change that counts as the same image: dB, or a share of 1
LIMITS = {"contrast_db": 0.5, "ks_distance": 0.01, "gcnr": 0.01, "lateral": 0.02, "axial": 0.02}
RESERVE = 0.7  # share of the limits that the choice may use

# Every setting with the values that are tried, from coarse to fine
SETTINGS = {
    "step_bits": tuple(range(7)),  # delay steps from 1 to 1/64 sample
    "sample_bits": tuple(range(8, 17)),
    "taps": (4, 6, 8, 10),
    "coefficient_bits": tuple(range(7, 13)),
    "weight_bits": tuple(range(4, 13)),
    "term_bits": tuple(range(8, 21)),
}
QUICK_SETTINGS = {
    "step_bits": (4, 6), "sample_bits": (8, 12, 16), "taps": (4, 6, 10),
    "coefficient_bits": (7, 9, 12), "weight_bits": (4, 6, 12), "term_bits": (8, 12, 20)}
# Order of step 3: what needs most memory and multiplications comes first
ORDER = ("sample_bits", "taps", "term_bits", "coefficient_bits", "weight_bits", "step_bits")
BITS_WITHOUT_GAIN = tuple(range(10, 17))  # sample bits for the comparison without depth gain

# The simulated phantom, as lateral position and depth in m: speckle, two dark cysts, two cysts that
# are 9 dB weaker, and five bright points
FIELD = ((-19e-3, 19e-3), (3e-3, 52e-3))
DARK_CYSTS = ((0.0, 15e-3), (0.0, 42.5e-3))
GREY_CYSTS, GREY_DB = ((-9e-3, 15e-3), (-9e-3, 42.5e-3)), -9.0
CYST_RADIUS = 2e-3
POINTS = tuple((9e-3, z * 1e-3) for z in (10, 20, 30, 40, 47))
POINT_STRENGTH = 12.0  # the scatterers of the speckle have a strength of 1 on average (rms)
DENSITY = 16e6  # scatterers per square metre
LOSS, BANDWIDTH = 0.5, 0.33  # dB/cm/MHz; width of the pulse spectrum over the centre frequency
RECORD = 1600  # samples of a simulated recording: 59 mm of depth
ELEMENTS = linear_array(128, picmus.PITCH)


@dataclass(frozen=True)
class Targets:
    """Places of points and cysts as (lateral, depth) in m."""

    points: tuple[tuple[float, float], ...] = ()
    cysts: tuple[tuple[float, float], ...] = ()
    cyst_radius: float = 0.0  # m


@dataclass(frozen=True)
class Regions:
    """The pixels that are formed, and which of them every score uses."""

    rows: np.ndarray  # of the formed pixels in the image
    columns: np.ndarray
    cysts: list[tuple[np.ndarray, np.ndarray]]  # numbers of the pixels inside and in the ring
    points: list[tuple[np.ndarray, np.ndarray, np.ndarray]]  # square of numbers, and its x and z


@dataclass(frozen=True)
class Case:
    """A recording on disk, and what floating-point DAS makes of it."""

    path: Path  # file with the samples (waves, elements, samples)
    regions: Regions
    scales: dict[float, float]  # factor in front of the rounding, by depth gain
    references: dict[tuple[float, int], np.ndarray]  # brightness, by depth gain and angles


# --- The simulated phantoms -------------------------------------------------------------------


def targets() -> Targets:
    """Targets of the simulated phantom."""
    return Targets(POINTS, DARK_CYSTS + GREY_CYSTS, CYST_RADIUS)


def scatterers(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Positions (m) and strengths of everything that echoes in the phantom ``seed``."""
    rng = np.random.default_rng(seed)
    (x_low, x_high), (z_low, z_high) = FIELD
    count = round(DENSITY * (x_high - x_low) * (z_high - z_low))
    x, z = rng.uniform(x_low, x_high, count), rng.uniform(z_low, z_high, count)
    strength = rng.standard_normal(count)
    for cysts, factor in ((DARK_CYSTS, 0.0), (GREY_CYSTS, 10.0 ** (GREY_DB / 20.0))):
        for center_x, center_z in cysts:
            strength[np.hypot(x - center_x, z - center_z) < CYST_RADIUS] *= factor
    # The bright points come on top
    point_x, point_z = np.transpose(POINTS)
    x, z = np.concatenate([x, point_x]), np.concatenate([z, point_z])
    strength = np.concatenate([strength, np.full(len(POINTS), POINT_STRENGTH)])
    return np.column_stack([x, np.zeros_like(x), z]), strength


def simulate_wave(seed: int, wave: int) -> np.ndarray:
    """Signals of all elements for one wave, without noise."""
    positions, strength = scatterers(seed)
    return channel_data(
        ELEMENTS, positions, strength, picmus.FS, RECORD, picmus.F0, BANDWIDTH,
        picmus.ANGLES[wave], LOSS, picmus.ELEMENT_WIDTH, fast=True).astype(np.float32)


def simulate(seed: int, parallel: Callable) -> np.ndarray:
    """Recording of a phantom with all 75 waves, ``(waves, elements, samples)``."""
    waves = range(len(picmus.ANGLES))
    return np.stack(list(parallel(simulate_wave, [seed] * len(waves), waves)))


# --- Scores and their changes -----------------------------------------------------------------


def find_regions(places: Targets) -> Regions:
    """The pixels around the targets. Only these are formed, to save time."""
    x, z = picmus.image_axes()
    used = pixels_around_targets(places, x, z)
    number = np.full(used.shape, -1)
    number[used] = np.arange(used.sum())  # place of every formed pixel in the list
    cysts = [tuple(number[mask] for mask in picmus.cyst_masks(x, z, center, places.cyst_radius))
             for center in places.cysts]
    points = []
    for position in places.points:
        area = picmus.point_mask(x, z, position)
        rows, columns = np.flatnonzero(area.any(axis=1)), np.flatnonzero(area.any(axis=0))
        points.append((number[np.ix_(rows, columns)], x[columns], z[rows]))
    return Regions(*np.nonzero(used), cysts, points)


def _width_change(before: np.ndarray, after: np.ndarray, axis: np.ndarray) -> float:
    """Relative change of the -6 dB width; NaN, which fails every limit, without a clear lobe."""
    try:
        return width_at(after, axis) / width_at(before, axis) - 1.0
    except ValueError:
        return float("nan")


def compare(reference: np.ndarray, image: np.ndarray, regions: Regions) -> dict[str, list[float]]:
    """Change of every score from ``reference`` to ``image``: the brightness of the formed pixels.

    ``gcnr`` is the change of the mean over the cysts, ``gcnr_each`` that of every single cyst.
    """
    change = {name: [] for name in (*LIMITS, "gcnr_each")}
    scores = {"contrast_db": contrast_db, "ks_distance": ks_distance, "gcnr_each": gcnr}
    for inside, ring in regions.cysts:
        for name, score in scores.items():
            # A cyst without any signal has a contrast of minus infinity, which fails the limit
            with np.errstate(divide="ignore", invalid="ignore"):
                change[name].append(
                    score(image[inside], image[ring]) - score(reference[inside], reference[ring]))
    if regions.cysts:
        change["gcnr"] = [float(np.mean(change["gcnr_each"]))]
    for square, x, z in regions.points:
        before, after = reference[square], image[square]
        # Both widths go through the brightest pixel of the reference
        row, column = np.unravel_index(np.argmax(before), before.shape)
        change["lateral"].append(_width_change(before[row], after[row], x))
        change["axial"].append(_width_change(before[:, column], after[:, column], z))
    return change


def largest_changes(images: list[dict]) -> dict[str, float]:
    """Largest size of every change over a list of images. NaN counts as infinite."""
    largest = {}
    for name in (*LIMITS, "gcnr_each"):
        sizes = np.abs([value for image in images for value in image[name]])
        largest[name] = float(np.nan_to_num(sizes, nan=np.inf, posinf=np.inf).max(initial=0.0))
    return largest


def used_share(images: list[dict]) -> float:
    """Largest change as a share of its limit. Up to 1, the images count as the same."""
    largest = largest_changes(images)
    return max(largest[name] / limit for name, limit in LIMITS.items())


# --- Images -----------------------------------------------------------------------------------


def waves_of(counts: tuple[int, ...]) -> list[int]:
    """Numbers of the waves that the images with these numbers of angles need."""
    return sorted({wave for count in counts for wave in picmus.ANGLE_SETS[count]})


def add_waves(counts: tuple[int, ...], waves: list[int], results) -> dict[int, list]:
    """Add up the results of the waves, a list of arrays each, for every number of angles."""
    sums = {}
    for wave, arrays in zip(waves, results):
        for count in counts:
            if wave in picmus.ANGLE_SETS[count]:
                so_far = sums.get(count, [0] * len(arrays))
                sums[count] = [a + b for a, b in zip(so_far, arrays)]
    return sums


def reference_wave(path: Path, wave: int, gains: tuple, rows, columns) -> list[np.ndarray]:
    """Floating-point DAS of one wave as in U1, after each depth gain and before any rounding."""
    rf = np.load(path, mmap_mode="r")[wave].astype(float)
    x, z = picmus.image_axes()
    pixels = np.column_stack([x[columns], np.zeros(rows.size), z[rows]])
    return [our_das(rf * depth_gain(rf.shape[1], gain), ELEMENTS, picmus.ANGLES[wave], picmus.FS,
                    picmus.C, pixels) for gain in gains]


def integer_wave(path: Path, wave: int, formats, tables, scales, rows, columns) -> list[np.ndarray]:
    """The sums I and Q of one wave in whole numbers, for every format."""
    rf = np.load(path, mmap_mode="r")[wave, :, :N_SAMPLES].astype(float)
    echoes, last, filtered, sums = {}, None, [], []
    for fmt, table in zip(formats, tables):
        # Formats with the same delay step find the echoes at the same places
        if fmt.step_bits not in echoes:
            echoes[fmt.step_bits] = find_echoes(fmt, table, wave, rows, columns)
        # Formats that differ only in the weights and in the sum have the same I and Q. They come
        # one after the other, so keeping the last I and Q is enough.
        same = replace(fmt, weight_bits=0, term_bits=0)
        if same != last:
            samples = quantize(
                rf * depth_gain(rf.shape[1], fmt.gain), scales[fmt.gain], fmt.sample_bits)
            last, filtered = same, filter_echoes(fmt, table, samples, echoes[fmt.step_bits])
        sums.append(weigh_and_add(fmt, table, filtered, echoes[fmt.step_bits], rows.size))
    return sums


def prepare(
    rf: np.ndarray, path: Path, places: Targets, gains: dict[float, tuple[int, ...]],
    parallel: Callable
) -> Case:
    """Keep a recording on disk and form its reference images.

    ``gains`` holds the numbers of angles for every depth gain.
    """
    np.save(path, rf)  # the processes read their wave from this file
    regions, references = find_regions(places), {}
    for gain, counts in gains.items():
        waves = waves_of(counts)
        results = parallel(partial(
            reference_wave, path, gains=(gain,), rows=regions.rows, columns=regions.columns), waves)
        for count, (total,) in add_waves(counts, waves, results).items():
            references[gain, count] = np.abs(total)
    return Case(path, regions, {gain: input_scale(rf, gain) for gain in gains}, references)


def try_formats(
    cases: list[Case], formats: list[Format], tables: list[Tables], counts: tuple[int, ...],
    parallel: Callable
) -> list[list[dict]]:
    """Changes of the scores for every format: one record per case and number of angles."""
    waves = waves_of(counts)
    jobs = [(case.path, wave, formats, tables, case.scales, case.regions.rows, case.regions.columns)
            for case in cases for wave in waves]
    results = iter(parallel(integer_wave, *zip(*jobs)))
    changes = [[] for _ in formats]
    for case in cases:
        # The results come in the order of the jobs: take as many as this case has waves
        sums = add_waves(counts, waves, (next(results) for _ in waves))
        for count in counts:
            for fmt, records, (i, q) in zip(formats, changes, sums[count]):
                change = compare(
                    case.references[fmt.gain, count], np.hypot(i, q), case.regions)
                records.append({"angles": count, **change})
    return changes


# --- The choice -------------------------------------------------------------------------------


def neighbour(fmt: Format, name: str, settings: dict, direction: int) -> Format | None:
    """The format with one setting one step finer (1) or coarser (-1), None at the end."""
    values = settings[name]
    place = values.index(getattr(fmt, name)) + direction
    return replace(fmt, **{name: values[place]}) if 0 <= place < len(values) else None


def choose(
    shares: Callable, settings: dict, alone: dict[str, int], counts: tuple[int, ...]
) -> Format | None:
    """Steps 2 and 3: the smallest combination that passes at these numbers of angles.

    ``alone`` is the coarsest value of every setting that passed alone. ``shares(step, formats,
    counts)`` measures formats and returns the used share of the limits for each.
    """
    current = Format(**alone)
    [share] = shares("2", [current], counts)
    while share > RESERVE:
        finer = [fmt for name in settings if (fmt := neighbour(current, name, settings, 1))]
        if not finer:
            return None  # even the finest combination fails
        tried = shares("2", finer, counts)
        best = int(np.argmin(tried))  # the setting that lowers the largest change most
        current, share = finer[best], tried[best]
    shorter = True
    while shorter:  # rounds over all settings, until a round changes nothing
        shorter = False
        for name in ORDER:
            coarser = neighbour(current, name, settings, -1)
            if coarser and shares("3", [coarser], counts)[0] <= RESERVE:
                current, shorter = coarser, True
    return current


def study(shares: Callable, settings: dict) -> Format | None:
    """All steps: the chosen format, or None if no combination passes."""
    finest = Format(**{name: values[-1] for name, values in settings.items()})
    # Step 1: every setting alone, and for comparison the sample bits without depth gain
    alone = {}  # coarsest value of every setting that passes
    for name, values in settings.items():
        tried = shares("1", [replace(finest, **{name: value}) for value in values], (1, 11))
        alone[name] = next((v for v, share in zip(values, tried) if share <= RESERVE), None)
    without = [replace(finest, sample_bits=bits, gain=0.0) for bits in BITS_WITHOUT_GAIN]
    shares("1", without, (1, 11))
    if None in alone.values():
        return None  # not even the finest value of a setting passes
    # Steps 2 and 3 at 1 and 11 angles, then step 4 at 75 as well
    chosen = choose(shares, settings, alone, (1, 11))
    if chosen is None or shares("4", [chosen], (1, 11, 75))[0] <= RESERVE:
        return chosen
    return choose(shares, settings, alone, (1, 11, 75))


def image_tables(fmt: Format) -> Tables:
    """Tables for the array, the angles and the image of PICMUS."""
    return make_tables(fmt, ELEMENTS[:, 0], *picmus.image_axes(), picmus.ANGLES)


def run_study(
    steps: Steps, seeds: tuple[int, ...], settings: dict, parallel: Callable
) -> tuple[Format | None, list[dict]]:
    """Simulate the phantoms, choose a format and return it with all rounds of the search."""
    gains = {DEPTH_GAIN: (1, 11, 75), 0.0: (1, 11)}
    cases = []
    for seed in seeds:
        path = steps.checkpoint.folder / f"phantom-{seed}.npy"
        case = steps.run(f"phantom-{seed}", lambda: prepare(
            simulate(seed, parallel), path, targets(), gains, parallel))
        cases.append(replace(case, path=path))  # a resumed run can name the same folder differently
    rounds, known = [], {}

    def shares(step: str, formats: list[Format], counts: tuple[int, ...]) -> list[float]:
        # The rounds always come in the same order, so a resumed run finds them by their number
        key = f"step-{step}-round-{len(rounds) + 1:03d}"
        # Measure only what was not tried before at these numbers of angles
        new = [fmt for fmt in formats if (fmt, counts) not in known]
        if new:
            changes = steps.run(key, lambda: try_formats(
                cases, new, [image_tables(fmt) for fmt in new], counts, parallel))
            for fmt, records in zip(new, changes):
                known[fmt, counts] = {
                    "format": asdict(fmt), "share": used_share(records),
                    "largest": largest_changes(records), "changes": records}
        tried = [known[fmt, counts] for fmt in formats]
        rounds.append({"step": step, "angles": counts, "tried": tried})
        return [one["share"] for one in tried]

    return study(shares, settings), rounds


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Choose the word lengths of whole-number DAS")
    parser.add_argument("--output", type=Path,
                        help="new folder for the results (default: fixed-point-study-v1 or "
                        "fixed-point-study-quick under data/ml_beamforming)")
    parser.add_argument("--quick", action="store_true",
                        help="one phantom and few values; not for a choice")
    parser.add_argument("--workers", type=int, default=max(1, min(5, (os.cpu_count() or 2) - 1)),
                        help="parallel processes (default: CPU count minus one, at most 5)")
    parser.add_argument("--resume", action="store_true",
                        help="continue a stopped run of the same command")
    args = parser.parse_args(argv)
    output = args.output or DATA_FOLDER / ("fixed-point-study-quick" if args.quick else RUN_VERSION)
    seeds, settings = ((QUICK_SEED,), QUICK_SETTINGS) if args.quick else (SEEDS, SETTINGS)
    # Everything needed to repeat the run. A stopped run resumes only if all of it is the same.
    manifest = {
        "run_version": RUN_VERSION, "commit": code_version(), "quick": args.quick,
        "phantoms": seeds, "settings": settings, "order": ORDER, "limits": LIMITS,
        "reserve": RESERVE, "versions": software_versions(),
    }
    steps = Steps(output, manifest, args.resume)
    with shared_workers(args.workers) as parallel:
        chosen, rounds = run_study(steps, seeds, settings, parallel)
    texts = {}
    if chosen:
        source = {name: manifest[name] for name in ("run_version", "commit", "quick", "phantoms")}
        texts["format.json"] = format_text(chosen, image_tables(chosen), source)
    write_run(output, manifest, {"chosen": asdict(chosen) if chosen else None, "rounds": rounds},
              texts=texts)
    steps.checkpoint.remove()
    print(f"Chosen: {chosen}" if chosen else "No combination passes.")
    print(f"Wrote {output}. Next: python -m us_sim.fixed_point_analysis {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
