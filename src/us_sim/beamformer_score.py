"""Score any plane-wave beamformer beside our delay-and-sum (DAS).

    from us_sim import beamformer_score

    def my_beamformer(rf, elements, angle, fs, c, pixels):
        ...  # return one complex value per pixel

    print(beamformer_score.format_scores(beamformer_score.score_beamformer(my_beamformer)))

The function is called once per transmission, that is for one plane wave at one steering angle:

* rf: received signals (elements, samples). Sample 0 is when the wave passes the array centre
* elements: centres of the elements (elements, 3), as x, y and z in m
* angle: steering angle in rad
* fs: sampling rate in Hz
* c: speed of sound in m/s
* pixels: centres of the pixels (pixels, 3), as x, y and z in m; z is the depth

It returns one complex value per pixel. The values of all transmissions are added up, and the
magnitude of the sum is the brightness. To save time, the pixels are only those around the targets.
The centre frequency is ``picmus.F0``, 5.208 MHz.

There are two sources of data, both with the array, the angles and the sampling rate of PICMUS:

* simulated (default, no download): a phantom with two dark cysts and five single points
* PICMUS: the real phantom with two dark cysts and seven wires, after us_sim.fetch_picmus

Tune a beamformer only on simulated data, with several seeds. PICMUS holds a single phantom: a
method that was tuned on it says little about other data.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import picmus
from .beamform import das, pixel_grid
from .picmus_validation import COMMON, IMAGE_KINDS, check_files
from .probe import linear_array
from .simulate import channel_data

COUNTS = (1, 11)  # numbers of steering angles that are scored
WAVES = picmus.ANGLE_SETS[11]  # the transmissions that are used, out of the 75 of PICMUS
ROWS = {"lateral_mm": "Lateral width, mm", "axial_mm": "Axial width, mm", "cnr_db": "CNR, dB",
        "gcnr": "gCNR", "ks_distance": "KS distance"}

# The simulated phantom, as lateral position and depth in m. Random scatterers, which make speckle,
# fill a field on the left with two holes, the dark cysts. The single points are on the right.
FIELD = ((-13e-3, 1e-3), (8e-3, 35e-3))
CYSTS, CYST_RADIUS = ((-6e-3, 15e-3), (-6e-3, 28e-3)), 2.5e-3
POINTS = tuple((7e-3, z * 1e-3) for z in (10, 16, 22, 28, 34))
DENSITY = 110e6  # scatterers per square metre: at least 25 per speckle cell
POINT_STRENGTH = 40.0  # the scatterers of the speckle have a strength of 1 on average (rms)
LOSS, BANDWIDTH = 0.5, 0.33  # dB/cm/MHz; width of the pulse spectrum over the centre frequency
SNR_DB = 25.0  # mean power of the echoes over the power of the noise, on a single channel
N_SAMPLES = 1100  # length of a record: 40 mm of depth
THREADS = min(4, os.cpu_count() or 1)  # for our DAS, which takes half the time with them


@dataclass(frozen=True)
class Scene:
    """A recording with one transmission per angle, and its targets as (lateral, depth) in m."""

    recording: picmus.Recording
    points: tuple[tuple[float, float], ...] = ()
    cysts: tuple[tuple[float, float], ...] = ()
    cyst_radius: float = 0.0  # m


@dataclass(frozen=True)
class Scores:
    """Mean scores over all targets, by number of angles and by score."""

    data: str  # name of the data
    yours: dict[int, dict[str, float]]
    das: dict[int, dict[str, float]]


def simulated_scene(seed: int = 0) -> Scene:
    """The simulated phantom. Another ``seed`` gives other speckle and other noise."""
    rng = np.random.default_rng(seed)
    (x_low, x_high), (z_low, z_high) = FIELD
    count = round(DENSITY * (x_high - x_low) * (z_high - z_low))
    # Random scatterers over the field
    x, z = rng.uniform(x_low, x_high, count), rng.uniform(z_low, z_high, count)
    strength = rng.standard_normal(count)
    for center_x, center_z in CYSTS:
        strength[np.hypot(x - center_x, z - center_z) < CYST_RADIUS] = 0.0  # nothing echoes here
    # The single points come on top
    point_x, point_z = np.transpose(POINTS)
    x, z = np.concatenate([x, point_x]), np.concatenate([z, point_z])
    strength = np.concatenate([strength, np.full(len(POINTS), POINT_STRENGTH)])
    elements = linear_array(128, picmus.PITCH)
    angles = picmus.ANGLES[list(WAVES)]
    rf = np.stack([
        channel_data(elements, np.column_stack([x, np.zeros_like(x), z]), strength, picmus.FS,
                     N_SAMPLES, picmus.F0, BANDWIDTH, angle, LOSS, picmus.ELEMENT_WIDTH, fast=True)
        for angle in angles])
    # White noise, equally strong on all channels and at all depths
    level = np.sqrt(np.mean(rf**2)) * 10.0 ** (-SNR_DB / 20.0)
    rf += level * rng.standard_normal(rf.shape)
    recording = picmus.Recording(rf, elements, angles, picmus.FS, picmus.F0, picmus.C)
    return Scene(recording, POINTS, CYSTS, CYST_RADIUS)


def picmus_scenes(folder: Path) -> list[Scene]:
    """The wires and the cysts of the real PICMUS phantom, which are two recordings."""
    names = ("phantom-wires", "phantom-cysts")
    check_files(Path(folder), names)  # a clear message if a file is missing or damaged
    scenes = []
    for name in names:
        data = picmus.load(Path(folder) / picmus.FILES[name].name)
        part = picmus.Recording(data.rf[list(WAVES)], data.elements, data.angles[list(WAVES)],
                                data.fs, data.f0, data.c)
        scenes.append(Scene(part, picmus.POINTS.get(name, ()), picmus.CYSTS.get(name, ()),
                            picmus.CYST_RADIUS.get(name, 0.0)))
    return scenes


def our_das(rf, elements, angle, fs, c, pixels) -> np.ndarray:
    """Our DAS as in the comparison with PICMUS: f/1.75 and a Tukey window."""
    return das(rf, elements, pixels, fs, angle, c=c, **COMMON, **IMAGE_KINDS["published"])


def pixels_around_targets(scene: Scene, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Which pixels the scores use: a square around each point, a disc and a ring at each cyst."""
    used = np.zeros((z.size, x.size), dtype=bool)
    for point in scene.points:
        used |= picmus.point_mask(x, z, point)
    for cyst in scene.cysts:
        inside, ring = picmus.cyst_masks(x, z, cyst, scene.cyst_radius)
        used |= inside | ring
    return used


def check_values(values: np.ndarray, n_pixels: int) -> np.ndarray:
    """The result of a beamformer, or an error that says what is wrong with it."""
    values = np.asarray(values)
    if values.shape != (n_pixels,):
        raise ValueError(f"the beamformer must return one value for each of the {n_pixels} pixels, "
                         f"but its result has the shape {values.shape}")
    if not np.iscomplexobj(values):
        raise ValueError("the beamformer must return complex values: without their phase, the "
                         "transmissions cannot be added up")
    if not np.isfinite(values).all():
        raise ValueError("the beamformer returned NaN or infinite values")
    return values


def form_images(
    beamformer: Callable, scene: Scene, x: np.ndarray, z: np.ndarray, used: np.ndarray
) -> dict[int, np.ndarray]:
    """Brightness of the pixels in the mask ``used`` at 1 and 11 angles. Other pixels are 0."""
    data = scene.recording
    pixels = pixel_grid(x, z)[used]  # one row per pixel

    def one_wave(rf: np.ndarray, angle: float) -> np.ndarray:
        # Copies, so that a beamformer may change its inputs
        values = beamformer(
            rf.copy(), data.elements.copy(), float(angle), data.fs, data.c, pixels.copy())
        return check_values(values, len(pixels))

    if beamformer is our_das:
        with ThreadPoolExecutor(THREADS) as pool:
            waves = list(pool.map(one_wave, data.rf, data.angles))
    else:  # one wave after the other, because other beamformers may not work in threads
        waves = map(one_wave, data.rf, data.angles)
    sums = {count: np.zeros(len(pixels), dtype=complex) for count in COUNTS}
    for number, values in zip(WAVES, waves):
        for count in COUNTS:
            # The image with 1 angle uses only the wave without steering
            if number in picmus.ANGLE_SETS[count]:
                sums[count] += values
    images = {}
    for count, total in sums.items():
        images[count] = np.zeros(used.shape)
        images[count][used] = np.abs(total)
    return images


def score_image(envelope: np.ndarray, scene: Scene, x: np.ndarray, z: np.ndarray) -> list[dict]:
    """Scores of every target of a scene in one image, as PICMUS defines them."""
    # A pixel that is exactly 0 has no level in dB. The CNR is then NaN, without a warning.
    with np.errstate(divide="ignore", invalid="ignore"):
        return [picmus.point_scores(envelope, x, z, point) for point in scene.points] + [
            picmus.cyst_scores(envelope, x, z, cyst, scene.cyst_radius) for cyst in scene.cysts]


def average(targets: list[dict]) -> dict[str, float]:
    """Every score of ``ROWS`` as the mean over all targets that have it."""
    return {name: float(np.mean([t[name] for t in targets if name in t])) for name in ROWS}


def mean_scores(beamformer: Callable, scenes: list[Scene]) -> dict[int, dict[str, float]]:
    """Mean scores over the targets of all scenes, at 1 and 11 angles."""
    x, z = picmus.image_axes()
    targets = {count: [] for count in COUNTS}
    for scene in scenes:
        images = form_images(beamformer, scene, x, z, pixels_around_targets(scene, x, z))
        for count, envelope in images.items():
            targets[count] += score_image(envelope, scene, x, z)
    return {count: average(found) for count, found in targets.items()}


def score_beamformer(
    beamformer: Callable, picmus_folder: Path | None = None, seed: int = 0
) -> Scores:
    """Score ``beamformer`` and our DAS on the same data.

    Without ``picmus_folder`` the data is simulated with ``seed``. With it, the data is the real
    phantom from the files of ``us_sim.fetch_picmus`` in that folder.
    """
    if picmus_folder is None:
        name, scenes = f"Simulated phantom, seed {seed}", [simulated_scene(seed)]
    else:
        name, scenes = "PICMUS phantom", picmus_scenes(picmus_folder)
    return Scores(name, mean_scores(beamformer, scenes), mean_scores(our_das, scenes))


def format_scores(scores: Scores) -> str:
    """The scores as a table for the terminal."""
    lines = [
        f"{scores.data:<26}" + "".join(
            f"{f'{count} angle' + 's' * (count > 1):>20}" for count in COUNTS),
        " " * 26 + f"{'yours':>10}{'our DAS':>10}" * len(COUNTS),
    ]
    for name, title in ROWS.items():
        line = f"{title:<26}"
        for count in COUNTS:
            for value in (scores.yours[count][name], scores.das[count][name]):
                # NaN: for example, a point without a clear main lobe has no width
                line += f"{value:>10.2f}" if np.isfinite(value) else f"{'none':>10}"
        lines.append(line)
    return "\n".join([*lines, "", "Smaller widths are sharper. CNR, gCNR and KS distance: higher "
                      "is better."])
