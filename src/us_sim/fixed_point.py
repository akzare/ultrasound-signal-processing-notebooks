"""Delay-and-sum (DAS) in whole numbers only, so that an FPGA can repeat it bit for bit.

For every wave, pixel and element. Positions are in units of 1/16 of the delay step:

    dx     = X - element                               sideways distance
    place  = (abs(dx) * reciprocal) >> 24              place in the window; 256 and more: not used
    there  = (Z * cosine + X * sine + half) >> 20      way of the wave to the pixel
    back   = floor(sqrt(dx * dx + Z * Z))              way of the echo to the element
    delay  = (there + back + half) >> 4                in delay steps of 1 / 2^F sample
    number = delay >> F,  phase = delay & (2^F - 1)    sample number and fraction
    I      = sum of T samples around number, times T coefficients that belong to phase
    I      = saturate((I + half) >> (C - 4))           S + 2 bits
    sum_I += (I * window[place] + half) >> R           keeps A bits of the product

Q has its own coefficients and is treated like I. ``>>`` keeps the sign and rounds down. ``half`` is
half of the last place that is kept, so the result is rounded to the nearest whole number, and
values exactly in the middle go up. The aperture test comes before the square root: inside the
aperture, dx * dx + Z * Z fits into 39 bits, outside it can need 40.

Floating point appears only before and after the model. ``make_tables`` rounds all constants once,
``quantize`` stands for the amplifier and the converter of a scanner, and the brightness of a pixel
is the magnitude of its two sums.

``us_sim.fixed_point_study`` chooses the word lengths. ``us_sim.fixed_point_vectors`` holds the same
arithmetic once more, one number at a time. docs/design_doc/FIXED_POINT_DAS_PLAN.md has the reasons.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import picmus
from .beamform import receive_weight
from .channel_noise import receive_band

GUARD_BITS = 4  # positions and ways are 2^4 times finer than the delay step
TURN_BITS = 20  # fraction bits of the cosine and the sine of the steering angle
PLACE_BITS = 24  # fraction bits of the place in the window
WINDOW_SIZE = 256  # weights from the centre of the aperture to its edge
EXTRA_BITS = 2  # I and Q have this many more bits than the samples
N_SAMPLES = 1440  # the model uses the first samples of a recording: 53 mm of depth
RINGING = 5e-3  # the probe rings until echoes from this depth arrive, m
# Loss on the way down and back, in dB per cm of depth: 0.5 dB/cm/MHz at 5.208 MHz. The samples are
# amplified by it, as in a scanner.
DEPTH_GAIN = 5.208
# The chosen formats with all tables, written by us_sim.fixed_point_study
FORMAT_FILE = Path(__file__).with_name("fixed_point_format.json")
FILE_VERSION = "fixed-point-format-v1"  # change it whenever the model or the file changes


@dataclass(frozen=True)
class Format:
    """Word lengths and sizes of the model. The default values are the finest ones of the study."""

    step_bits: int = 6  # F: the delay step is 2^-F sample
    sample_bits: int = 16  # S: samples, with sign
    taps: int = 10  # T: samples that one value of I or Q is made of
    coefficient_bits: int = 12  # C: filter coefficients, with sign; 1.0 is 2^(C-2)
    weight_bits: int = 12  # W: window weights, without sign; 1.0 is 2^W - 1
    term_bits: int = 20  # A: bits that are kept of every product, with sign, before the sum
    gain: float = DEPTH_GAIN  # dB per cm of depth, applied before the samples are rounded

    @property
    def value_bits(self) -> int:
        """Bits of I and Q after the filter, with sign."""
        return self.sample_bits + EXTRA_BITS

    @property
    def dropped_bits(self) -> int:
        """R: low bits of every product that are dropped before the sum."""
        return max(0, self.value_bits + self.weight_bits - self.term_bits)


@dataclass(frozen=True)
class Tables:
    """All constants of the model as whole numbers. An FPGA would load the same numbers."""

    elements: np.ndarray  # lateral positions of the elements
    x: np.ndarray  # lateral positions of the image columns
    z: np.ndarray  # depths of the image rows
    reciprocal: np.ndarray  # one per row: turns a sideways distance into a place in the window
    cosine: np.ndarray  # of the steering angle, one per wave
    sine: np.ndarray
    coefficients: np.ndarray  # (fractions of a sample, I or Q, taps)
    window: np.ndarray  # weights from the centre of the aperture to its edge


@lru_cache(maxsize=None)
def interpolation_filter(taps: int, steps: int) -> np.ndarray:
    """Coefficients ``(steps, 2, taps)`` that give I and Q at times between the samples.

    Row k belongs to the time ``n + k / steps`` in samples. Its ``taps`` coefficients belong to the
    samples from ``n - taps / 2 + 1`` on. I is the signal at this time, Q the same signal shifted by
    90 degrees. The coefficients are a least-squares fit over the receive band, 3.5 to 7.0 MHz.
    """
    f = np.linspace(0.0, 0.5, 2001)  # frequencies in cycles per sample, up to half the rate
    low, high = (edge / picmus.FS for edge in receive_band(picmus.F0))
    inside = (f >= low) & (f <= high)
    # There is no echo outside the band. The small weight keeps the filter from amplifying there.
    weight = np.sqrt(np.where(inside, 1.0, 1e-5))[:, None]
    offsets = np.arange(taps) - (taps // 2 - 1)  # of the samples from sample n
    answers = weight * np.exp(2j * np.pi * f[:, None] * offsets)  # of a single coefficient
    # Wanted inside the band: an earlier reading by k / steps, and for Q also a shift of -90 degrees
    wanted = weight * inside[:, None] * np.exp(2j * np.pi * f[:, None] * np.arange(steps) / steps)
    wanted = np.hstack([wanted, -1j * wanted])
    # The coefficients are real, so the real and the imaginary parts are separate equations
    fit = np.linalg.lstsq(np.vstack([answers.real, answers.imag]),
                          np.vstack([wanted.real, wanted.imag]), rcond=None)[0]
    return fit.T.reshape(2, steps, taps).transpose(1, 0, 2)


def _whole(values: np.ndarray) -> np.ndarray:
    """Nearest whole numbers."""
    return np.round(values).astype(np.int64)


def make_tables(
    fmt: Format, elements: np.ndarray, x: np.ndarray, z: np.ndarray, angles: np.ndarray
) -> Tables:
    """Constants for lateral element positions, image columns and rows (m) and angles (rad)."""
    # Position units per metre: samples per metre, times 16 units per delay step
    units = picmus.FS / picmus.C * 2.0 ** (fmt.step_bits + GUARD_BITS)
    middle = (np.arange(WINDOW_SIZE) + 0.5) / WINDOW_SIZE  # of every window entry, 0 to 1
    filters = interpolation_filter(fmt.taps, 2**fmt.step_bits)
    return Tables(
        elements=_whole(elements * units),
        x=_whole(x * units),
        z=_whole(z * units),
        # The half width of the aperture is z / (2 f-number)
        reciprocal=_whole(
            WINDOW_SIZE * 2.0**PLACE_BITS * 2.0 * picmus.F_NUMBER / (z * units)),
        cosine=_whole(np.cos(angles) * 2.0**TURN_BITS),
        sine=_whole(np.sin(angles) * 2.0**TURN_BITS),
        coefficients=_whole(filters * 2.0 ** (fmt.coefficient_bits - 2)),
        window=_whole(receive_weight(middle, "tukey25") * (2**fmt.weight_bits - 1)),
    )


def depth_gain(n_samples: int, gain: float) -> np.ndarray:
    """Amplitude factor of every sample for ``gain`` in dB per cm of depth.

    It stops growing at the last sample that the model uses.
    """
    sample = np.minimum(np.arange(n_samples), N_SAMPLES - 1)
    depth_cm = 100.0 * sample / picmus.FS * picmus.C / 2.0  # the sound goes there and back
    return 10.0 ** (gain * depth_cm / 20.0)


def input_scale(rf: np.ndarray, gain: float) -> float:
    """Factor that turns the largest amplified sample of a whole recording into 1.

    ``rf`` has the samples on its last axis. Samples with the ringing of the probe do not count.
    """
    part = rf[..., :N_SAMPLES]
    largest = np.abs(part).max(axis=tuple(range(part.ndim - 1)))  # one value per sample number
    first = int(np.ceil(2.0 * RINGING / picmus.C * picmus.FS))
    return 1.0 / float((largest * depth_gain(largest.size, gain))[first:].max())


def saturate(values: np.ndarray, bits: int) -> np.ndarray:
    """Values that do not fit into ``bits`` bits with sign become the largest or smallest code."""
    return np.clip(values, -(2 ** (bits - 1)), 2 ** (bits - 1) - 1)


def round_shift(values: np.ndarray, bits: int) -> np.ndarray:
    """Drop the lowest ``bits`` bits and round to nearest. Values exactly in the middle go up."""
    return values if bits == 0 else (values + (1 << (bits - 1))) >> bits


def quantize(signal: np.ndarray, scale: float, bits: int) -> np.ndarray:
    """Samples of ``bits`` bits with sign. ``signal * scale`` of 1 becomes the largest code."""
    steps = np.floor(signal * scale * (2 ** (bits - 1) - 1) + 0.5)
    return saturate(steps, bits).astype(np.int64)


def integer_root(values: np.ndarray) -> np.ndarray:
    """Largest whole number whose square is not above each value. Exact for values below 2^52."""
    # Up to 2^52, a double holds every whole number. The root of a number just below a square is
    # then further from the next whole number than the rounding error of the square root.
    return np.sqrt(values.astype(float)).astype(np.int64)


def find_echoes(
    fmt: Format, tables: Tables, wave: int, rows: np.ndarray, columns: np.ndarray
) -> list[tuple[np.ndarray, ...]]:
    """Where every element finds the echo of the pixels, for one wave.

    ``rows`` and ``columns`` are the places of the pixels in the image. The result has one entry per
    element: the numbers of the pixels that use it, and for each of them the sample number, the
    fraction of a sample and the place in the window.
    """
    x, z, reciprocal = tables.x[columns], tables.z[rows], tables.reciprocal[rows]
    there = round_shift(z * tables.cosine[wave] + x * tables.sine[wave], TURN_BITS)
    echoes = []
    for element in tables.elements:
        dx = x - element
        # The aperture test comes first, so the square root gets no larger number than necessary
        place = (np.abs(dx) * reciprocal) >> PLACE_BITS
        used = np.flatnonzero(place < WINDOW_SIZE)
        back = integer_root(dx[used] ** 2 + z[used] ** 2)
        delay = round_shift(there[used] + back, GUARD_BITS)
        echoes.append((used, delay >> fmt.step_bits, delay & (2**fmt.step_bits - 1), place[used]))
    return echoes


def filter_echoes(
    fmt: Format, tables: Tables, samples: np.ndarray, echoes: list[tuple]
) -> list[np.ndarray]:
    """I and Q of every element at the echoes of its pixels: one array ``(2, pixels)`` per element.

    ``samples`` holds the quantized samples ``(elements, samples)`` of one wave. ``echoes`` comes
    from ``find_echoes``.
    """
    taps, n_samples = fmt.taps, samples.shape[1]
    # Zeros on both sides: samples before the first and after the last one count as 0
    padded = np.pad(samples, ((0, 0), (2 * taps, 2 * taps)))
    filtered = []
    for signal, (_, number, phase, _) in zip(padded, echoes):
        # First of the T samples. Far outside the record, any place among the zeros will do.
        first = np.clip(number - (taps // 2 - 1), -taps, n_samples) + 2 * taps
        values = np.zeros((2, number.size), dtype=np.int64)
        for tap in range(taps):
            sample = signal[first + tap]
            values[0] += sample * tables.coefficients[phase, 0, tap]  # I
            values[1] += sample * tables.coefficients[phase, 1, tap]  # Q
        # The coefficients have C - 2 fraction bits. Keep only the extra ones.
        values = round_shift(values, fmt.coefficient_bits - 2 - EXTRA_BITS)
        filtered.append(saturate(values, fmt.value_bits))
    return filtered


def weigh_and_add(
    fmt: Format, tables: Tables, filtered: list[np.ndarray], echoes: list[tuple], n_pixels: int
) -> np.ndarray:
    """The sums I and Q of one wave, ``(2, pixels)``. Sums of several waves are added up."""
    sums = np.zeros((2, n_pixels), dtype=np.int64)
    for values, (used, _, _, place) in zip(filtered, echoes):
        sums[:, used] += round_shift(values * tables.window[place], fmt.dropped_bits)
    return sums


def integer_das(
    fmt: Format, tables: Tables, samples: np.ndarray, wave: int, rows: np.ndarray,
    columns: np.ndarray
) -> np.ndarray:
    """The sums I and Q of one wave at the pixels in ``rows`` and ``columns`` of the image."""
    echoes = find_echoes(fmt, tables, wave, rows, columns)
    filtered = filter_echoes(fmt, tables, samples, echoes)
    return weigh_and_add(fmt, tables, filtered, echoes, rows.size)


def _checksum(content: dict) -> str:
    """SHA-256 of a format and its tables, whatever the layout of the file is."""
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def format_text(fmt: Format, tables: Tables, source: dict) -> str:
    """Content of a format file. ``source`` says which run chose the format."""
    content = {"format": asdict(fmt),
               "tables": {name: table.tolist() for name, table in asdict(tables).items()}}
    lines = [f' "{name}": {json.dumps(table)}' for name, table in content["tables"].items()]
    # One line per table keeps the file readable
    return (f'{{"version": {json.dumps(FILE_VERSION)},\n"source": {json.dumps(source)},\n'
            f'"format": {json.dumps(content["format"])},\n"tables": {{\n' + ",\n".join(lines)
            + f'\n}},\n"sha256": "{_checksum(content)}"}}\n')


def read_format(path: Path) -> tuple[Format, Tables]:
    """Format and tables of a format file. Refuses another version and changed numbers."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist: run us_sim.fixed_point_study first and copy its format.json")
    content = json.loads(path.read_text(encoding="utf-8"))
    if content["version"] != FILE_VERSION:
        raise ValueError(f"{path} has the version {content['version']}, not {FILE_VERSION}")
    if _checksum({name: content[name] for name in ("format", "tables")}) != content["sha256"]:
        raise ValueError(f"{path} was changed after us_sim.fixed_point_study wrote it")
    tables = {name: np.array(table, dtype=np.int64) for name, table in content["tables"].items()}
    return Format(**content["format"]), Tables(**tables)


def word_lengths(fmt: Format, elements: int = 96, waves: int = 75) -> dict[str, tuple[int, bool]]:
    """Bits of every number of the model, and whether it has a sign.

    They hold for the array and the image of PICMUS, where a pixel uses at most 96 elements. The
    sums cannot overflow, because their length covers the largest possible term of every element
    and wave.
    """
    fraction = fmt.step_bits + GUARD_BITS  # bits of a position behind the whole samples
    # The largest value times the largest weight. This needs the kept bits, or one bit more if there
    # are fewer of them than weight bits, because the rounding can then lead out of them.
    largest = (2 ** (fmt.value_bits - 1) - 1) * (2**fmt.weight_bits - 1)
    term = round_shift(largest, fmt.dropped_bits).bit_length() + 1
    total = term + int(np.ceil(np.log2(elements * waves)))
    return {
        "x": (10 + fraction, True), "z": (10 + fraction, False),
        "dx": (11 + fraction, True), "place_product": (37, False), "place": (13, False),
        "there_product": (31 + fraction, True), "there": (11 + fraction, True),
        "squares": (19 + 2 * fraction, False), "back": (10 + fraction, False),
        # No delay in the image is negative. The sign is for times before the first sample.
        "delay": (12 + fmt.step_bits, True), "number": (12, True), "phase": (fmt.step_bits, False),
        # The sizes of the coefficients of a fraction add up to less than 2
        "exact": (fmt.sample_bits + fmt.coefficient_bits - 1, True),
        "value": (fmt.value_bits, True),
        "weight": (fmt.weight_bits, False), "term": (term, True), "sum": (total, True),
    }
