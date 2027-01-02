"""Write small test vectors of whole-number DAS for a later SystemVerilog testbench.

    python -m us_sim.fixed_point_vectors                 # writes the new folder tests/vectors
    python -m us_sim.fixed_point_vectors --output NEW    # writes another new folder

The word lengths come from fixed_point_format.json, which us_sim.fixed_point_study wrote. The files
hold one hexadecimal number per line, as SystemVerilog reads them with ``$readmemh``. Negative
numbers are in two's complement. index.json lists the word lengths, the sizes and the order.

* One small array and image for all cases: elements.hex, x.hex, z.hex, reciprocal.hex, cosine.hex,
  sine.hex, coefficients.hex and window.hex.
* One folder per case: raw.hex (samples before rounding), samples.hex, steps.hex and image.hex.
* A line of steps.hex holds all values of one wave, pixel and element, separated by underscores,
  which ``$readmemh`` ignores. So a line fits a packed struct with four bits for every digit.

The model in this file calculates one number at a time with plain Python integers.
``us_sim.fixed_point`` does the same with whole arrays. Nothing is written unless both agree. All
data is simulated or random.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import fixed_point, picmus
from .fixed_point import (
    EXTRA_BITS, GUARD_BITS, PLACE_BITS, TURN_BITS, WINDOW_SIZE, Format, Tables, make_tables,
    read_format, word_lengths)
from .simulate import channel_data

VERSION = "fixed-point-vectors-v1"  # change it whenever the files change
FOLDER = Path("tests/vectors")  # default place, from the repository root

# The array and the image of all cases, m. The array lies far beside the centre, so a steered wave
# reaches it before the record begins. Between the depths 1.574 and 1.577 mm, two elements enter the
# aperture of the middle column.
ELEMENTS = -4.05e-3 + (np.arange(8) - 3.5) * picmus.PITCH
X, Z = np.array([-4.5e-3, -4.05e-3, -3.4e-3]), np.array([0.55e-3, 1.574e-3, 1.577e-3, 2.3e-3])
ANGLES = np.radians([16.0, -10.0])
N_SAMPLES = 64  # the echoes of the deepest pixels arrive after the last sample
RAW_BITS = 4  # fraction bits of the samples before rounding

# Everything that is written for one wave, pixel and element, with its name in ``word_lengths``
STEPS = {"dx": "dx", "place": "place", "there": "there", "back": "back", "delay": "delay",
         "number": "number", "phase": "phase", "weight": "weight", "i_exact": "exact",
         "q_exact": "exact", "i": "value", "q": "value", "i_term": "term", "q_term": "term",
         "i_sum": "sum", "q_sum": "sum"}


# --- The model, one number at a time ----------------------------------------------------------


def rounded(value: int, bits: int) -> int:
    """Drop ``bits`` low bits, to the nearest whole number. The middle goes up."""
    return value if bits == 0 else (value + 2 ** (bits - 1)) // 2**bits


def limited(value: int, bits: int) -> int:
    """The nearest number that fits into ``bits`` bits with sign."""
    return max(-(2 ** (bits - 1)), min(2 ** (bits - 1) - 1, value))


def one_element(
    fmt: Format, tables: dict, signal: list[int], wave: int, row: int, column: int, element: int
) -> dict[str, int]:
    """All values that one element contributes to one pixel, in the order of the calculation.

    ``tables`` holds the tables as lists, ``signal`` the samples of the element. Outside the
    aperture there are only the first two values.
    """
    x, z = tables["x"][column], tables["z"][row]
    step = {"dx": x - tables["elements"][element]}
    step["place"] = abs(step["dx"]) * tables["reciprocal"][row] // 2**PLACE_BITS
    if step["place"] >= WINDOW_SIZE:
        return step
    step["there"] = rounded(z * tables["cosine"][wave] + x * tables["sine"][wave], TURN_BITS)
    step["back"] = math.isqrt(step["dx"] ** 2 + z**2)
    step["delay"] = rounded(step["there"] + step["back"], GUARD_BITS)
    # Whole samples and the fraction of a sample. divmod rounds down, like a shift in hardware.
    step["number"], step["phase"] = divmod(step["delay"], 2**fmt.step_bits)
    step["weight"] = tables["window"][step["place"]]
    for part, name in enumerate("iq"):
        exact = 0
        for tap, coefficient in enumerate(tables["coefficients"][step["phase"]][part]):
            place = step["number"] + tap - (fmt.taps // 2 - 1)
            # Samples outside the record count as 0
            exact += coefficient * (signal[place] if 0 <= place < len(signal) else 0)
        step[f"{name}_exact"] = exact
        step[name] = limited(
            rounded(exact, fmt.coefficient_bits - 2 - EXTRA_BITS), fmt.value_bits)
        step[f"{name}_term"] = rounded(step[name] * step["weight"], fmt.dropped_bits)
    return step


def trace(fmt: Format, tables: Tables, samples: np.ndarray) -> tuple[list[dict], list[list[int]]]:
    """All steps, and the sums I and Q of all pixels at the end.

    ``samples`` has the shape (waves, elements, samples). The order is wave, row, column, element.
    The sums of a pixel run on from one wave to the next.
    """
    lists = {name: table.tolist() for name, table in asdict(tables).items()}
    pixels = [(row, column) for row in range(len(lists["z"])) for column in range(len(lists["x"]))]
    sums = {pixel: [0, 0] for pixel in pixels}
    steps = []
    for wave, signals in enumerate(samples.tolist()):
        for pixel in pixels:
            for element, signal in enumerate(signals):
                step = one_element(fmt, lists, signal, wave, *pixel, element)
                sums[pixel] = [sums[pixel][0] + step.get("i_term", 0),
                               sums[pixel][1] + step.get("q_term", 0)]
                step["i_sum"], step["q_sum"] = sums[pixel]
                steps.append(step)
    return steps, [sums[pixel] for pixel in pixels]


# --- The cases --------------------------------------------------------------------------------


def make_cases(fmt: Format) -> dict[str, tuple[str, np.ndarray]]:
    """Purpose and samples of every case, by name.

    The samples ``(waves, elements, samples)`` are not rounded yet: they have ``RAW_BITS`` fraction
    bits and one more bit in front than the word of the samples.
    """
    shape = (len(ANGLES), len(ELEMENTS), N_SAMPLES)
    one = 2**RAW_BITS  # a whole step of the samples
    full = 2 ** (fmt.sample_bits - 1) * one  # size of the smallest code
    rng = np.random.default_rng(0)

    # Two bright points, recorded with both waves
    elements = np.column_stack([ELEMENTS, np.zeros(8), np.zeros(8)])
    points = np.array([[X[1], 0.0, Z[2]], [X[2], 0.0, Z[1]]])
    rf = np.stack([channel_data(elements, points, [1.0, 0.7], picmus.FS, N_SAMPLES, picmus.F0, 0.33,
                                angle) for angle in ANGLES])
    echoes = np.round(rf / np.abs(rf).max() * (full - one)).astype(np.int64)

    # Twice the largest code with random signs. Four equal signs in turn with four opposite ones
    # are near the pulse frequency, where the filter gives the largest values.
    signs = np.where(rng.random(shape) < 0.5, -1, 1)
    signs[:, ::2] = np.where(np.arange(N_SAMPLES) % 4 < 2, 1, -1)
    extremes = signs * (2 * full - 1)

    # First wave: small odd multiples of one half, for the rounding of the samples. Second wave:
    # multiples of half the last place that the filter keeps, for the rounding after the filter.
    halves = (2 * rng.integers(-8, 8, shape) + 1) * (one // 2)
    kept = 2 ** (fmt.coefficient_bits - 2 - EXTRA_BITS)
    halves[1] = rng.integers(-16, 16, shape[1:]) * (kept // 2) * one

    # Only the first and the last three samples differ from zero
    ends = rng.integers(-full, full, shape) * (np.abs(np.arange(N_SAMPLES) - 31.5) > 28.5)

    return {
        "points": ("Echoes of two points: the normal path", echoes),
        "saturation": ("Samples beyond the largest and the smallest code: saturation at the input "
                       "and after the filter", extremes),
        "rounding": ("Values exactly in the middle, positive and negative: of the samples in the "
                     "first wave, after the filter in the second", halves),
        "ends": ("Signal only at the beginning and at the end of the record: times before the "
                 "first and after the last sample", ends),
        "random": ("Random samples", rng.integers(-full, full, shape)),
    }


# --- The files --------------------------------------------------------------------------------


def hexadecimal(value: int, bits: int) -> str:
    """The number in two's complement, with the digits that ``bits`` bits need."""
    digits = (bits + 3) // 4
    return f"{int(value) & (16**digits - 1):0{digits}x}"


def table_bits(fmt: Format, tables: Tables) -> dict[str, tuple[int, bool]]:
    """Word length and sign of every table."""
    words = word_lengths(fmt)
    return {
        "elements": words["x"], "x": words["x"], "z": words["z"],
        # The image of PICMUS starts at 5 mm. These pixels are nearer, so the word is longer.
        "reciprocal": (int(tables.reciprocal.max()).bit_length(), False),
        "cosine": (TURN_BITS + 2, True), "sine": (TURN_BITS + 2, True),
        "coefficients": (fmt.coefficient_bits, True), "window": (fmt.weight_bits, False),
    }


def write_vectors(output: Path, fmt: Format) -> None:
    """Write all files into the new folder ``output``."""
    tables = make_tables(fmt, ELEMENTS, X, Z, ANGLES)
    words = word_lengths(fmt)
    rows, columns = (axis.ravel() for axis in np.indices((len(Z), len(X))))
    output.mkdir(parents=True)  # fails if it exists: never mix old and new files

    def write(name: str, lines: list[str]) -> None:
        # The same line ends on every system
        (output / name).write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")

    sizes = {name: [*table.shape] for name, table in asdict(tables).items()}
    for name, (bits, _) in table_bits(fmt, tables).items():
        write(f"{name}.hex", [hexadecimal(v, bits) for v in getattr(tables, name).ravel()])
    raw_bits = fmt.sample_bits + 1 + RAW_BITS
    cases = make_cases(fmt)
    for name, (_, raw) in cases.items():
        samples = fixed_point.saturate(fixed_point.round_shift(raw, RAW_BITS), fmt.sample_bits)
        steps, image = trace(fmt, tables, samples)
        # The model with whole arrays must give the same sums
        sums = sum(fixed_point.integer_das(fmt, tables, samples[wave], wave, rows, columns)
                   for wave in range(len(ANGLES)))
        if sums.T.tolist() != image:
            raise AssertionError(f"case {name}: the two models do not agree")
        (output / name).mkdir()
        write(f"{name}/raw.hex", [hexadecimal(v, raw_bits) for v in raw.ravel()])
        write(f"{name}/samples.hex", [hexadecimal(v, fmt.sample_bits) for v in samples.ravel()])
        write(f"{name}/steps.hex", ["_".join(
            hexadecimal(step.get(key, 0), words[word][0]) for key, word in STEPS.items())
            for step in steps])
        write(f"{name}/image.hex", ["_".join(hexadecimal(v, words["sum"][0]) for v in pixel)
                                    for pixel in image])

    def describe(bits: int, signed: bool) -> dict:
        return {"bits": bits, "signed": signed, "digits": (bits + 3) // 4}

    index = {
        "version": VERSION,
        "format": asdict(fmt),
        "constants": {"guard_bits": GUARD_BITS, "turn_bits": TURN_BITS, "place_bits": PLACE_BITS,
                      "window_size": WINDOW_SIZE, "extra_bits": EXTRA_BITS, "raw_bits": RAW_BITS,
                      "dropped_bits": fmt.dropped_bits},
        "sizes": {"waves": len(ANGLES), "elements": len(ELEMENTS), "samples": N_SAMPLES,
                  "rows": len(Z), "columns": len(X)},
        "tables": {name: {"order": sizes[name], **describe(*word)}
                   for name, word in table_bits(fmt, tables).items()},
        "raw.hex": {"order": "wave, element, sample", **describe(raw_bits, True)},
        "samples.hex": {"order": "wave, element, sample", **describe(fmt.sample_bits, True)},
        "steps.hex": {
            "order": "wave, row, column, element",
            "note": "An element outside the aperture (place of 256 and more) adds nothing. The "
                    "values that are not calculated for it are 0.",
            "fields": {key: describe(*words[word]) for key, word in STEPS.items()}},
        "image.hex": {"order": "row, column",
                      "fields": {key: describe(*words["sum"]) for key in ("i_sum", "q_sum")}},
        "cases": {name: purpose for name, (purpose, _) in cases.items()},
    }
    write("index.json", [json.dumps(index, indent=1)])


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Write test vectors of whole-number DAS")
    parser.add_argument("--output", type=Path, default=FOLDER,
                        help=f"new folder for the files (default: {FOLDER.as_posix()})")
    args = parser.parse_args(argv)
    fmt, _ = read_format(fixed_point.FORMAT_FILE)
    write_vectors(args.output, fmt)
    size = sum(path.stat().st_size for path in args.output.rglob("*") if path.is_file())
    print(f"Wrote {args.output} ({size / 1000:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
