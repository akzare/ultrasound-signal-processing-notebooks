"""Tests of whole-number DAS: every step, all word lengths, the filter, the noise, the vectors."""

import json
import math
from dataclasses import asdict, replace

import numpy as np
import pytest

from us_sim import fixed_point as fp
from us_sim import fixed_point_study as study
from us_sim import fixed_point_vectors as fv
from us_sim import picmus

FS, F0 = 20.832e6, 5.208e6  # sampling rate and centre frequency, Hz
# The finest format of the study, a middle one, the coarsest one, and one that drops no bits
FORMATS = [fp.Format(), fp.Format(6, 11, 6, 9, 5, 12), fp.Format(0, 8, 4, 7, 4, 8),
           fp.Format(3, 13, 8, 10, 12, 40)]
# Much finer than any format of the study, so that only the arithmetic itself can differ
VERY_FINE = fp.Format(step_bits=10, coefficient_bits=16, term_bits=40)


def fits(value, word):
    # Does a whole number fit into a word, given as its bits and whether it has a sign?
    bits, signed = word
    low, high = (-(2 ** (bits - 1)), 2 ** (bits - 1)) if signed else (0, 2**bits)
    return low <= value < high


# --- The steps of the model -------------------------------------------------------------------


def test_rounding_and_saturation_by_hand():
    # Quarters: 1.25, 1.5, 1.75, 2.5 and the same below zero. The middle goes up, also below zero.
    got = fp.round_shift(np.array([5, 6, 7, 10, -5, -6, -7, -10]), 2)
    assert got.tolist() == [1, 2, 2, 3, -1, -1, -2, -2]
    assert fp.round_shift(np.array([5, -5]), 0).tolist() == [5, -5]
    # 4 bits with sign hold -8 to 7
    assert fp.saturate(np.array([-9, -8, 7, 8]), 4).tolist() == [-8, -8, 7, 7]
    # A converter of 4 bits: 1 becomes the code 7, and larger values stop there
    got = fp.quantize(np.array([1.0, 1.2, 0.5 / 7, -0.5 / 7, -1.0, -3.0]), 1.0, 4)
    assert got.tolist() == [7, 7, 1, 0, -7, -8]
    assert fp.quantize(np.array([0.5]), 2.0, 4).tolist() == [7]


def test_integer_root_is_exact():
    # Right below, at and right above a square is where a rounded square root would go wrong
    roots = np.concatenate([np.arange(1, 50), np.random.default_rng(0).integers(1, 2**20, 5000),
                            [2**20 - 1, 2**20]])
    values = np.concatenate([roots**2 - 1, roots**2, roots**2 + 1])
    assert fp.integer_root(values).tolist() == [math.isqrt(v) for v in values.tolist()]


@pytest.mark.parametrize("fmt", FORMATS)
def test_both_models_give_the_same_numbers_at_every_step(fmt):
    # The array model against the plain Python model, on the image of PICMUS with random samples
    tables, wave = study.image_tables(fmt), 5
    rng = np.random.default_rng(1)
    samples = rng.integers(-(2 ** (fmt.sample_bits - 1)), 2 ** (fmt.sample_bits - 1), (128, 1440))
    # Random pixels and the four corners of the image
    rows = np.concatenate([rng.integers(0, 609, 8), [0, 0, 608, 608]])
    columns = np.concatenate([rng.integers(0, 387, 8), [0, 386, 0, 386]])
    echoes = fp.find_echoes(fmt, tables, wave, rows, columns)
    filtered = fp.filter_echoes(fmt, tables, samples, echoes)
    lists = {name: table.tolist() for name, table in asdict(tables).items()}
    sums, terms = np.zeros((2, 12), dtype=int), 0
    for element, signal in enumerate(samples.tolist()):
        steps = [fv.one_element(fmt, lists, signal, wave, row, column, element)
                 for row, column in zip(rows.tolist(), columns.tolist())]
        active = [pixel for pixel, step in enumerate(steps) if "i" in step]
        used, number, phase, place = echoes[element]
        assert used.tolist() == active
        for name, got in (("number", number), ("phase", phase), ("place", place),
                          ("i", filtered[element][0]), ("q", filtered[element][1])):
            assert got.tolist() == [steps[pixel][name] for pixel in active], name
        for pixel in active:
            sums[:, pixel] += steps[pixel]["i_term"], steps[pixel]["q_term"]
            terms += 1
    assert terms > 300  # enough elements were in use
    np.testing.assert_array_equal(
        fp.integer_das(fmt, tables, samples, wave, rows, columns), sums)


def test_samples_outside_the_record_count_as_zero():
    fmt = fp.Format(taps=4)
    tables = study.image_tables(fmt)
    numbers = np.array([-500, -3, -2, -1, 0, 8, 9, 10, 11, 500])
    nothing = np.zeros_like(numbers)
    [values] = fp.filter_echoes(
        fmt, tables, np.full((1, 10), 1000), [(np.arange(10), numbers, nothing, nothing)])
    # The four samples from number - 1 on, times their coefficients, as far as they exist
    weights = tables.coefficients[0]
    for got, number in zip(values.T, numbers.tolist()):
        exist = [0 <= number - 1 + tap < 10 for tap in range(4)]
        exact = 1000 * (weights * exist).sum(axis=1)
        assert got.tolist() == [fv.rounded(int(v), fmt.coefficient_bits - 4) for v in exact]


# --- Word lengths -----------------------------------------------------------------------------


@pytest.mark.parametrize("step_bits", range(7))
def test_positions_and_delays_fit_their_words_at_the_corners_of_the_image(step_bits):
    # All 128 elements at the four corners, where the distances are largest, with the outer waves
    fmt = fp.Format(step_bits=step_bits)
    tables, words = study.image_tables(fmt), fp.word_lengths(fmt)
    largest = dict.fromkeys(words, 0)

    def check(name, value):
        assert fits(value, words[name]), (name, value)
        largest[name] = max(largest[name], abs(value))

    for z, reciprocal in zip(tables.z[[0, -1]].tolist(), tables.reciprocal[[0, -1]].tolist()):
        for x in tables.x[[0, -1]].tolist():
            check("x", x)
            check("z", z)
            for wave in (0, 37, 74):
                product = z * int(tables.cosine[wave]) + x * int(tables.sine[wave])
                check("there_product", product)
                there = fv.rounded(product, 20)
                check("there", there)
                for element in tables.elements.tolist():
                    check("x", element)
                    check("dx", x - element)
                    product = abs(x - element) * reciprocal
                    check("place_product", product)
                    check("place", product >> 24)
                    if product >> 24 < 256:  # only inside the aperture there is a square root
                        squares = (x - element) ** 2 + z**2
                        check("squares", squares)
                        check("back", math.isqrt(squares))
                        delay = fv.rounded(there + math.isqrt(squares), 4)
                        check("delay", delay)
                        check("number", delay >> step_bits)
                        assert delay > 0
    # No word is longer than necessary: its largest number needs every bit
    for name in ("x", "z", "dx", "place_product", "place", "there_product", "there", "squares",
                 "back", "delay", "number"):
        bits, signed = words[name]
        assert largest[name] >= 2 ** (bits - signed - 1), name


def test_the_square_root_needs_the_aperture_test_first():
    # Without it, the far elements at the corners would need 40 bits instead of 39
    fmt = fp.Format(step_bits=6)
    tables = study.image_tables(fmt)
    far = (int(tables.x[0]) - int(tables.elements[-1])) ** 2 + int(tables.z[-1]) ** 2
    assert far.bit_length() == 40 and fp.word_lengths(fmt)["squares"] == (39, False)


@pytest.mark.parametrize("fmt", FORMATS)
def test_values_and_sums_fit_their_words_for_the_largest_samples(fmt):
    tables, words = study.image_tables(fmt), fp.word_lengths(fmt)
    smallest = -(2 ** (fmt.sample_bits - 1))  # the code of the largest size
    # Worst case of the filter: every sample has the largest size and the sign of its coefficient
    assert fits(-smallest * int(np.abs(tables.coefficients).sum(axis=-1).max()), words["exact"])
    assert np.abs(tables.coefficients).max() < 2 ** (fmt.coefficient_bits - 1)
    assert tables.window.max() == 2**fmt.weight_bits - 1
    # Worst case of the sum: the largest value and weight for 96 elements and every wave
    for waves in (1, 11, 75):
        words = fp.word_lengths(fmt, waves=waves)
        for value in (-(2 ** (fmt.value_bits - 1)), 2 ** (fmt.value_bits - 1) - 1):
            term = fv.rounded(value * (2**fmt.weight_bits - 1), fmt.dropped_bits)
            assert fits(term, words["term"])
            assert fits(96 * waves * term, words["sum"])
    # No pixel of the image uses more elements
    edge = (np.abs(tables.x[:, None] - tables.elements) * tables.reciprocal[-1]) >> 24
    assert np.count_nonzero(edge < 256, axis=1).max() == 96


def test_no_term_and_no_sum_is_longer_than_its_word_in_any_format_of_the_study():
    settings = study.SETTINGS
    for sample_bits in settings["sample_bits"]:
        for weight_bits in settings["weight_bits"]:
            for term_bits in settings["term_bits"]:
                fmt = fp.Format(sample_bits=sample_bits, weight_bits=weight_bits,
                                term_bits=term_bits)
                words = fp.word_lengths(fmt)
                for value in (-(2 ** (fmt.value_bits - 1)), 2 ** (fmt.value_bits - 1) - 1):
                    term = fv.rounded(value * (2**weight_bits - 1), fmt.dropped_bits)
                    assert fits(term, words["term"]) and fits(96 * 75 * term, words["sum"])
                if weight_bits <= term_bits <= fmt.value_bits + weight_bits:
                    assert words["term"] == (term_bits, True)  # as long as the setting says


def test_kept_bits_set_the_dropped_bits():
    # 11 + 2 bits of a value times 5 bits of a weight make 18 bits. 12 are kept.
    fmt = fp.Format(sample_bits=11, weight_bits=5, term_bits=12)
    assert (fmt.value_bits, fmt.dropped_bits) == (13, 6)
    words = fp.word_lengths(fmt, waves=11)
    assert words["term"] == (12, True) and words["sum"] == (12 + 11, True)  # 96 * 11 terms: 11 bits
    # A product that is shorter than the kept bits loses nothing
    assert replace(fmt, term_bits=20).dropped_bits == 0
    assert fp.word_lengths(replace(fmt, term_bits=20))["term"] == (18, True)


# --- The filter and the noise of single words -------------------------------------------------


def pulse(t):
    # Complex pulse of 33 % bandwidth, centred at t = 0 (s). The real part is I, the imaginary one Q
    spread = 2.35482 / (2.0 * np.pi * 0.33 * F0)
    return np.exp(-0.5 * (t / spread) ** 2 + 2j * np.pi * F0 * t)


@pytest.mark.parametrize("taps, error_db", [(4, -31), (6, -45), (8, -57), (10, -60)])
def test_filter_gives_i_and_q_between_the_samples(taps, error_db):
    steps, n = 32, np.arange(-60, 61)
    coefficients = fp.interpolation_filter(taps, steps)
    error = power = 0.0
    for start in (0.0, 0.37):  # centre of the pulse, in samples
        signal = pulse((n - start) / FS).real
        for phase in range(steps):
            for number in range(-40, 41):
                used = signal[60 + number - taps // 2 + 1 :][:taps]  # around this sample
                got = coefficients[phase] @ used
                exact = pulse((number + phase / steps - start) / FS)
                error += abs(got[0] + 1j * got[1] - exact) ** 2
                power += abs(exact) ** 2
    assert 10 * np.log10(error / power) == pytest.approx(error_db, abs=0.5)


def speckle():
    # Signal of one channel from 1,500 random echoes, as a function of the time in samples
    rng = np.random.default_rng(2)
    arrival, strength = rng.uniform(-20, 1460, 1500), rng.standard_normal(1500)
    return lambda t: np.array([(strength * pulse((v - arrival) / FS)).sum() for v in np.ravel(t)])


def channel_values(fmt, rf, delay):
    # I and Q of the model for one channel at delays in steps, in the unit of ``rf``
    nothing = np.zeros(delay.size, dtype=int)
    echo = (np.arange(delay.size), delay >> fmt.step_bits, delay % 2**fmt.step_bits, nothing)
    samples = fp.quantize(rf[None], 1.0, fmt.sample_bits)
    [(i, q)] = fp.filter_echoes(fmt, study.image_tables(fmt), samples, [echo])
    return (i + 1j * q) / (2 ** (fmt.sample_bits - 1) - 1) / 4  # two extra bits


def error_db(got, exact):
    return 10 * np.log10(np.mean(np.abs(got - exact) ** 2) / np.mean(np.abs(exact) ** 2))


def test_noise_of_single_words_matches_the_textbook():
    signal = speckle()
    rf = signal(np.arange(1440)).real
    size = np.abs(rf).max()
    rng = np.random.default_rng(3)
    # Delay step: an error that is uniform within a step turns the phase by 2 pi f times as much.
    # The mean square frequency of the echoes is f0^2 plus half the squared width of the spectrum.
    times = rng.uniform(20, 1420, 4000)
    exact = signal(times) / size
    square = (F0 / FS) ** 2 * (1 + (0.33 / 2.35482) ** 2 / 2)
    for step_bits in range(2, 7):
        fmt = replace(VERY_FINE, step_bits=step_bits)
        got = channel_values(fmt, rf / size, np.round(times * 2**step_bits).astype(int))
        expected = (2 * np.pi) ** 2 * square / 12 / 4**step_bits
        assert error_db(got, exact) == pytest.approx(10 * np.log10(expected), abs=1)
    # Sample bits: white noise of a twelfth of a squared step per sample. It passes the filter, and
    # the two extra bits add a rounding with a quarter of the step. The reference is the same model
    # with 16-bit samples, so that the error of the filter itself (-60 dB) does not count.
    fmt = replace(VERY_FINE, step_bits=6)
    delay = rng.integers(20 * 64, 1420 * 64, 4000)
    exact = channel_values(fmt, rf / size, delay)
    gain = np.mean(np.sum(fp.interpolation_filter(10, 64) ** 2, axis=-1))
    for bits in range(8, 13):
        step = 1 / (2 ** (bits - 1) - 1)
        expected = 2 * (gain + 1 / 16) * step**2 / 12 / np.mean(np.abs(exact) ** 2)
        got = channel_values(replace(fmt, sample_bits=bits), rf / size, delay)
        assert error_db(got, exact) == pytest.approx(10 * np.log10(expected), abs=1)


# --- Against floating-point DAS ---------------------------------------------------------------


def test_very_fine_words_agree_with_floating_point_das(monkeypatch, tmp_path):
    # Two cysts and two points at 10 to 20 mm, with scatterers only around them
    monkeypatch.setattr(study, "FIELD", ((-14e-3, 12e-3), (8e-3, 22e-3)))
    places = study.Targets(((9e-3, 10e-3), (9e-3, 20e-3)), ((0.0, 15e-3), (-9e-3, 15e-3)), 2e-3)
    rf = np.zeros((75, 128, 1600), dtype=np.float32)
    for wave in picmus.ANGLE_SETS[11]:
        rf[wave] = study.simulate_wave(900, wave)
    case = study.prepare(rf, tmp_path / "rf.npy", places, {fp.DEPTH_GAIN: (1, 11)}, map)
    [changes] = study.try_formats(
        [case], [VERY_FINE], [study.image_tables(VERY_FINE)], (1, 11), map)
    largest = study.largest_changes(changes)
    assert largest["contrast_db"] < 0.05
    assert max(largest["lateral"], largest["axial"]) < 0.002
    assert max(largest["gcnr"], largest["ks_distance"]) < 0.003


def test_gain_and_scale_follow_their_definition():
    gain = fp.depth_gain(3000, 5.208)
    # 1 cm of depth is 270.5 samples, there and back
    assert 20 * np.log10(gain[541] / gain[0]) == pytest.approx(5.208 * 541 / 270.545, abs=1e-3)
    assert np.all(gain[1439:] == gain[1439])  # constant behind the last sample of the model
    assert np.all(fp.depth_gain(10, 0.0) == 1.0)
    # The largest amplified sample from 5 mm (sample 136) to sample 1439 becomes 1
    rf = np.zeros((2, 3, 2000))
    rf[0, 0, 135], rf[0, 0, 1440] = 100.0, 100.0  # ringing of the probe, and behind the model
    rf[1, 2, 136], rf[0, 1, 1000] = -3.0, 2.0
    gain = fp.depth_gain(2000, 5.208)
    assert fp.input_scale(rf, 5.208) == pytest.approx(1 / (2.0 * gain[1000]))
    assert fp.input_scale(rf, 0.0) == pytest.approx(1 / 3.0)


# --- Files ------------------------------------------------------------------------------------


def test_a_format_file_keeps_every_number_and_refuses_changes(tmp_path):
    fmt = FORMATS[1]
    tables, path = study.image_tables(fmt), tmp_path / "format.json"
    path.write_text(fp.format_text(fmt, tables, {"run": "test"}), encoding="utf-8")
    got_format, got_tables = fp.read_format(path)
    assert got_format == fmt
    for name, table in asdict(tables).items():
        np.testing.assert_array_equal(getattr(got_tables, name), table)
    # One changed number, in the format or in a table
    content = json.loads(path.read_text(encoding="utf-8"))
    for group, name, value in (("format", "taps", 8), ("tables", "window", [1, 2, 3])):
        changed = json.loads(json.dumps(content))
        changed[group][name] = value
        path.write_text(json.dumps(changed), encoding="utf-8")
        with pytest.raises(ValueError, match="was changed"):
            fp.read_format(path)
    path.write_text(json.dumps({**content, "version": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        fp.read_format(path)


def read_hex(path, bits, signed):
    # Numbers of a file in two's complement, as a testbench reads them: one list per line
    def number(text):
        value = int(text, 16)
        assert len(text) == (bits + 3) // 4
        return value - 16 ** len(text) if signed and value >= 16 ** len(text) / 2 else value

    return [[number(text) for text in line.split("_")] for line in path.read_text().split()]


@pytest.mark.parametrize("fmt", FORMATS)
def test_vectors_hold_what_a_testbench_needs(fmt, tmp_path):
    folder = tmp_path / "vectors"
    fv.write_vectors(folder, fmt)
    index = json.loads((folder / "index.json").read_text())
    size = index["sizes"]
    words = index["tables"]
    tables = fp.Tables(**{
        name: np.array(read_hex(folder / f"{name}.hex", word["bits"], word["signed"])).reshape(
            word["order"]) for name, word in words.items()})
    rows, columns = (axis.ravel() for axis in np.indices((size["rows"], size["columns"])))
    seen = {"saturated": 0, "before": 0, "behind": 0, "places": set(), "middle": set()}
    shift = fmt.coefficient_bits - 4
    for case in index["cases"]:
        shape = (size["waves"], size["elements"], size["samples"])
        raw, samples = (np.array(read_hex(
            folder / case / name, index[name]["bits"], True)).reshape(shape)
            for name in ("raw.hex", "samples.hex"))
        # The samples are the raw values over 16, rounded and limited to their word
        half = 2 ** (fmt.sample_bits - 1)
        np.testing.assert_array_equal(
            samples, np.clip(np.floor(raw / 16 + 0.5), -half, half - 1))
        # The files alone are enough to repeat the sums with the model for arrays
        sums = sum(fp.integer_das(fmt, tables, samples[wave], wave, rows, columns)
                   for wave in range(size["waves"]))
        bits = index["image.hex"]["fields"]["i_sum"]["bits"]
        assert read_hex(folder / case / "image.hex", bits, True) == sums.T.tolist()

        fields = index["steps.hex"]["fields"]
        lines = (folder / case / "steps.hex").read_text().split()
        assert len(lines) == size["waves"] * size["elements"] * rows.size
        for line in lines:
            step = {}
            for text, (name, word) in zip(line.split("_"), fields.items()):
                value = int(text, 16)
                if word["signed"] and value >= 16 ** len(text) / 2:
                    value -= 16 ** len(text)
                assert fits(value, (word["bits"], word["signed"])), name
                step[name] = value
            seen["places"].add(step["place"])
            if step["place"] >= 256:
                continue  # not used
            seen["before"] += step["number"] < 0
            seen["behind"] += step["number"] >= size["samples"]
            for name in "iq":
                exact = step[f"{name}_exact"]
                # Values that the filter makes too large, and values exactly in the middle
                seen["saturated"] += step[name] != fv.rounded(exact, shift)
                if exact % 2**shift == 2 ** (shift - 1):
                    seen["middle"].add(exact > 0)
    assert seen["saturated"] > 10 and seen["before"] and seen["behind"]
    assert seen["middle"] == {True, False}  # above and below zero
    if fmt.step_bits == 6:
        assert {255, 256} <= seen["places"]  # the last place inside and the first one outside


def test_vectors_are_the_same_every_time_and_overwrite_nothing(tmp_path, monkeypatch):
    fmt, path = FORMATS[1], tmp_path / "format.json"
    path.write_text(fp.format_text(fmt, study.image_tables(fmt), {}), encoding="utf-8")
    monkeypatch.setattr(fp, "FORMAT_FILE", path)
    for name in ("a", "b"):
        assert fv.main(["--output", str(tmp_path / name)]) == 0
    files = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*.*"))
    assert len(files) == 1 + 8 + 5 * 4  # index, tables, and four files for every case
    for name in files:
        content = (tmp_path / "a" / name).read_bytes()
        assert content == (tmp_path / "b" / name).read_bytes() and b"\r" not in content
    with pytest.raises(FileExistsError):
        fv.main(["--output", str(tmp_path / "a")])


def test_vectors_are_not_written_if_the_models_disagree(tmp_path, monkeypatch):
    monkeypatch.setattr(fp, "integer_das", lambda *args: np.zeros((2, 12), dtype=int))
    with pytest.raises(AssertionError, match="do not agree"):
        fv.write_vectors(tmp_path / "vectors", FORMATS[1])
