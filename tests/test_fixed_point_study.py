"""Tests of the search for word lengths, of the test on new data and of both reports."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from us_sim import fixed_point as fp
from us_sim import fixed_point_analysis as analysis
from us_sim import fixed_point_confirm as confirm
from us_sim import fixed_point_study as study
from us_sim import picmus
from us_sim.checkpoint import Steps, checkpoint_folder
from us_sim.fixed_point import Format
from us_sim.runs import read_run

GOOD = Format(6, 11, 6, 10, 6, 11)  # passes on the small phantom
BAD = Format(0, 8, 4, 7, 4, 8)  # fails by far


@pytest.fixture
def small(monkeypatch, tmp_path):
    """Both commands on a phantom of 1 cm with one cyst and five waves, and without PICMUS."""
    monkeypatch.setattr(
        picmus, "ANGLE_SETS", {1: (37,), 11: (30, 37, 44), 75: (20, 30, 37, 44, 54)})
    monkeypatch.setattr(study, "FIELD", ((-5e-3, 5e-3), (10e-3, 20e-3)))
    monkeypatch.setattr(study, "RECORD", 700)
    monkeypatch.setattr(confirm, "NOISE_DEPTH", 15e-3)
    monkeypatch.setattr(confirm, "SEEDS", (0, 1))
    seeds = []  # the phantoms that were simulated

    def simulate(seed, parallel):
        seeds.append(seed)
        rf = np.zeros((75, 128, study.RECORD), dtype=np.float32)
        for wave in picmus.ANGLE_SETS[75]:
            rf[wave] = study.simulate_wave(seed, wave)
        return rf

    def closed(*args):
        raise AssertionError("PICMUS was opened")

    for module in (study, confirm):
        monkeypatch.setattr(module, "targets", lambda: study.Targets((), ((0.0, 15e-3),), 2e-3))
        monkeypatch.setattr(module, "simulate", simulate)
    monkeypatch.setattr(picmus, "load", closed)
    monkeypatch.setattr(confirm, "check_files", closed)

    def set_format(fmt):
        path = tmp_path / "format.json"
        path.write_text(fp.format_text(fmt, study.image_tables(fmt), {}), encoding="utf-8")
        monkeypatch.setattr(fp, "FORMAT_FILE", path)

    return SimpleNamespace(seeds=seeds, set_format=set_format, simulate=simulate)


# --- Changes of the scores --------------------------------------------------------------------


def triangle(axis, center, width):
    # A lobe with straight sides. Its -6 dB width is proportional to ``width`` without any error.
    return np.maximum(1.0 - np.abs(axis - axis[center]) / width, 0.0)


def phantom_image(lateral, axial, cyst_factor):
    # Brightness of the whole image: speckle, four darker cysts and five lobes of known widths
    x, z = picmus.image_axes()
    image = np.random.default_rng(0).rayleigh(1.0, (z.size, x.size))
    places = study.targets()
    for center, factor in zip(places.cysts, cyst_factor):
        image[np.hypot(x - center[0], z[:, None] - center[1]) < places.cyst_radius] *= factor
    for (point_x, point_z), width, length in zip(places.points, lateral, axial):
        column, row = np.abs(x - point_x).argmin(), np.abs(z - point_z).argmin()
        square = picmus.point_mask(x, z, (point_x, point_z))
        lobe = 50.0 * np.outer(triangle(z, row, length), triangle(x, column, width))
        image[square] = lobe[square]
    return image


def test_changes_match_the_scores_of_whole_images():
    x, z = picmus.image_axes()
    places, regions = study.targets(), study.find_regions(study.targets())
    assert regions.rows.size < 0.12 * x.size * z.size  # only the pixels around the targets
    before = phantom_image([6e-4] * 5, [5e-4] * 5, [0.1, 0.1, 0.35, 0.35])
    after = phantom_image([6e-4, 6.3e-4, 6e-4, 5.7e-4, 6e-4], [5e-4, 5e-4, 5.1e-4, 5e-4, 4.9e-4],
                          [0.1, 0.2, 0.35, 0.30])
    change = study.compare(*(image[regions.rows, regions.columns] for image in (before, after)),
                           regions)
    # Widths: as they were set
    assert change["lateral"] == pytest.approx([0, 0.05, 0, -0.05, 0], abs=1e-9)
    assert change["axial"] == pytest.approx([0, 0, 0.02, 0, -0.02], abs=1e-9)
    # Contrast: twice the brightness inside is 6.02 dB
    db = [0, 20 * np.log10(2), 0, 20 * np.log10(0.30 / 0.35)]
    assert change["contrast_db"] == pytest.approx(db, abs=1e-9)
    # gCNR and KS distance: as the functions of U1 find them in the whole images
    scores = [[picmus.cyst_scores(image, x, z, center, places.cyst_radius)
               for center in places.cysts] for image in (before, after)]
    for name, key in (("gcnr_each", "gcnr"), ("ks_distance", "ks_distance")):
        assert change[name] == pytest.approx([b[key] - a[key] for a, b in zip(*scores)], abs=1e-12)
        assert np.count_nonzero(change[name]) == 2
    assert change["gcnr"] == [pytest.approx(np.mean(change["gcnr_each"]))]


def test_widths_go_through_the_same_pixel():
    # Two rows are almost equally bright, but one lobe is 10 % wider. A change of a billionth moves
    # the maximum to the other row. This must not count as a change of the width.
    x = np.arange(21.0)
    numbers = np.arange(3 * 21).reshape(3, 21)
    before = np.stack([0 * x, triangle(x, 10, 5.0), (1 - 1e-9) * triangle(x, 10, 5.5)])
    after = before.copy()
    after[1] *= 1 - 2e-9
    regions = study.Regions(None, None, [], [(numbers, x, np.arange(3.0))])
    change = study.compare(before.ravel(), after.ravel(), regions)
    assert change["lateral"] == [pytest.approx(0, abs=1e-6)]


def test_missing_lobes_and_empty_cysts_fail():
    regions = study.find_regions(study.targets())
    image = phantom_image([6e-4] * 5, [5e-4] * 5, [0.1] * 4)[regions.rows, regions.columns]
    flat = image.copy()
    flat[regions.points[2][0]] = 1.0  # no lobe any more
    empty = image.copy()
    empty[regions.cysts[1][0]] = 0.0  # no signal inside: the contrast is minus infinity
    for changed, name in ((flat, "lateral"), (empty, "contrast_db")):
        change = study.compare(image, changed, regions)
        assert study.largest_changes([change])[name] == np.inf
        assert study.used_share([change]) == np.inf


def record(angles=1, **changes):
    # Changes of one image: nothing but ``changes``
    return {"angles": angles, **{name: [0.0] for name in (*study.LIMITS, "gcnr_each")}, **changes}


@pytest.mark.parametrize("name, limit", [("contrast_db", 0.5), ("ks_distance", 0.01),
                                         ("gcnr", 0.01), ("lateral", 0.02), ("axial", 0.02)])
def test_the_gate_passes_exactly_at_each_limit(name, limit):
    # The limits are written here once more, so nobody changes them by mistake
    for change, passed in ((limit, True), (-limit, True), (1.01 * limit, False),
                           (-1.01 * limit, False), (float("nan"), False)):
        groups = {"data": [record(), record(**{name: [0.0, change]}), record(11)]}
        rows = analysis.gate_rows(groups, [1, 11])
        assert [row["passed"] for row in rows] == [passed, True]
    # A single cyst is reported, but it has no limit
    [row] = analysis.gate_rows({"data": [record(gcnr_each=[0.5])]}, [1])
    assert row["passed"] and row["largest"]["gcnr_each"] == 0.5


# --- Images -----------------------------------------------------------------------------------


def test_every_image_adds_up_its_own_waves():
    # Wave 37 alone for 1 angle. The result of wave n is n, and for the second array 100 n.
    waves = study.waves_of((1, 11))
    assert waves == sorted(picmus.ANGLE_SETS[11])
    sums = study.add_waves((1, 11), waves, [[np.array([n]), np.array([100 * n])] for n in waves])
    assert [int(total[0]) for total in sums[1]] == [37, 3700]
    assert [int(total[0]) for total in sums[11]] == [sum(waves), 100 * sum(waves)]


def test_formats_measured_together_give_the_same_as_one_by_one(small, tmp_path):
    # Formats share their echoes and their filter output. This must not mix them up.
    case = study.prepare(small.simulate(900, map), tmp_path / "rf.npy", study.targets(),
                         {fp.DEPTH_GAIN: (1, 11), 0.0: (1, 11)}, map)
    formats = [GOOD] + [replace(GOOD, **change) for change in (
        {"weight_bits": 4}, {"term_bits": 9}, {"coefficient_bits": 8}, {"taps": 4},
        {"sample_bits": 9}, {"step_bits": 3}, {"gain": 0.0})]
    tables = [study.image_tables(fmt) for fmt in formats]
    together = study.try_formats([case], formats, tables, (1, 11), map)
    alone = [study.try_formats([case], [fmt], [table], (1, 11), map)[0]
             for fmt, table in zip(formats, tables)]
    assert together == alone
    assert len({json.dumps(change) for change in alone}) == len(formats)  # no two are the same


# --- The search -------------------------------------------------------------------------------

# A worked example: four settings with a coarse and a fine value each. A format is named after its
# fine settings: S(ample bits), T(aps), C(oefficient bits) and W(eight bits).
VALUES = {"step_bits": (6,), "sample_bits": (10, 12), "taps": (4, 6), "coefficient_bits": (8, 10),
          "weight_bits": (4, 6), "term_bits": (12,)}
# Share of the limits. Formats that the search must not ask for are missing.
SHARES = {"STCW": 0.1, "TCW": 0.3, "SCW": 0.55, "STW": 0.5, "STC": 0.3,  # each passes alone
          "": 2.0, "S": 1.5, "T": 1.6, "C": 1.7, "W": 1.2,  # all coarse: fine weights help most
          "SW": 1.0, "TW": 1.1, "CW": 1.15,  # then fine samples
          "ST": 0.6}  # with fine samples and taps, coarse weights are enough


def name_of(fmt):
    fine = {"S": fmt.sample_bits == 12, "T": fmt.taps == 6, "C": fmt.coefficient_bits == 10,
            "W": fmt.weight_bits == 6}
    return "".join(letter for letter, is_fine in fine.items() if is_fine)


def search(monkeypatch, output, shares, shares_75, resume=False, stop_after=None):
    """The whole search with given shares: the choice, the rounds and everything it measured."""
    measured = []

    def try_formats(cases, formats, tables, counts, parallel):
        if len(measured) == stop_after:
            raise KeyboardInterrupt  # stands for Ctrl+C or a crash
        measured.append([(name_of(fmt), fmt.gain > 0, counts) for fmt in formats])
        table = shares_75 if 75 in counts else shares
        return [[record(contrast_db=[0.5 * table[name] if gain else 1.0])]
                for name, gain, _ in measured[-1]]

    monkeypatch.setattr(study, "try_formats", try_formats)
    monkeypatch.setattr(study, "image_tables", lambda fmt: None)
    monkeypatch.setattr(study, "simulate", lambda seed, parallel: None)
    monkeypatch.setattr(study, "prepare", lambda rf, path, *rest: study.Case(path, None, {}, {}))
    monkeypatch.setattr(study, "BITS_WITHOUT_GAIN", (10, 12))
    chosen, rounds = study.run_study(Steps(output, {}, resume), (900,), VALUES, map)
    return None if chosen is None else name_of(chosen), rounds, measured


def test_search_follows_the_rule_step_by_step(monkeypatch, tmp_path):
    chosen, rounds, measured = search(monkeypatch, tmp_path / "a", SHARES, SHARES)
    assert chosen == "ST"
    path = [(row["step"], row["share"], row["changed"], row["kept"])
            for row in analysis.search_rows(rounds)]
    assert path == [
        # Step 2 starts with all coarse values and makes the setting finer that helps most
        ("2", 2.0, [], True), ("2", 1.2, ["weight_bits"], True), ("2", 1.0, ["sample_bits"], True),
        ("2", 0.5, ["taps"], True),
        # Step 3 tries every fine setting in the fixed order. Now the weights can be coarse again.
        ("3", 1.1, ["sample_bits"], False), ("3", 1.0, ["taps"], False),
        ("3", 0.6, ["weight_bits"], True),
        # One more round changes nothing
        ("3", 1.6, ["sample_bits"], False), ("3", 1.5, ["taps"], False),
        ("4", 0.6, [], True)]
    # Nothing is measured twice at the same angles
    everything = [one for formats in measured for one in formats]
    assert len(everything) == len(set(everything))
    # The table of step 1 holds both values of every setting, the fine one first
    single = [(row["setting"], row["value"], row["share"])
              for row in analysis.single_rows(rounds, gain=True)]
    assert single == [
        ("sample_bits", 12, 0.1), ("sample_bits", 10, 0.3), ("taps", 6, 0.1), ("taps", 4, 0.55),
        ("coefficient_bits", 10, 0.1), ("coefficient_bits", 8, 0.5), ("weight_bits", 6, 0.1),
        ("weight_bits", 4, 0.3)]
    without = analysis.single_rows(rounds, gain=False)
    assert [(row["value"], row["share"]) for row in without] == [(12, 2.0), (10, 2.0)]


def test_search_starts_again_with_75_angles_if_they_fail(monkeypatch, tmp_path):
    chosen, rounds, _ = search(monkeypatch, tmp_path / "a", SHARES, {**SHARES, "ST": 0.8})
    assert chosen == "STW"  # with 75 angles, the weights must stay fine
    steps = [(one["step"], one["angles"]) for one in rounds if one["step"] != "1"]
    check = steps.index(("4", (1, 11, 75)))
    # Before the check only 1 and 11 angles, from then on all three in every round
    assert all(angles == (1, 11) for _, angles in steps[:check])
    assert all(angles == (1, 11, 75) for _, angles in steps[check:])
    path = analysis.search_rows(rounds)
    assert not path[check]["kept"]
    assert (path[check + 1]["step"], path[check + 1]["changed"]) == ("2", [])  # a new start


def test_search_says_when_nothing_passes(monkeypatch, tmp_path):
    # Not even the finest value of a setting passes alone
    chosen, _, _ = search(monkeypatch, tmp_path / "a", dict.fromkeys(SHARES, 0.71), SHARES)
    assert chosen is None
    # No combination passes at 75 angles
    all_fail = dict.fromkeys([*SHARES, "SC", "TC"], 0.71)
    chosen, _, _ = search(monkeypatch, tmp_path / "b", SHARES, all_fail)
    assert chosen is None


def test_a_stopped_search_resumes_with_the_same_result(monkeypatch, tmp_path):
    whole = search(monkeypatch, tmp_path / "whole", SHARES, SHARES)
    for stop_after in (1, 5, len(whole[2]) - 1):
        output = tmp_path / f"stopped-{stop_after}"
        with pytest.raises(KeyboardInterrupt):
            search(monkeypatch, output, SHARES, SHARES, stop_after=stop_after)
        chosen, rounds, measured = search(monkeypatch, output, SHARES, SHARES, resume=True)
        assert (chosen, rounds) == whole[:2]
        assert measured == whole[2][stop_after:]  # only the missing rounds


def test_the_choice_uses_only_a_part_of_the_limits_and_its_own_phantoms():
    assert study.RESERVE == 0.7
    assert study.SEEDS == tuple(range(400, 408)) and confirm.SEEDS == tuple(range(500, 508))
    assert study.QUICK_SEED not in (*study.SEEDS, *confirm.SEEDS)
    # The finest value of every setting is the default of the format
    assert Format() == Format(**{name: values[-1] for name, values in study.SETTINGS.items()})
    assert sorted(study.ORDER) == sorted(study.SETTINGS) == sorted(study.QUICK_SETTINGS)
    for name, values in study.QUICK_SETTINGS.items():
        assert set(values) <= set(study.SETTINGS[name])


# --- The commands -----------------------------------------------------------------------------


def test_study_command_writes_a_format_that_can_be_read_again(small, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(study, "QUICK_SETTINGS", {
        "step_bits": (2, 6), "sample_bits": (8, 12), "taps": (4, 6), "coefficient_bits": (7, 10),
        "weight_bits": (4, 6), "term_bits": (8, 12)})
    monkeypatch.setattr(study, "BITS_WITHOUT_GAIN", (10, 12))
    whole, stopped = tmp_path / "whole", tmp_path / "stopped"
    assert study.main(["--quick", "--workers", "1", "--output", str(whole)]) == 0
    assert small.seeds == [study.QUICK_SEED]
    _, results, _ = read_run(whole, study.RUN_VERSION)
    fmt, tables = fp.read_format(whole / "format.json")
    assert asdict(fmt) == results["chosen"]
    for name, table in asdict(study.image_tables(fmt)).items():
        np.testing.assert_array_equal(getattr(tables, name), table)
    # Stop it in the middle of the search. Resuming gives the same numbers without a new phantom.
    real, calls = study.try_formats, []

    def stop(*args):
        calls.append(1)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(study, "try_formats", stop)
    command = ["--quick", "--workers", "1", "--output", str(stopped)]
    with pytest.raises(KeyboardInterrupt):
        study.main(command)
    monkeypatch.setattr(study, "try_formats", real)
    assert study.main([*command, "--resume"]) == 0
    assert small.seeds == [study.QUICK_SEED] * 2
    assert (stopped / "results.json").read_bytes() == (whole / "results.json").read_bytes()
    assert not checkpoint_folder(stopped).exists()
    # The report names the chosen format and warns of the quick run
    assert analysis.main([str(whole)]) == 0
    report = (whole / "analysis.md").read_text(encoding="utf-8")
    assert "do not use these numbers" in report and f"| Sample bits | {fmt.sample_bits} |" in report
    numbers = json.loads((whole / "analysis.json").read_text(encoding="utf-8"))
    assert numbers["chosen"] == results["chosen"]
    assert len(numbers["single"]) == 12 and len(numbers["single_without_gain"]) == 2


def test_quick_confirmation_never_opens_picmus(small, tmp_path, capsys):
    small.set_format(GOOD)
    output = tmp_path / "quick"
    assert confirm.main(["--quick", "--workers", "1", "--output", str(output)]) == 0
    _, results, _ = read_run(output, confirm.RUN_VERSION)
    assert small.seeds == [study.QUICK_SEED] and results["picmus"] == {}
    [phantom] = results["test"].values()
    assert [[image["angles"] for image in images] for images in phantom.values()] == [[1, 11]] * 2
    assert analysis.main([str(output)]) == 0
    report = (output / "analysis.md").read_text(encoding="utf-8")
    assert "1. Test on new simulated phantoms: pass" in report
    assert "2. Confirmation on PICMUS: not run" in report


def test_a_failed_test_keeps_picmus_closed(small, monkeypatch, tmp_path, capsys):
    small.set_format(BAD)
    monkeypatch.setattr(confirm, "check_files", lambda folder: None)  # the files are there
    output = tmp_path / "run"
    assert confirm.main(["--workers", "1", "--output", str(output)]) == 0  # opening would raise
    assert "PICMUS stays closed" in capsys.readouterr().out
    assert read_run(output, confirm.RUN_VERSION)[1]["picmus"] == {}
    analysis.main([str(output)])
    report = (output / "analysis.md").read_text(encoding="utf-8")
    assert "1. Test on new simulated phantoms: **FAIL**" in report


def test_confirmation_reads_each_picmus_file_once_after_the_test(
        small, monkeypatch, tmp_path, capsys):
    small.set_format(GOOD)
    opened = []
    recording = picmus.Recording(
        small.simulate(2, map), study.ELEMENTS, picmus.ANGLES, picmus.FS, picmus.F0, picmus.C)
    small.seeds.clear()

    def load(path):
        assert small.seeds == [0, 1]  # the test came first
        opened.append(path.name)
        return recording

    # One cyst and no points in every file, where the small phantom has its cyst
    monkeypatch.setattr(picmus, "load", load)
    monkeypatch.setattr(picmus, "POINTS", {})
    monkeypatch.setattr(picmus, "CYSTS", dict.fromkeys(picmus.FILES, ((0.0, 15e-3),)))
    monkeypatch.setattr(picmus, "CYST_RADIUS", dict.fromkeys(picmus.FILES, 2e-3))
    checked = []
    monkeypatch.setattr(confirm, "check_files", checked.append)
    output = tmp_path / "run"
    command = ["--workers", "1", "--output", str(output), "--data", str(tmp_path)]
    assert confirm.main(command) == 0
    assert checked == [tmp_path] and opened == [file.name for file in picmus.FILES.values()]
    manifest, results, _ = read_run(output, confirm.RUN_VERSION)
    assert list(results["test"]) == ["0", "1"] and list(results["picmus"]) == list(picmus.FILES)
    for images in results["picmus"].values():
        assert [image["angles"] for image in images] == [1, 11, 75]
        assert study.used_share(images) < 1
    assert not list(tmp_path.glob("**/*.npy"))  # no copy of a recording is left
    # A recording with another array does not fit the integer tables
    moved = replace(recording, elements=recording.elements + [1e-5, 0.0, 0.0])
    monkeypatch.setattr(picmus, "load", lambda path: moved)
    with pytest.raises(ValueError, match="do not fit"):
        confirm.measure_picmus("phantom-cysts", tmp_path)


def test_confirmation_stops_early_without_format_or_data(small, monkeypatch, tmp_path):
    output = tmp_path / "run"
    monkeypatch.setattr(fp, "FORMAT_FILE", tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError, match="fixed_point_study first"):
        confirm.main(["--quick", "--output", str(output)])
    small.set_format(GOOD)

    def missing(folder):
        raise FileNotFoundError("run fetch_picmus first")

    monkeypatch.setattr(confirm, "check_files", missing)
    with pytest.raises(FileNotFoundError, match="fetch_picmus"):
        confirm.main(["--output", str(output)])
    assert not small.seeds and not checkpoint_folder(output).exists()  # before any work


def test_noise_has_the_stated_level_in_the_receive_band(small):
    rf = small.simulate(0, map)
    noisy = confirm.add_noise(rf, 0)
    noise = (noisy - rf).astype(float)
    # Power beside the cyst: elements 4 to 10 mm from the centre, echoes from 13 to 17 mm depth
    x = (np.arange(128) - 63.5) * 0.3e-3
    beside = (np.abs(x) >= 4e-3) & (np.abs(x) <= 10e-3)
    first, last = (round(2 * depth / 1540 * 20.832e6) for depth in (13e-3, 17e-3))
    echo = np.mean(rf[37, beside, first:last].astype(float) ** 2)
    drawn = np.mean(noise[:, beside, first:last] ** 2)
    assert 10 * np.log10(echo / drawn) == pytest.approx(25.0, abs=0.3)
    # Equally strong in all waves, also in those without echoes, and only in the receive band
    power = noise.var(axis=(1, 2))
    assert power.max() / power.min() < 1.15
    spectrum = np.mean(np.abs(np.fft.rfft(noise, axis=-1)) ** 2, axis=(0, 1))
    f = np.fft.rfftfreq(noise.shape[-1], 1 / 20.832e6)
    assert spectrum[(f < 2.5e6) | (f > 8e6)].max() < 0.01 * spectrum[(f > 4e6) & (f < 6.5e6)].min()
    assert not np.array_equal(confirm.add_noise(rf, 1), noisy)  # other noise for every phantom


# --- Numbers of the report --------------------------------------------------------------------


@pytest.mark.parametrize("taps, pulse_db, worst_db", [(4, -31, -20), (6, -45, -30), (8, -57, -43),
                                                      (10, -60, -47)])
def test_filter_error_in_the_report(taps, pulse_db, worst_db):
    error = analysis.filter_error(Format(step_bits=5, taps=taps, coefficient_bits=16))
    # The same errors as in the time domain (test_fixed_point.py)
    assert error["pulse"] == pytest.approx(pulse_db, abs=0.5)
    # The worst one again with sampled vibrations of a single frequency. It lies at the edge of the
    # receive band, 0.665 or 1.335 times the centre frequency, which is a quarter of the rate.
    largest, coefficients = 0.0, fp.interpolation_filter(taps, 32)
    samples = np.arange(taps) - taps // 2 + 1
    for f in np.linspace(0.665, 1.335, 101) / 4:
        for phase in range(32):
            i, q = coefficients[phase] @ np.exp(2j * np.pi * f * samples)
            exact = np.exp(2j * np.pi * f * phase / 32)
            largest = max(largest, abs(i - exact), abs(q + 1j * exact))
    assert error["worst"] == pytest.approx(20 * np.log10(largest), abs=0.2)
    assert error["worst"] == pytest.approx(worst_db, abs=0.5)


def test_operations_and_memory_by_hand():
    # Two elements, three waves, four taps. Per element: the square of dx and the place in the
    # window. Per element and wave: 8 products in the filter and 2 weights. Per wave: 2 products.
    work = analysis.count_work(Format(6, 12, 4, 10, 6, 13), 2, 3)
    assert work["multiplications"] == 2 * (2 + 3 * (8 + 2)) + 3 * 2
    # Per element: dx and the sum of squares. Per element and wave: the delay, 2 * 3 in the filter
    # and the 2 sums. Per wave: one.
    assert work["additions"] == 2 * (2 + 3 * (1 + 6 + 2)) + 3
    assert (work["square_roots"], work["samples_read"]) == (2, 24)
    # The example in the plan: 12-bit samples, 6 taps with 10 bits, 6-bit weights, 13 kept bits
    fmt = Format(6, 12, 6, 10, 6, 13)
    facts = analysis.describe_format(fmt)
    assert list(analysis.WORDS) == list(facts["word_lengths"])  # every number has a name
    x, z = picmus.image_axes()
    close = np.abs(x[:, None] - study.ELEMENTS[:, 0]) < z[:, None, None] / 2 / 1.75
    assert facts["active_elements"] == pytest.approx(close.sum() / close[..., 0].size, abs=0.05)
    assert [round(work["multiplications"]) for work in facts["work"]] == [737, 7185, 48452]
    assert [round(work["additions"]) for work in facts["work"]] == [690, 6669, 44934]
    assert [work["memory_bits"] for work in facts["work"]] == [40, 48, 52]
    assert facts["memory_bits"] == {
        "samples_of_one_wave": 128 * 1440 * 12, "filter": 64 * 2 * 6 * 10, "window": 256 * 6,
        "positions": (128 + 387 + 609) * 20, "reciprocals": 609 * 18}


def test_analysis_refuses_other_runs(tmp_path):
    (tmp_path / "manifest.json").write_text('{"run_version": "other-v1"}', encoding="utf-8")
    with pytest.raises(ValueError, match="other-v1"):
        analysis.main([str(tmp_path)])
