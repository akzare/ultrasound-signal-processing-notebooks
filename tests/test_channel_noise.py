"""Tests of the per-channel SNR: its definition, both measuring methods, and the check command."""

import json

import numpy as np
import pytest

from us_sim import channel_noise as cn
from us_sim import noise_check, noise_check_analysis, probe, runs, simulate

FS, F0, C = 20.832e6, 5.208e6, 1540.0  # sampling rate, centre frequency (Hz), sound speed (m/s)
BAND = (0.665 * F0, 1.335 * F0)  # common receive filter, Hz
ANGLES = np.radians(np.linspace(-16, 16, 75))
# Eight elements beside a lesion: two groups of four with a gap between them
ELEMENTS = probe.linear_array(128, 0.3e-3)[[36, 37, 38, 39, 88, 89, 90, 91]]
DEPTH, HALF, N = 15e-3, 2e-3, 1000  # lesion depth and half of its height (m), samples per record
GATE = slice(int(np.ceil(13e-3 * 2 / C * FS)), int(17e-3 * 2 / C * FS) + 1)  # 13 to 17 mm


@pytest.fixture(scope="module")
def clean():
    # Speckle from 8 to 22 mm depth, without noise. Nothing returns from below.
    rng = np.random.default_rng(0)
    points = np.column_stack(
        [rng.uniform(-19e-3, 19e-3, 1500), np.zeros(1500), rng.uniform(8e-3, 22e-3, 1500)])
    strength = rng.standard_normal(1500)
    return np.stack([simulate.channel_data(ELEMENTS, points, strength, FS, N, F0, 0.33, angle=a)
                     for a in ANGLES])


def noise_power_after_filter(rms):
    # White noise spreads its power evenly up to FS / 2. The filter passes the band and, on each
    # side, a slope of a fifth of its width, over which cos^4 has the mean 3/8.
    width = BAND[1] - BAND[0]
    return rms**2 * (width + 2 * 0.2 * width * 3 / 8) / (FS / 2)


def test_known_snr_follows_the_definition():
    assert cn.receive_band(F0) == pytest.approx(BAND)
    # A tone inside the band keeps its power, half of the squared amplitude
    tone = 3.0 * np.cos(2 * np.pi * F0 * np.arange(4000) / FS)[None, None]
    noise = 0.5 * np.random.default_rng(0).standard_normal((40, 1, 4000))
    gate = np.zeros(4000, bool)
    gate[1000:3000] = True  # away from the ends of the tone
    expected = 10 * np.log10(4.5 / noise_power_after_filter(0.5))
    assert cn.known_snr_db(tone, noise, FS, BAND, gate) == pytest.approx(expected, abs=0.15)


def test_gate_and_background_elements_match_the_geometry():
    np.testing.assert_array_equal(
        np.flatnonzero(cn.depth_gate(N, FS, 13e-3, 17e-3, C)), np.arange(N)[GATE])
    # Lesion of 2 mm radius at x = 1 mm: elements from 4 to 10 mm away, on both sides
    x = probe.linear_array(128, 0.3e-3)[:, 0]
    chosen = x[cn.background_elements(probe.linear_array(128, 0.3e-3), 1e-3, 2e-3)]
    assert chosen.min() == pytest.approx(-8.85e-3) and chosen.max() == pytest.approx(10.95e-3)
    assert not np.any(np.abs(chosen - 1e-3) < 4e-3) and len(chosen) == 40


def test_pairs_use_each_element_once_and_skip_gaps():
    # Positions in units of the pitch: 0-1-2, a gap, 7-8
    assert cn.neighbour_pairs(np.array([0.0, 1.0, 2.0, 7.0, 8.0])) == [0, 3]


def test_neighbours_measure_the_noise_and_not_the_echo(clean):
    # One estimate per pair; noise of known power is added to the same echoes
    depths = np.arange(DEPTH - HALF, DEPTH + HALF, 0.1e-3)
    signal = np.mean(cn.filtered_power(clean[37:38], FS, BAND)[:, GATE])

    def measure(rf):
        return cn.neighbour_noise(rf, ELEMENTS, ANGLES, FS, BAND, depths)

    # Without noise almost everything agrees: what is left is 30 dB below the echo
    assert len(measure(clean)) == 4
    assert 10 * np.log10(signal / measure(clean).mean()) > 30
    # Noise of 0.3 times the echo power (after the filter) is found within 0.5 dB
    rms = np.sqrt(0.3 * signal / noise_power_after_filter(1.0))
    noisy = clean + rms * np.random.default_rng(1).standard_normal(clean.shape)
    assert 10 * np.log10(measure(noisy).mean() / (0.3 * signal)) == pytest.approx(0, abs=0.5)
    # A different gain of every element is not noise, and neither is a small delay of every
    # second element (one sample, a quarter of a period)
    uneven = noisy * np.array([1.0, 0.8, 1.1, 0.9, 1.0, 1.2, 0.9, 1.0])[:, None]
    uneven[:, ::2] = np.roll(uneven[:, ::2], 1, axis=-1)
    assert 10 * np.log10(measure(uneven).mean() / measure(noisy).mean()) == pytest.approx(
        0, abs=0.5)


def test_both_methods_measure_a_known_snr_despite_time_gain(clean):
    # The gain rises by 12 dB from the lesion to the deep, echo-free part of the record
    depth = np.arange(N) / FS * C / 2
    gain = 10 ** (np.clip(depth - DEPTH, 0, 15e-3) / 15e-3 * 12 / 20)
    signal = np.mean(cn.filtered_power(clean[37:38], FS, BAND)[:, GATE])
    rms = np.sqrt(signal / 10 / noise_power_after_filter(1.0))  # 10 dB below the echo
    rf = (clean + rms * np.random.default_rng(2).standard_normal(clean.shape)) * gain
    deep = depth > 31e-3
    got = cn.measure_snr(rf, ELEMENTS, ANGLES, FS, F0, DEPTH, HALF, deep)
    assert got["neighbour_snr_db"] == pytest.approx(10, abs=0.7)
    assert got["quiet_snr_db"] == pytest.approx(10, abs=0.7)
    # The deep noise is about 12 dB stronger; within the lesion's depth the gain rises a little
    assert 10 * np.log10(got["quiet_ratio"]) == pytest.approx(-11.4, abs=0.5)
    # Without a deep part only one method is left
    assert "quiet_snr_db" not in cn.measure_snr(rf, ELEMENTS, ANGLES, FS, F0, DEPTH, HALF)


def test_record_ratio_is_the_noise_level_of_pr_1(clean):
    level = 0.4  # rms of the noise over rms of the echoes, over the whole record
    noise = np.random.default_rng(3).standard_normal(clean.shape)
    rf = clean + level * np.sqrt(np.mean(clean**2)) * noise
    whole, deep = np.ones(N, bool), np.arange(N) / FS * C / 2 > 31e-3
    assert cn.record_ratio(rf, FS, F0, whole, deep) == pytest.approx(level, rel=0.05)


def test_snr_is_minus_infinity_if_all_power_is_noise():
    assert cn.snr_db(11.0, 1.0) == pytest.approx(10)
    assert cn.snr_db(0.9, 1.0) == -np.inf


@pytest.fixture(scope="module")
def quick_run(tmp_path_factory):
    # One quick run of the command with only four elements, shared by the tests below
    folder = tmp_path_factory.mktemp("data") / "run"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(noise_check, "background", lambda: np.array([36, 37, 90, 91]))
        noise_check.main(["--quick", "--workers", "1", "--output", str(folder)])
    return folder


def test_check_command_and_its_analysis(quick_run, tmp_path):
    noise_check_analysis.main([str(quick_run), "--output", str(tmp_path)])
    numbers = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    # Three cases at two depths and two levels, each close to the known level
    assert len(numbers["records"]) == 12
    for record in numbers["records"]:
        assert abs(record["neighbour"]["error_db"]) < 2 and abs(record["quiet"]["error_db"]) < 2
    # A 20 times weaker noise raises the SNR by 26 dB
    pr1 = numbers["pr1_snr_db"]
    assert pr1["0.05"] - pr1["1.0"] == pytest.approx(26.02, abs=0.01)
    assert 5 < pr1["1.0"] < 15
    text = (tmp_path / "analysis.md").read_text(encoding="utf-8")
    assert "| Known SNR | constant, 15.0 mm |" in text and "| 20 dB |" in text


def test_analysis_trusts_levels_only_up_to_the_first_large_error():
    def row(case, level, error):
        return {"case": case, "depth": 0.015, "known_snr_db": level,
                "neighbour_snr_db": level + error, "quiet_snr_db": level}

    # Mean errors over two phantoms: 0.5 and 0.9 dB are fine, -1.5 dB is not
    rows = [row("a", 0.0, 0.4), row("a", 0.0, 0.6), row("a", 10.0, 0.9), row("a", 20.0, -1.5),
            row("a", 30.0, 0.0), row("b", 0.0, 0.0), row("b", 10.0, 0.0), row("b", 20.0, 0.0)]
    records = noise_check_analysis.summarise(rows)
    assert records[0]["neighbour"]["error_db"] == pytest.approx(0.5)
    assert records[0]["neighbour"]["scatter_db"] == pytest.approx(0.1414, abs=1e-3)
    assert noise_check_analysis.trusted_limits(records) == {15.0: 10.0}
    # If the lowest level already fails, nothing is trusted
    bad = noise_check_analysis.summarise([row("a", 0.0, 1.2), row("a", 10.0, 0.0)])
    assert noise_check_analysis.trusted_limits(bad) == {15.0: None}


def test_a_stopped_check_resumes(tmp_path, monkeypatch):
    # Fake phantoms: the second one stops the run at the first attempt
    stops = [True]

    def phantom(seed, scatterers, levels, workers):
        if seed == 1 and stops.pop():
            raise KeyboardInterrupt
        return [{"seed": seed}]

    monkeypatch.setattr(noise_check, "measure_phantom", phantom)
    monkeypatch.setattr(noise_check, "pr1_snr", lambda phantoms: [9.0])
    command = ["--workers", "1", "--output", str(tmp_path / "run")]
    with pytest.raises(KeyboardInterrupt):
        noise_check.main(command)
    # The second attempt goes through and keeps the phantom that was finished
    stops.append(False)
    noise_check.main([*command, "--resume"])
    results = runs.read_run(tmp_path / "run", noise_check.RUN_VERSION)[1]
    assert [r["seed"] for r in results["rows"]] == [0, 1, 2, 3]
