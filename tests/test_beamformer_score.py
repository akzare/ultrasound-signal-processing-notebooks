"""Tests of the scoring of other beamformers, with small or drawn data.

tests/test_examples.py scores our own DAS on the full phantom and compares it with the recorded
scores.
"""

import numpy as np
import pytest

from us_sim import beamformer_score as scoring
from us_sim import picmus

X, Z = picmus.image_axes()


def small_scene():
    # Random numbers in place of echoes, from 4 elements. The targets are those of the phantom.
    rf = np.random.default_rng(0).standard_normal((11, 4, 30))
    elements = np.column_stack([np.arange(4) * 0.3e-3, np.zeros(4), np.zeros(4)])
    angles = picmus.ANGLES[list(picmus.ANGLE_SETS[11])]
    recording = picmus.Recording(rf, elements, angles, picmus.FS, picmus.F0, picmus.C)
    return scoring.Scene(recording, scoring.POINTS, scoring.CYSTS, scoring.CYST_RADIUS)


def test_a_beamformer_gets_the_documented_inputs_and_the_waves_are_added():
    scene, calls = small_scene(), []
    rf, elements = scene.recording.rf.copy(), scene.recording.elements.copy()
    used = np.zeros((Z.size, X.size), dtype=bool)
    used[10, 20], used[10, 25], used[300, 7] = True, True, True

    def beamformer(rf, elements, angle, fs, c, pixels):
        calls.append((rf.copy(), elements.copy(), angle, fs, c, pixels.copy()))
        # A beamformer may use its inputs as work space
        rf[:], elements[:], pixels[:] = 0.0, 0.0, 0.0
        k = len(calls)
        return np.full(3, k * np.exp(1j * k))

    images = scoring.form_images(beamformer, scene, X, Z, used)
    # One call per wave, in the order of the angles, with the documented values and units
    assert len(calls) == 11
    for k, (signals, places, angle, fs, c, pixels) in enumerate(calls):
        np.testing.assert_array_equal(signals, rf[k])
        np.testing.assert_array_equal(places, elements)
        assert (fs, c) == (20.832e6, 1540.0)
        np.testing.assert_allclose(
            pixels, [[X[20], 0, Z[10]], [X[25], 0, Z[10]], [X[7], 0, Z[300]]])
    np.testing.assert_allclose(
        np.degrees([call[2] for call in calls])[[0, 5, 10]], [-16, 0, 16], atol=1e-9)
    # 1 angle is the sixth wave alone. 11 angles are the magnitude of the complex sum.
    k = np.arange(1, 12)
    np.testing.assert_allclose(images[1][used], 6.0)
    np.testing.assert_allclose(images[11][used], abs(np.sum(k * np.exp(1j * k))))
    assert not images[1][~used].any() and not images[11][~used].any()
    # The data of the scene is unchanged
    np.testing.assert_array_equal(scene.recording.rf, rf)
    np.testing.assert_array_equal(scene.recording.elements, elements)


def draw(rf, elements, angle, fs, c, pixels):
    # A "beamformer" that draws an image with known scores: spots of given widths at the five
    # points, and speckle that is 20 dB darker in the cysts
    x, z = pixels[:, 0], pixels[:, 2]
    if abs(angle) > 1e-6:
        return np.zeros(len(pixels), dtype=complex)  # so the images at 1 and 11 angles are equal
    image = np.hypot(*np.random.default_rng(1).standard_normal((2, len(pixels))))
    for center_x, center_z in scoring.CYSTS:
        image[np.hypot(x - center_x, z - center_z) < scoring.CYST_RADIUS] *= 0.1
    for (point_x, point_z), width in zip(scoring.POINTS, (0.5e-3, 0.6e-3, 0.7e-3, 0.8e-3, 0.9e-3)):
        near = np.maximum(abs(x - point_x), abs(z - point_z)) < 2.5e-3
        # exp(-x^2 / (2 s^2)) is 0.501 (-6 dB) at x = 1.1754 s. In depth the spots are 0.4 mm wide.
        spot = np.exp(-0.5 * ((x - point_x) / (width / 2.3508)) ** 2
                      - 0.5 * ((z - point_z) / (0.4e-3 / 2.3508)) ** 2)
        image[near] = spot[near]
    return image.astype(complex)


def test_scores_of_a_drawn_image_are_known():
    scores = scoring.mean_scores(draw, [small_scene()])
    for count in (1, 11):
        got = scores[count]
        assert got["lateral_mm"] == pytest.approx(0.7, rel=0.02)
        assert got["axial_mm"] == pytest.approx(0.4, rel=0.03)
        # 20 dB between the mean levels, and a spread of 5.57 dB: 11.1 dB. The exact gCNR is 0.945.
        assert got["cnr_db"] == pytest.approx(20 * np.log10(20 / 5.57), abs=0.3)
        assert got["gcnr"] == pytest.approx(0.945, abs=0.02)
        assert got["ks_distance"] == pytest.approx(0.945, abs=0.02)


@pytest.mark.parametrize("result, message", [
    (lambda n: np.zeros((n, 1), dtype=complex), "one value for each"),
    (lambda n: np.zeros(n), "complex"),
    (lambda n: np.full(n, np.nan + 0j), "NaN"),
])
def test_wrong_results_are_refused(result, message):
    with pytest.raises(ValueError, match=message):
        scoring.mean_scores(lambda rf, elements, angle, fs, c, pixels: result(len(pixels)),
                            [small_scene()])


def test_simulated_phantom_is_as_described(monkeypatch):
    # Few scatterers and two waves, so that it is fast
    monkeypatch.setattr(scoring, "DENSITY", 2e6)
    monkeypatch.setattr(scoring, "WAVES", (0, 37))
    # Keep what goes into the simulator and what comes out
    simulate, calls = scoring.channel_data, []

    def watched(elements, scatterers, strength, *args, **kwargs):
        rf = simulate(elements, scatterers, strength, *args, **kwargs)
        calls.append((scatterers, strength, args[4], rf))
        return rf

    monkeypatch.setattr(scoring, "channel_data", watched)
    scene = scoring.simulated_scene(seed=3)
    places, strength = calls[0][0][:-5], calls[0][1][:-5]  # without the five points
    # 2 scatterers per square millimetre in a field of 14 mm by 27 mm
    assert len(places) == 756
    assert places[:, 0].min() > -13e-3 and places[:, 0].max() < 1e-3
    assert places[:, 2].min() > 8e-3 and places[:, 2].max() < 35e-3
    # Nothing echoes inside the two cysts, and the scatterers outside have a strength of 1 (rms)
    inside = [np.hypot(places[:, 0] + 6e-3, places[:, 2] - z) < 2.5e-3 for z in (15e-3, 28e-3)]
    assert all(part.sum() > 20 and not strength[part].any() for part in inside)
    assert np.std(strength[~(inside[0] | inside[1])]) == pytest.approx(1.0, abs=0.1)
    # The points come last, all at x = 7 mm
    np.testing.assert_allclose(
        calls[0][0][-5:], [[7e-3, 0, z * 1e-3] for z in (10, 16, 22, 28, 34)])
    assert set(calls[0][1][-5:]) == {40.0}
    # Every wave meets the same phantom, each at its own angle
    assert all(np.array_equal(call[0], calls[0][0]) for call in calls)
    np.testing.assert_allclose(np.degrees([call[2] for call in calls]), [-16, 0], atol=1e-9)
    # What the simulator did not give is the noise: 25 dB below the mean power of the echoes
    clean = np.stack([call[3] for call in calls])
    noise = scene.recording.rf - clean
    assert 10 * np.log10(np.mean(clean**2) / np.mean(noise**2)) == pytest.approx(25.0, abs=0.05)
    # Another seed is another phantom
    assert not np.array_equal(scoring.simulated_scene(seed=4).recording.rf, scene.recording.rf)


def test_picmus_scenes_hold_the_right_waves_and_targets(tmp_path, monkeypatch):
    # Without the files, the message says how to get them
    with pytest.raises(FileNotFoundError, match="us_sim.fetch_picmus"):
        scoring.score_beamformer(scoring.our_das, tmp_path)

    # In place of a file: 75 waves whose samples hold the number of the wave
    def load(path):
        rf = np.arange(75.0)[:, None, None] * np.ones((75, 4, 30))
        return picmus.Recording(rf, np.zeros((4, 3)), picmus.ANGLES, 1.0, 2.0, 3.0)

    checked = []
    monkeypatch.setattr(scoring, "check_files", lambda folder, names: checked.extend(names))
    monkeypatch.setattr(picmus, "load", load)
    wires, cysts = scoring.picmus_scenes(tmp_path)
    assert checked == ["phantom-wires", "phantom-cysts"]
    for scene in (wires, cysts):
        assert tuple(scene.recording.rf[:, 0, 0]) == picmus.ANGLE_SETS[11]
        np.testing.assert_array_equal(
            scene.recording.angles, picmus.ANGLES[list(picmus.ANGLE_SETS[11])])
    assert (len(wires.points), len(wires.cysts)) == (7, 0)
    assert (len(cysts.points), len(cysts.cysts), cysts.cyst_radius) == (0, 2, 2e-3)


def test_table_shows_every_score_in_its_place():
    def column(start):
        # Five different numbers, one per score
        return {name: start + k for k, name in enumerate(scoring.ROWS)}

    yours, das = {1: column(10), 11: column(20)}, {1: column(30), 11: column(40)}
    yours[11]["cnr_db"] = float("nan")
    lines = scoring.format_scores(scoring.Scores("Some data", yours, das)).splitlines()
    assert lines[0].split() == ["Some", "data", "1", "angle", "11", "angles"]
    assert lines[1].split() == ["yours", "our", "DAS", "yours", "our", "DAS"]
    assert lines[2].split() == ["Lateral", "width,", "mm", "10.00", "30.00", "20.00", "40.00"]
    assert lines[4].split() == ["CNR,", "dB", "12.00", "32.00", "none", "42.00"]
    assert lines[6].split() == ["KS", "distance", "14.00", "34.00", "24.00", "44.00"]


def test_both_beamformers_are_scored_on_the_same_data(monkeypatch):
    seeds = []
    monkeypatch.setattr(
        scoring, "simulated_scene", lambda seed: seeds.append(seed) or small_scene())
    monkeypatch.setattr(scoring, "our_das", draw)  # in place of our DAS: an image with known scores
    # An empty image has no widths and no contrast, and that must not be an error
    scores = scoring.score_beamformer(
        lambda rf, elements, angle, fs, c, pixels: np.zeros(len(pixels), dtype=complex), seed=7)
    assert seeds == [7] and scores.data.endswith("seed 7")
    assert np.isnan(scores.yours[1]["lateral_mm"]) and np.isnan(scores.yours[11]["cnr_db"])
    assert scores.yours[1]["ks_distance"] == 0.0
    assert scores.das[11]["lateral_mm"] == pytest.approx(0.7, rel=0.02)
