import numpy as np
import pytest

from us_sim import doppler as dp
from us_sim import lesions

F0, PRF = 5e6, 5000.0


def tone(v, n=128, angle=0.0):
    return np.exp(2j * np.pi * dp.doppler_shift(v, F0, angle) * np.arange(n) / PRF)


@pytest.mark.parametrize("v", [0.3, -0.2, 0.05])
def test_velocity_round_trip_with_angle(v):
    angle = np.radians(40)
    fd = dp.mean_frequency(tone(v, angle=angle), PRF)
    assert dp.velocity(fd, F0, angle) == pytest.approx(v)


def test_aliasing_beyond_nyquist():
    limit = dp.nyquist_velocity(PRF, F0)
    assert limit == pytest.approx(0.385)
    v = dp.velocity(dp.mean_frequency(tone(0.5), PRF), F0)
    assert v == pytest.approx(0.5 - 2 * limit)
    with pytest.raises(ValueError):
        dp.velocity(1.0, F0, np.pi / 2)


def test_wall_filter_removes_clutter_and_keeps_flow():
    n = 64
    t = np.arange(n) / PRF
    clutter = 30 * np.exp(2j * np.pi * 20 * t)
    iq = clutter + tone(0.25, n)
    raw = dp.velocity(dp.mean_frequency(iq, PRF), F0)
    filtered = dp.velocity(dp.mean_frequency(dp.wall_filter(iq, 3), PRF), F0)
    assert abs(raw) < 0.01
    assert filtered == pytest.approx(0.25, abs=0.01)
    assert dp.power(dp.wall_filter(np.full(n, 3 + 1j), 0)) < 1e-20
    with pytest.raises(ValueError):
        dp.wall_filter(iq, n)


def test_spectrogram_peak_and_time_axis():
    t, f, s = dp.spectrogram(tone(0.2, 512), PRF)
    assert f[np.argmax(s[:, 0])] == pytest.approx(dp.doppler_shift(0.2, F0), abs=PRF / 256)
    assert t[0] == pytest.approx(32 / PRF) and t[1] - t[0] == pytest.approx(16 / PRF)
    assert s.shape == (256, 29)
    with pytest.raises(ValueError):
        dp.spectrogram(tone(0.2, 10), PRF)


def test_color_overlay_is_transparent_outside_mask():
    rgba = dp.color_overlay(np.array([0.2, -0.2, 0.2]), np.array([True, True, False]), 0.4)
    assert rgba[0, 0] > 0 and rgba[0, 2] == 0 and rgba[1, 2] > 0 and rgba[1, 0] == 0
    assert rgba[2, 3] == 0 and rgba[0, 3] > 0


def test_lesion_set_is_reproducible_balanced_and_labelled_by_content():
    x, m, y = lesions.make_dataset(40, seed=1)
    np.testing.assert_array_equal(x, lesions.make_dataset(40, seed=1)[0])
    assert y.sum() == 20 and x.min() >= 0 and x.max() <= 1
    assert np.array_equal(m.reshape(40, -1).any(axis=1), y.astype(bool))


def test_classical_baseline_and_dice():
    x, m, y = lesions.make_dataset(100, seed=2)
    p = lesions.classical_probability(x)
    assert lesions.dice(p > 0.12, m) > 0.3
    assert lesions.dice(m, m) == 1.0
    with pytest.raises(ValueError):
        lesions.dice(m[y == 0], m[y == 0])
