import numpy as np
import pytest
from scipy.signal import hilbert

from us_sim import acoustics as ac
from us_sim import probe

FS, F0 = 40e6, 5e6


def test_attenuation_units():
    assert ac.attenuation_db(0.5, 5e6, 0.04) == pytest.approx(10.0)
    assert ac.attenuation_np_per_m(0.5, 5e6) == pytest.approx(28.78, abs=0.01)
    assert ac.wavelength(F0) == pytest.approx(0.308e-3)


def test_pulse_peaks_at_zero_with_requested_bandwidth():
    t = np.arange(-2000, 2001) / FS
    p = ac.gaussian_pulse(t, F0, 0.6)
    assert p[2000] == p.max() == 1.0
    f, a = ac.amplitude_spectrum(p, FS)
    above = f[a >= 0.5 * a.max()]
    assert (above[-1] - above[0]) / F0 == pytest.approx(0.6, abs=0.02)


def test_amplitude_spectrum_uses_true_rate():
    t = np.arange(400) / FS
    f, a = ac.amplitude_spectrum(np.cos(2 * np.pi * F0 * t), FS)
    assert f[np.argmax(a)] == pytest.approx(F0)
    assert a.max() == pytest.approx(1.0)


def test_frequency_domain_echo_matches_time_domain_pulse():
    n, depth = 2048, 0.015
    x = ac.echo_frequency_domain(depth, FS, n, F0)
    t = np.arange(n) / FS
    np.testing.assert_allclose(x, ac.gaussian_pulse(t - 2 * depth / ac.C_TISSUE, F0), atol=1e-6)


def test_echo_refuses_to_wrap_around():
    with pytest.raises(ValueError):
        ac.echo_frequency_domain(0.02, FS, 1024, F0)


def test_attenuation_lowers_amplitude_and_centre_frequency():
    n, depth = 4096, 0.04
    clean = ac.echo_frequency_domain(depth, FS, n, F0)
    lossy = ac.echo_frequency_domain(depth, FS, n, F0, alpha_db_mhz_cm=0.5)
    f, a0 = ac.amplitude_spectrum(clean, FS)
    _, a1 = ac.amplitude_spectrum(lossy, FS)
    assert f[np.argmax(a1)] < f[np.argmax(a0)] - 0.2e6
    loss = 20 * np.log10(a1.max() / a0.max())
    assert -22 < loss < -16  # about 20 dB round trip at 5 MHz, less after the downshift


def test_delay_signal_shifts_the_envelope_peak():
    t = np.arange(1024) / FS
    x = ac.gaussian_pulse(t - 10e-6, F0)
    y = ac.delay_signal(x, 1.23e-6, FS)
    np.testing.assert_allclose(y, ac.gaussian_pulse(t - 11.23e-6, F0), atol=1e-6)
    assert np.argmax(abs(hilbert(ac.delay_signal(x, -2e-6, FS)))) == pytest.approx(320, abs=1)
    assert np.abs(ac.delay_signal(x, 30e-6, FS)).max() < 1e-6  # leaves the record, no wrap


def test_arrays_and_delays():
    e = probe.linear_array(5, 1e-3)
    np.testing.assert_allclose(e[:, 0], np.arange(-2, 3) * 1e-3, atol=1e-12)
    m = probe.matrix_array(4, 1e-3)
    assert m.shape == (16, 3) and np.allclose(m.mean(axis=0), 0)
    d = probe.focusing_delays(e, [0, 0, 0.01])
    assert d[2] == 0 and d[0] == d[4] > d[1] > 0
    pts = np.array([[0.0, 0, 0.0154], [0.0154, 0, 0.0]])
    np.testing.assert_allclose(probe.plane_wave_delay(pts, 0.0), [10e-6, 0])
    np.testing.assert_allclose(probe.plane_wave_delay(pts, np.pi / 2), [0, 10e-6], atol=1e-18)
