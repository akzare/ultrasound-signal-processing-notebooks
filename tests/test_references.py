"""The package against references that share no code with it.

Each reference is written out from the physics or taken from NumPy or SciPy, so a wrong formula
in the package cannot hide behind the same mistake in its test.
"""

import numpy as np
import pytest
from scipy import signal

from us_sim import acoustics as ac
from us_sim import beamform, doppler, probe, simulate

FS, F0, C = 40e6, 5e6, 1540.0  # sampling rate (Hz), centre frequency (Hz), speed of sound (m/s)
SIGMA_F = 0.6 * F0 / 2.35482  # spectral width of the pulse, Hz: 60 % bandwidth over 2 sqrt(2 ln 2)
DB = 8.685890  # one neper in dB
LOSS = 0.5 * 5.0 * 100.0 / DB  # 0.5 dB/cm/MHz at 5 MHz, in nepers per metre


def pulse(t):
    # Complex pulse centred at t = 0: Gaussian envelope times a 5 MHz carrier
    return np.exp(-0.5 * (2 * np.pi * SIGMA_F * t) ** 2 + 2j * np.pi * F0 * t)


@pytest.mark.parametrize(
    "x, z, angle_deg", [(8e-3, 0.02, 0), (0.0, 0.02, 9), (-8e-3, 0.03, 9), (8e-3, 0.02, -12)])
def test_steered_wave_agrees_with_many_small_sources(x, z, angle_deg):
    # Huygens: small sources along the array plane, fired one after the other, add up to a steered
    # plane wave. Its arrival time and its loss at the scatterer follow without any path formula.
    angle = np.radians(angle_deg)
    source = np.arange(-0.09, 0.09, 0.05e-3)  # positions, m: six sources per wavelength
    fire = source * np.sin(angle) / C  # firing times, s
    way = np.hypot(x - source, z)  # from every source to the scatterer, m
    delay = probe.plane_wave_delay(np.array([[x, 0.0, z]]), angle)[0]  # the package's arrival, s
    t = delay + np.arange(-120, 121) * 5e-9  # window around it, s
    waves = pulse(t[:, None] - fire - way / C) / np.sqrt(way)
    clean = np.abs(waves.sum(axis=1))
    lossy = np.abs((waves * np.exp(-LOSS * way)).sum(axis=1))
    # The centre of the envelope is the arrival time
    assert np.sum(t * clean**2) / np.sum(clean**2) == pytest.approx(delay, abs=1e-9)

    # Loss on the way down in the simulator: loss of the whole echo minus loss on the way back
    el = probe.linear_array(8, 0.3e-3)
    n = simulate.n_samples_for(0.035, FS)
    peak = [np.abs(signal.hilbert(simulate.channel_data(
        el, [x, 0, z], 1.0, FS, n, F0, angle=angle, alpha_db_mhz_cm=alpha)[0])).max()
        for alpha in (0.0, 0.5)]
    down = np.log(peak[0] / peak[1]) - LOSS * np.hypot(x - el[0, 0], z)
    assert DB * down == pytest.approx(DB * np.log(clean.max() / lossy.max()), abs=0.03)


def test_channel_data_agrees_with_a_direct_sum_of_echoes():
    # Steering, loss and element directivity together, for 30 random scatterers
    rng = np.random.default_rng(1)
    x, z, a = rng.uniform(-8e-3, 8e-3, 30), rng.uniform(8e-3, 25e-3, 30), rng.standard_normal(30)
    el, width, angle = probe.linear_array(8, 0.3e-3), 0.27e-3, np.radians(9)
    n = simulate.n_samples_for(0.028, FS)
    t = np.arange(n)[:, None] / FS  # one row per sample; the columns below are scatterers
    expected = []
    for xe in el[:, 0]:
        back = np.hypot(x - xe, z)  # way back, m
        arrival = (x * np.sin(angle) + z * np.cos(angle) + back) / C
        s = np.pi * width * (x - xe) / back * F0 / C  # phase across the element, rad
        directivity = np.sin(s) / s * z / back
        # The steered wave has travelled z / cos(angle) through tissue when it reaches depth z
        loss = np.exp(-LOSS * (z / np.cos(angle) + back))
        gain = a * directivity * loss * 0.01 / back  # spreading is 1 at 1 cm
        expected.append((pulse(t - arrival).real * gain).sum(axis=1))
    rf = simulate.channel_data(el, np.column_stack([x, 0 * x, z]), a, FS, n, F0, angle=angle,
                               alpha_db_mhz_cm=0.5, element_width=width)
    np.testing.assert_allclose(rf, expected, atol=1e-3 * np.abs(expected).max())


@pytest.mark.parametrize(
    "angle_deg, f_number, window", [(0, 1.0, "hann"), (9, 1.5, "hann"), (0, 1.5, "rect")])
def test_das_agrees_with_delay_and_sum_of_the_exact_pulse(angle_deg, f_number, window):
    # The echoes of a point target are known in closed form, so the reference interpolates nothing
    angle, target = np.radians(angle_deg), np.array([0.4e-3, 0.0, 0.02])
    el = probe.linear_array(64, 0.3e-3)
    x, z = np.linspace(-2e-3, 3e-3, 41), np.linspace(0.0192, 0.0208, 41)
    xx, zz = np.meshgrid(x, z)
    total, weight = np.zeros(xx.shape, complex), np.zeros(xx.shape)
    for xe in el[:, 0]:
        to_target = np.hypot(target[0] - xe, target[2])
        # Path to the pixel minus path to the target, down and back, m
        extra = ((xx - target[0]) * np.sin(angle) + (zz - target[2]) * np.cos(angle)
                 + np.hypot(xx - xe, zz) - to_target)
        u = np.abs(xx - xe) / (zz / (2 * f_number))  # 0 at the aperture centre, 1 at its edge
        w = np.where(u < 1, np.cos(np.pi * u / 2) ** 2 if window == "hann" else 1.0, 0.0)
        total += w * 0.01 / to_target * pulse(extra / C)
        weight += w
    expected = total / weight
    n = simulate.n_samples_for(0.03, FS)
    rf = simulate.channel_data(el, target, 1.0, FS, n, F0, angle=angle)
    got = beamform.das(rf, el, beamform.pixel_grid(x, z), FS, angle, f_number, window)
    # Linear interpolation at 8 samples per period lowers the level by 0.4 to 0.5 dB ...
    level = np.abs(got).max() / np.abs(expected).max()
    assert 20 * np.log10(level) == pytest.approx(-0.45, abs=0.1)
    # ... and leaves an error below 2.5 % of the peak
    np.testing.assert_allclose(got / level, expected, atol=0.025 * np.abs(expected).max())


def test_echo_with_loss_agrees_with_the_closed_form():
    # Loss proportional to frequency moves a Gaussian spectrum to a lower centre frequency
    depth, n = 0.05, 4096
    k = 0.7e-6 * 100.0 / DB * 2 * depth  # nepers per Hz over the round trip, for 0.7 dB/cm/MHz
    t = np.arange(n) / FS - 2 * depth / C  # time from the arrival, s
    peak = np.exp(-k * F0 + 0.5 * (k * SIGMA_F) ** 2)
    carrier = np.cos(2 * np.pi * (F0 - k * SIGMA_F**2) * t)
    expected = peak * np.exp(-0.5 * (2 * np.pi * SIGMA_F * t) ** 2) * carrier
    got = ac.echo_frequency_domain(depth, FS, n, F0, alpha_db_mhz_cm=0.7)
    np.testing.assert_allclose(got, expected, atol=2e-3 * peak)


def test_wall_filter_subtracts_an_ordinary_polynomial_fit():
    rng = np.random.default_rng(0)
    k = np.arange(24)  # pulse number
    re, im = rng.standard_normal((2, 24))
    trend = [np.polyval(np.polyfit(k, part, 2), k) for part in (re, im)]
    expected = re - trend[0] + 1j * (im - trend[1])
    np.testing.assert_allclose(doppler.wall_filter(re + 1j * im, 2), expected, atol=1e-12)


def test_spectrogram_agrees_with_scipy():
    rng = np.random.default_rng(0)
    prf, k = 5000.0, np.arange(512)
    # A tone that rises in frequency, plus noise
    iq = np.exp(2j * np.pi * (300 * k / prf + 2000 * (k / prf) ** 2))
    iq = iq + 0.1 * rng.standard_normal(512)
    times, freqs, power = doppler.spectrogram(iq, prf)
    f, t, expected = signal.spectrogram(iq, prf, window=np.hanning(64), noverlap=48, nfft=256,
                                        detrend=False, return_onesided=False)
    order = np.argsort(f)  # SciPy starts at zero frequency, the package at the lowest one
    np.testing.assert_allclose(times, t)
    np.testing.assert_allclose(freqs, f[order])
    np.testing.assert_allclose(power / power.max(), expected[order] / expected.max(), atol=1e-12)
