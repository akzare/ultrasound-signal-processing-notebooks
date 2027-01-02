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


@pytest.mark.parametrize("fast", [False, True])
def test_channel_data_agrees_with_a_direct_sum_of_echoes(fast):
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
                               alpha_db_mhz_cm=0.5, element_width=width, fast=fast)
    np.testing.assert_allclose(rf, expected, atol=1e-3 * np.abs(expected).max())


def test_fast_channel_data_keeps_echoes_that_the_record_cuts_off():
    # One element 5 mm beside the centre, and a scatterer straight below it. A steered wave passes
    # the element 0.2 us before the centre, so the echo of a very near scatterer starts before
    # sample 0. The other two echoes arrive at the last sample, and far behind it.
    n, x = 1000, -5e-3
    t = np.arange(n) / FS
    last = (n - 1) / FS * C / 2.0  # depth whose echo arrives with the last sample, m
    for depth, angle, seen in (
            (1e-9, np.arcsin(0.0616), True), (last, 0.0, True), (1.2 * last, 0.0, False)):
        got = simulate.channel_data(
            np.array([[x, 0.0, 0.0]]), [x, 0.0, depth], 1.0, FS, n, F0, angle=angle, fast=True)[0]
        arrival = (x * np.sin(angle) + depth * np.cos(angle) + depth) / C
        strength = 0.01 / max(depth, 1e-3)  # spreading is 1 at 1 cm, and limited below 1 mm
        expected = strength * pulse(t - arrival).real
        assert (np.abs(got).max() > 0.1) == seen
        np.testing.assert_allclose(got, expected, atol=1e-3 * strength)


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


def test_das_without_options_still_gives_the_first_results():
    # The delay-and-sum before the options for PICMUS, written out. Every bit must stay the same.
    rng = np.random.default_rng(0)
    el, rf = probe.linear_array(16, 0.3e-3), rng.standard_normal((16, 700))
    points = beamform.pixel_grid(np.linspace(-3e-3, 3e-3, 21), np.linspace(1e-3, 12e-3, 30))
    p, angle = points.reshape(-1, 3), np.radians(7)
    iq, t = signal.hilbert(rf, axis=-1), np.arange(700)
    total, weight = np.zeros(len(p), dtype=complex), np.zeros(len(p))
    for m, element in enumerate(el):
        u = np.hypot(p[:, 0] - element[0], p[:, 1]) / (p[:, 2] / (2.0 * 1.5))
        w = np.where(u < 1.0, np.cos(0.5 * np.pi * u) ** 2, 0.0)
        sample = (probe.plane_wave_delay(p, angle) + np.linalg.norm(p - element, axis=1) / C) * FS
        total += w * (np.interp(sample, t, iq[m].real, left=0, right=0)
                      + 1j * np.interp(sample, t, iq[m].imag, left=0, right=0))
        weight += w
    expected = (total / np.maximum(weight, 1e-12)).reshape(points.shape[:-1])
    np.testing.assert_array_equal(beamform.das(rf, el, points, FS, angle, 1.5), expected)


def test_upsampling_gives_the_exactly_delayed_pulse():
    # A pulse sampled only 4 times per period. Between the samples its value is known exactly.
    fs, f0, late = 20.832e6, 5.208e6, 3.3e-6  # Hz, Hz, s
    sigma_f = 0.33 * f0 / 2.35482

    def exact(t):
        return np.exp(-0.5 * (2 * np.pi * sigma_f * (t - late)) ** 2
                      + 2j * np.pi * f0 * (t - late))

    rf = exact(np.arange(150) / fs).real
    fine = beamform.analytic_signal(rf, fs, upsample=8)
    np.testing.assert_allclose(fine, exact(np.arange(1200) / (8 * fs)), atol=1e-4)
    # Eight times finer samples leave almost nothing of the loss of linear interpolation. A point
    # half a sample away from the next one loses 3 dB without upsampling.
    el, depth = np.zeros((1, 3)), 60.5 / fs * C / 2
    rf = exact(np.arange(150) / fs + late - 60.5 / fs).real[None]
    level = [abs(beamform.das(rf, el, np.array([[0, 0, depth]]), fs, window="rect", upsample=n)[0])
             for n in (1, 8)]
    assert 20 * np.log10(level[0]) == pytest.approx(-3.0, abs=0.1)
    assert 20 * np.log10(level[1]) == pytest.approx(0.0, abs=0.01)


def test_receive_windows_agree_with_scipy():
    u = np.abs(np.linspace(-1, 1, 2001))  # place in the aperture, from edge to edge
    np.testing.assert_allclose(beamform.receive_weight(u, "tukey25"),
                               signal.windows.tukey(2001, 0.25), atol=1e-12)
    np.testing.assert_allclose(beamform.receive_weight(u, "hann"),
                               signal.windows.hann(2001), atol=1e-12)
    # Nothing outside the aperture counts
    for window in ("rect", "hann", "tukey25"):
        assert not beamform.receive_weight(np.array([1.0, 1.7]), window).any()


@pytest.mark.parametrize(
    "f, gain", [(2.5e6, 0.0), (3.0e6, 0.0), (3.3e6, 0.5), (4.0e6, 1.0), (6.0e6, 1.0),
                (6.9e6, 0.5), (7.5e6, 0.0)])
def test_receive_filter_follows_its_design(f, gain):
    # Pass band from 3.6 to 6.6 MHz. Its slopes are a fifth of the band wide: 0.6 MHz.
    t = np.arange(4000) / FS
    got = beamform.analytic_signal(np.cos(2 * np.pi * f * t), FS, band=(3.6e6, 6.6e6))
    # Away from the ends of the record, the tone keeps its phase and changes only its amplitude
    middle = slice(1000, 3000)
    np.testing.assert_allclose(got[middle], gain * np.exp(2j * np.pi * f * t)[middle], atol=0.01)


def test_point_width_follows_the_fourier_transform_of_the_window():
    # At one angle the lateral profile of a point is the Fourier transform of the receive window
    f_number, depth, wavelength = 1.75, 0.02, C / F0
    x = np.linspace(-0.8e-3, 0.8e-3, 161)
    u = np.linspace(-1, 1, 2001)
    # Element at u: it lies u x depth / (2 f-number) to the side and sees x under this phase
    side = u * depth / (2 * f_number)
    phase = 2 * np.pi * x[:, None] * side / np.hypot(side, depth) / wavelength
    profile = np.abs(np.sum(signal.windows.tukey(2001, 0.25) * np.exp(1j * phase), axis=1))
    expected = np.ptp(x[profile >= 0.5012 * profile.max()])
    el = probe.linear_array(64, 0.2e-3)
    rf = simulate.channel_data(el, [0, 0, depth], 1.0, FS, simulate.n_samples_for(0.025, FS), F0,
                               fractional_bandwidth=0.2)
    points = beamform.pixel_grid(x, np.array([depth]))
    options = {"f_number": f_number, "window": "tukey25", "upsample": 8}
    image = np.abs(beamform.das(rf, el, points, FS, **options))[0]
    assert np.ptp(x[image >= 0.5012 * image.max()]) == pytest.approx(expected, rel=0.04)
    # Without division by the weights, the level grows by the sum of the weights
    weights = beamform.receive_weight(np.abs(el[:, 0]) / (depth / (2 * f_number)), "tukey25")
    plain = np.abs(beamform.das(rf, el, points, FS, normalise=False, **options))[0]
    assert plain[80] / image[80] == pytest.approx(weights.sum())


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
