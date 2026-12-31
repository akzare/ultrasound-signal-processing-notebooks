import numpy as np
import pytest

from us_sim import acoustics as ac
from us_sim import beamform, gcnr_bias, image, probe, simulate

FS, F0 = 40e6, 5e6  # sampling rate and pulse centre frequency, in Hz
EL = probe.linear_array(64, 0.3e-3)  # 64 elements, 0.3 mm apart


# Channel data of one point scatterer at pos (m), recorded down to 30 mm
def one_point(pos, angle=0.0, **kw):
    n = simulate.n_samples_for(0.03, FS)
    return simulate.channel_data(EL, pos, 1.0, FS, n, F0, angle=angle, **kw)


def test_echo_arrives_at_round_trip_time():
    # The echo must peak after the way down plus the way back to the element
    z = 0.02  # depth in m
    rf = one_point([0, 0, z])
    m = 10  # any element away from the centre
    expected = (z + np.hypot(EL[m, 0], z)) / ac.C_TISSUE
    env = np.abs(beamform.hilbert(rf[m]))  # envelope: its peak marks the arrival time
    assert np.argmax(env) / FS == pytest.approx(expected, abs=1 / FS)


@pytest.mark.parametrize("angle", [0.0, np.radians(8), np.radians(-8)])
def test_point_target_is_reconstructed_where_it_is(angle):
    # The brightest pixel must sit on the scatterer, with and without steering
    x0, z0 = 2e-3, 0.02  # true position in m
    rf = one_point([x0, 0, z0], angle)
    x = np.linspace(-1e-3, 5e-3, 121)  # 0.05 mm steps
    z = np.linspace(0.018, 0.022, 161)  # 0.025 mm steps
    env = np.abs(beamform.das(rf, EL, beamform.pixel_grid(x, z), FS, angle=angle))
    iz, ix = np.unravel_index(np.argmax(env), env.shape)
    assert x[ix] == pytest.approx(x0, abs=0.1e-3)
    assert z[iz] == pytest.approx(z0, abs=0.08e-3)


def test_focusing_beats_unfocused_sum():
    # Without delays, the echoes of a near target reach the elements out of phase and cancel
    rf = one_point([0, 0, 0.012])
    focused = abs(beamform.das(rf, EL, np.array([[0, 0, 0.012]]), FS, f_number=None,
                               window="rect")[0])
    unfocused = np.abs(beamform.hilbert(rf.mean(axis=0))).max()
    assert focused > 3 * unfocused


def test_without_f_number_every_element_counts():
    # Only a corner element of an 8 x 8 array receives a signal: it is one of 64 equal weights
    el = probe.matrix_array(8, 0.3e-3)
    rf = np.zeros((64, 1024))
    rf[0] = 1.0
    out = beamform.das(rf, el, np.array([[0, 0, 0.01]]), FS, f_number=None, window="rect")
    assert abs(out[0]) == pytest.approx(1 / 64)


def test_coherent_sum_gives_10log10_n_snr_gain():
    # Averaging N channels divides the power of independent noise by N
    rng = np.random.default_rng(0)
    el = probe.linear_array(16, 0.3e-3)
    noise = rng.standard_normal((16, 20000))
    pts = np.zeros((400, 3))  # 400 depths, for a stable average
    pts[:, 2] = np.linspace(0.01, 0.3, 400)
    out = beamform.das(noise, el, pts, FS, f_number=None, window="rect")
    # A single element at the centre gives the noise power before averaging
    one = beamform.das(noise, el[:1] * 0, pts, FS, f_number=None, window="rect")
    gain = 10 * np.log10(np.mean(abs(one) ** 2) / np.mean(abs(out) ** 2))
    assert gain == pytest.approx(10 * np.log10(16), abs=1.5)


def test_compounding_narrows_or_keeps_the_target_and_checks_lengths():
    # A target on the axis keeps its amplitude when three angles are added in phase
    angles = np.radians([-6, 0, 6])
    data = [one_point([0, 0, 0.02], a) for a in angles]
    pt = np.array([[0.0, 0, 0.02]])
    both = abs(beamform.compound(data, EL, pt, FS, angles)[0])
    single = abs(beamform.das(data[1], EL, pt, FS)[0])
    assert both == pytest.approx(single, rel=0.15)
    # Wrong input must be refused: too few data sets, then an unknown window
    with pytest.raises(ValueError):
        beamform.compound(data[:2], EL, pt, FS, angles)
    with pytest.raises(ValueError):
        beamform.das(data[0], EL, pt, FS, window="box")


def test_attenuation_reduces_echo_by_the_path_loss():
    # The same target without and with 0.5 dB/cm/MHz
    a = one_point([0, 0, 0.02])
    b = one_point([0, 0, 0.02], alpha_db_mhz_cm=0.5)
    path = 0.02 + np.hypot(EL[32, 0], 0.02)  # way down plus way back to element 32, in m
    ratio = 20 * np.log10(abs(b[32]).max() / abs(a[32]).max())
    assert ratio == pytest.approx(-ac.attenuation_db(0.5, F0, path), abs=0.05)


def test_directivity_weakens_oblique_elements():
    # A wide element receives less from the side (element 0) than from the front (element 32)
    a = one_point([0, 0, 0.01])
    b = one_point([0, 0, 0.01], element_width=0.27e-3)
    assert abs(b[0]).max() / abs(a[0]).max() < abs(b[32]).max() / abs(a[32]).max() < 1.0001


def test_scatterers_outside_record_are_ignored():
    # A target at 0.5 m is far below the recorded depth: the record must stay empty
    rf = simulate.channel_data(EL, [0, 0, 0.5], 1.0, FS, 512, F0)
    assert not rf.any()


def test_cyst_phantom_is_empty_inside_and_reproducible():
    # Scatterer count, x range, z range, cyst centre and cyst radius (m)
    args = (500, (-5e-3, 5e-3), (10e-3, 20e-3), (0, 15e-3), 2e-3)
    p, a = simulate.cyst_phantom(*args, seed=3)
    assert np.all(np.hypot(p[:, 0], p[:, 2] - 15e-3) > 2e-3) and len(p) == len(a) < 500
    # The same seed must give the same phantom
    np.testing.assert_array_equal(p, simulate.cyst_phantom(*args, seed=3)[0])


def test_log_compress():
    # The maximum is 0 dB, a tenth is -20 dB, and zero stops at the display floor
    out = image.log_compress(np.array([1.0, 0.1, 0.0]), 60)
    np.testing.assert_allclose(out, [0, -20, -60])
    assert np.all(image.log_compress(np.zeros(3)) == -60)  # an empty image is black
    # A given reference replaces the maximum as the 0 dB level
    assert image.log_compress(np.array([1.0]), reference=10.0)[0] == pytest.approx(-20)


def test_width_and_contrast_metrics():
    # The width of a Gaussian at half amplitude (-6 dB) is known exactly
    x = np.linspace(-5, 5, 2001)
    g = np.exp(-0.5 * x**2)
    assert image.width_at(g, x) == pytest.approx(2 * np.sqrt(2 * np.log(10 ** 0.3)), abs=1e-3)
    with pytest.raises(ValueError):
        image.width_at(np.ones(10), np.arange(10))  # a flat profile has no edges
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 20000)
    assert image.gcnr(a, a + 100) == pytest.approx(1.0)  # fully separate regions
    assert image.gcnr(a, a) == pytest.approx(0.0, abs=1e-9)  # identical regions
    # A tenth of the amplitude is -20 dB
    assert image.contrast_db(np.full(4, 0.1), np.ones(4)) == pytest.approx(-20)


def speckle_pixels(power_ratio, n_inside=20000, n_outside=60000):
    """Independent envelope pixels inside (dark) and outside (bright) a lesion."""
    rng = np.random.default_rng(0)
    return np.sqrt(rng.exponential(1.0, n_inside)), np.sqrt(rng.exponential(power_ratio, n_outside))


@pytest.mark.parametrize("power_ratio", [2, 4, 10, 100])
def test_gcnr_and_ks_match_the_exact_value_for_speckle(power_ratio):
    # Large regions, so sampling noise is small. gCNR may lose up to 0.012 inside one bin.
    inside, outside = speckle_pixels(power_ratio)
    exact = gcnr_bias.exact_score(power_ratio)
    assert image.gcnr(inside, outside) == pytest.approx(exact, abs=0.02)
    assert image.ks_distance(inside, outside) == pytest.approx(exact, abs=0.01)


@pytest.mark.parametrize("display", [np.log, np.square, lambda v: v**0.3, lambda v: v**4])
def test_gcnr_and_ks_do_not_depend_on_display_settings(display):
    # A display curve that keeps the pixel order must give exactly the same score
    inside, outside = speckle_pixels(4)
    for score in (image.gcnr, image.ks_distance):
        assert score(display(inside), display(outside)) == score(inside, outside)


def test_separate_regions_score_one_whatever_their_size_and_nan_is_refused():
    # Two regions without overlap, one with three times as many pixels
    dark, bright = np.linspace(0, 1, 1000), np.linspace(2, 3, 3000)
    for score in (image.gcnr, image.ks_distance):
        assert score(dark, bright) == score(bright, dark) == 1.0
    # NaN cannot be ranked: an error is better than a wrong score
    with pytest.raises(ValueError):
        image.gcnr([np.nan, 1.0], bright)


def test_cyst_regions_cover_the_right_areas_and_leave_out_the_edge():
    x, z = np.linspace(-6e-3, 6e-3, 241), np.linspace(14e-3, 26e-3, 241)  # 0.05 mm steps
    center, radius, pixel = (0.5e-3, 20.2e-3), 3e-3, 0.05e-3**2  # m, m, m^2
    inside, ring = image.cyst_regions(x, z, center, radius)
    # Disc up to 0.8 radii, ring from 1.2 to 1.8 radii
    assert inside.sum() * pixel == pytest.approx(np.pi * (0.8 * radius) ** 2, rel=0.01)
    assert ring.sum() * pixel == pytest.approx(np.pi * (1.8**2 - 1.2**2) * radius**2, rel=0.01)
    # Both are centred on the cyst, which is off the middle of the image
    for mask in (inside, ring):
        rows, columns = np.nonzero(mask)
        assert (x[columns].mean(), z[rows].mean()) == pytest.approx(center, abs=0.05e-3)
