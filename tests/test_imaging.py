import numpy as np
import pytest

from us_sim import acoustics as ac
from us_sim import beamform, image, probe, simulate

FS, F0 = 40e6, 5e6
EL = probe.linear_array(64, 0.3e-3)


def one_point(pos, angle=0.0, **kw):
    n = simulate.n_samples_for(0.03, FS)
    return simulate.channel_data(EL, pos, 1.0, FS, n, F0, angle=angle, **kw)


def test_echo_arrives_at_round_trip_time():
    z = 0.02
    rf = one_point([0, 0, z])
    m = 10
    expected = (z + np.hypot(EL[m, 0], z)) / ac.C_TISSUE
    env = np.abs(beamform.hilbert(rf[m]))
    assert np.argmax(env) / FS == pytest.approx(expected, abs=1 / FS)


@pytest.mark.parametrize("angle", [0.0, np.radians(8), np.radians(-8)])
def test_point_target_is_reconstructed_where_it_is(angle):
    x0, z0 = 2e-3, 0.02
    rf = one_point([x0, 0, z0], angle)
    x = np.linspace(-1e-3, 5e-3, 121)
    z = np.linspace(0.018, 0.022, 161)
    env = np.abs(beamform.das(rf, EL, beamform.pixel_grid(x, z), FS, angle=angle))
    iz, ix = np.unravel_index(np.argmax(env), env.shape)
    assert x[ix] == pytest.approx(x0, abs=0.1e-3)
    assert z[iz] == pytest.approx(z0, abs=0.08e-3)


def test_focusing_beats_unfocused_sum():
    rf = one_point([0, 0, 0.012])
    focused = abs(beamform.das(rf, EL, np.array([[0, 0, 0.012]]), FS, f_number=None,
                               window="rect")[0])
    unfocused = np.abs(beamform.hilbert(rf.mean(axis=0))).max()
    assert focused > 3 * unfocused


def test_coherent_sum_gives_10log10_n_snr_gain():
    rng = np.random.default_rng(0)
    el = probe.linear_array(16, 0.3e-3)
    noise = rng.standard_normal((16, 20000))
    pts = np.zeros((400, 3))
    pts[:, 2] = np.linspace(0.01, 0.3, 400)
    out = beamform.das(noise, el, pts, FS, f_number=None, window="rect")
    one = beamform.das(noise, el[:1] * 0, pts, FS, f_number=None, window="rect")
    gain = 10 * np.log10(np.mean(abs(one) ** 2) / np.mean(abs(out) ** 2))
    assert gain == pytest.approx(10 * np.log10(16), abs=1.5)


def test_compounding_narrows_or_keeps_the_target_and_checks_lengths():
    angles = np.radians([-6, 0, 6])
    data = [one_point([0, 0, 0.02], a) for a in angles]
    pt = np.array([[0.0, 0, 0.02]])
    both = abs(beamform.compound(data, EL, pt, FS, angles)[0])
    single = abs(beamform.das(data[1], EL, pt, FS)[0])
    assert both == pytest.approx(single, rel=0.15)
    with pytest.raises(ValueError):
        beamform.compound(data[:2], EL, pt, FS, angles)
    with pytest.raises(ValueError):
        beamform.das(data[0], EL, pt, FS, window="box")


def test_attenuation_reduces_echo_by_the_path_loss():
    a = one_point([0, 0, 0.02])
    b = one_point([0, 0, 0.02], alpha_db_mhz_cm=0.5)
    path = 0.02 + np.hypot(EL[32, 0], 0.02)
    ratio = 20 * np.log10(abs(b[32]).max() / abs(a[32]).max())
    assert ratio == pytest.approx(-ac.attenuation_db(0.5, F0, path), abs=0.05)


def test_directivity_weakens_oblique_elements():
    a = one_point([0, 0, 0.01])
    b = one_point([0, 0, 0.01], element_width=0.27e-3)
    assert abs(b[0]).max() / abs(a[0]).max() < abs(b[32]).max() / abs(a[32]).max() < 1.0001


def test_scatterers_outside_record_are_ignored():
    rf = simulate.channel_data(EL, [0, 0, 0.5], 1.0, FS, 512, F0)
    assert not rf.any()


def test_cyst_phantom_is_empty_inside_and_reproducible():
    args = (500, (-5e-3, 5e-3), (10e-3, 20e-3), (0, 15e-3), 2e-3)
    p, a = simulate.cyst_phantom(*args, seed=3)
    assert np.all(np.hypot(p[:, 0], p[:, 2] - 15e-3) > 2e-3) and len(p) == len(a) < 500
    np.testing.assert_array_equal(p, simulate.cyst_phantom(*args, seed=3)[0])


def test_log_compress():
    out = image.log_compress(np.array([1.0, 0.1, 0.0]), 60)
    np.testing.assert_allclose(out, [0, -20, -60])
    assert np.all(image.log_compress(np.zeros(3)) == -60)
    assert image.log_compress(np.array([1.0]), reference=10.0)[0] == pytest.approx(-20)


def test_width_and_contrast_metrics():
    x = np.linspace(-5, 5, 2001)
    g = np.exp(-0.5 * x**2)
    assert image.width_at(g, x) == pytest.approx(2 * np.sqrt(2 * np.log(10 ** 0.3)), abs=1e-3)
    with pytest.raises(ValueError):
        image.width_at(np.ones(10), np.arange(10))
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 20000)
    assert image.gcnr(a, a + 100) == pytest.approx(1.0)
    assert image.gcnr(a, a) == pytest.approx(0.0, abs=1e-9)
    assert image.contrast_db(np.full(4, 0.1), np.ones(4)) == pytest.approx(-20)
