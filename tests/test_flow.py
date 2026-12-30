import numpy as np
import pytest

from us_sim import beamform, doppler, flow, probe

FS, F0, PRF = 40e6, 5e6, 5000.0


@pytest.mark.parametrize("tilt_deg", [30, -30])
def test_velocity_through_the_whole_chain(tilt_deg):
    vessel = flow.Vessel(tilt=np.radians(tilt_deg), peak_speed=0.3)
    el = probe.linear_array(64, 0.3e-3)
    x = np.linspace(-1e-3, 1e-3, 5)
    z = np.linspace(-0.6e-3, 0.6e-3, 5) + vessel.center_depth
    pts = beamform.pixel_grid(x, z)
    iq = flow.ensemble(vessel, el, pts, FS, F0, PRF, 16, seed=1)
    v = doppler.velocity(doppler.mean_frequency(doppler.wall_filter(iq, 0), PRF), F0)
    truth = vessel.axial_velocity(*np.meshgrid(x, z))
    assert np.sign(np.median(v)) == np.sign(tilt_deg)
    assert np.median(v) == pytest.approx(np.median(truth), rel=0.15)


def test_vessel_geometry():
    v = flow.Vessel()
    assert v.speed(0.0) == pytest.approx(0.4) and v.speed(v.radius) == 0
    assert v.axial_velocity(np.array(0.0), np.array(v.center_depth)) == pytest.approx(0.2)
    assert v.axial_velocity(np.array(0.0), np.array(v.center_depth + 0.006)) == 0
