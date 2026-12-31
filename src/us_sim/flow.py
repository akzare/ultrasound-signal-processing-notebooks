"""A tilted vessel with moving blood scatterers, imaged pulse by pulse."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .beamform import das
from .simulate import channel_data, n_samples_for


@dataclass(frozen=True)
class Vessel:
    """Straight vessel in the x-z plane with a parabolic velocity profile.

    ``tilt`` is measured from the lateral axis; positive tilt makes flow to the
    right also move towards the probe.
    """

    center_depth: float = 0.02  # m
    radius: float = 0.0025  # m
    tilt: float = np.radians(30)  # rad
    peak_speed: float = 0.4  # speed on the vessel axis, m/s
    length: float = 0.016  # m

    @property
    def direction(self) -> np.ndarray:
        # Unit vector of the flow; z points down, so moving towards the probe has a negative z
        return np.array([np.cos(self.tilt), 0.0, -np.sin(self.tilt)])

    def coordinates(self, x: np.ndarray, z: np.ndarray):
        """Distance along the axis and signed distance from it."""
        dz = z - self.center_depth
        # Rotate the position by the tilt into the vessel's own axes
        along = x * np.cos(self.tilt) - dz * np.sin(self.tilt)
        across = x * np.sin(self.tilt) + dz * np.cos(self.tilt)
        return along, across

    def speed(self, across: np.ndarray) -> np.ndarray:
        # Parabolic profile: fastest on the axis, zero at the wall and outside
        return self.peak_speed * np.clip(1 - (across / self.radius) ** 2, 0, None)

    def axial_velocity(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """True velocity towards the probe, zero outside the lumen."""
        # Only the part of the motion along the beam causes a Doppler shift
        return self.speed(self.coordinates(x, z)[1]) * np.sin(self.tilt)


def ensemble(
    vessel: Vessel,
    elements: np.ndarray,
    points: np.ndarray,
    fs: float,
    f0: float,
    prf: float,
    n_pulses: int,
    n_blood: int = 600,
    n_tissue: int = 2500,
    blood_level: float = 0.1,
    noise_rms: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Beamformed IQ of shape ``points.shape[:-1] + (n_pulses,)``.

    Still tissue surrounds the lumen; blood scatterers advance by
    ``speed / prf`` between pulses and re-enter at the upstream end.
    ``noise_rms`` is white noise added to the channel data, relative to its rms.
    """
    rng = np.random.default_rng(seed)
    # Tissue: scatterers in a 14 mm x 14 mm area, without those inside the vessel
    x = rng.uniform(-0.007, 0.007, n_tissue)
    z = rng.uniform(vessel.center_depth - 0.007, vessel.center_depth + 0.007, n_tissue)
    keep = np.abs(vessel.coordinates(x, z)[1]) > vessel.radius
    tissue = np.column_stack([x, np.zeros_like(x), z])[keep]
    tissue_amp = rng.standard_normal(n_tissue)[keep]

    # Blood: weaker scatterers spread evenly over the lumen, positions in vessel axes
    along = rng.uniform(-vessel.length / 2, vessel.length / 2, n_blood)
    across = rng.uniform(-vessel.radius, vessel.radius, n_blood)
    blood_amp = blood_level * rng.standard_normal(n_blood)
    speed = vessel.speed(across)  # each scatterer keeps its distance from the axis and its speed
    normal = np.array([np.sin(vessel.tilt), 0.0, np.cos(vessel.tilt)])  # across the vessel
    origin = np.array([0.0, 0.0, vessel.center_depth])  # vessel centre, m

    n = n_samples_for(vessel.center_depth + 0.008, fs)
    static = channel_data(elements, tissue, tissue_amp, fs, n, f0)  # tissue is still: simulate once
    out = []
    for k in range(n_pulses):
        # Position along the vessel at pulse k; blood that leaves at one end re-enters at the other
        s = (along + speed * k / prf + vessel.length / 2) % vessel.length - vessel.length / 2
        # Back from vessel axes to x, y, z
        blood = origin + s[:, None] * vessel.direction + across[:, None] * normal
        rf = static + channel_data(elements, blood, blood_amp, fs, n, f0)
        if noise_rms > 0:
            # Fresh noise for every pulse, scaled to the rms of the tissue echoes
            rf = rf + rng.standard_normal(rf.shape) * noise_rms * np.sqrt(np.mean(static**2))
        out.append(das(rf, elements, points, fs))
    return np.stack(out, axis=-1)  # the pulse index is the last axis
