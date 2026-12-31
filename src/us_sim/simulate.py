"""Channel data from point scatterers insonified by a plane wave.

A linear model: single scattering, spherical spreading on receive, attenuation
evaluated at the centre frequency, optional element directivity. No multiple
scattering, refraction, non-linearity or element impulse response.
"""

from __future__ import annotations

import numpy as np

from .acoustics import C_TISSUE, attenuation_np_per_m, pulse_sigma
from .probe import plane_wave_delay


def n_samples_for(max_depth: float, fs: float, c: float = C_TISSUE) -> int:
    """Samples covering echoes to ``max_depth``, with margin for oblique paths."""
    # 2.6 instead of 2 times the depth leaves room for oblique paths, 64 samples for the pulse
    return int(np.ceil(2.6 * max_depth / c * fs)) + 64


def channel_data(
    elements: np.ndarray,
    scatterers: np.ndarray,
    amplitudes: np.ndarray,
    fs: float,
    n_samples: int,
    f0: float,
    fractional_bandwidth: float = 0.6,
    angle: float = 0.0,
    alpha_db_mhz_cm: float = 0.0,
    element_width: float = 0.0,
    c: float = C_TISSUE,
) -> np.ndarray:
    """RF traces ``(n_elements, n_samples)``; sample ``k`` is at ``k / fs`` seconds."""
    # Accept a single position and a single amplitude as well as arrays
    scatterers = np.atleast_2d(np.asarray(scatterers, dtype=float))
    amplitudes = np.broadcast_to(np.asarray(amplitudes, dtype=float), len(scatterers))
    sigma = pulse_sigma(f0, fractional_bandwidth)  # pulse length, s
    half = int(np.ceil(4.0 * sigma * fs))  # the pulse is negligible beyond 4 sigma
    offsets = np.arange(-half, half + 1)  # samples covered by one echo
    t_tx = plane_wave_delay(scatterers, angle, c)  # wave reaches each scatterer, s
    # Way down for the loss, m: a steered wave crosses z / cos(angle) of tissue to reach depth z.
    # c * t_tx is not that path, because time zero is when the wave passes the array centre.
    down = scatterers[:, 2] / np.cos(angle)
    alpha = attenuation_np_per_m(alpha_db_mhz_cm, f0)  # loss at the centre frequency, Np/m
    rf = np.zeros((len(elements), n_samples))
    for m, element in enumerate(elements):
        delta = scatterers - element  # from the element to each scatterer, m
        r = np.linalg.norm(delta, axis=1)  # way back, m
        tau = t_tx + r / c  # arrival time: way down plus way back, s
        # Attenuation on the way down and back, and 1/r spreading on the way back (equal to 1
        # at 1 cm; distances below 1 mm are treated as 1 mm)
        gain = amplitudes * np.exp(-alpha * (down + r)) / np.maximum(r, 1e-3) * 1e-2
        if element_width > 0:
            # A wide element is less sensitive to echoes from the side
            sin_t = delta[:, 0] / r  # sine of the arrival angle
            cos_t = delta[:, 2] / r  # cosine of the arrival angle
            gain = gain * np.sinc(element_width * sin_t * f0 / c) * cos_t
        # Sample numbers around each arrival, one row per scatterer
        index = np.floor(tau * fs).astype(int)[:, None] + offsets
        dt = index / fs - tau[:, None]  # time from the pulse centre, s
        echo = gain[:, None] * np.exp(-0.5 * (dt / sigma) ** 2) * np.cos(2 * np.pi * f0 * dt)
        inside = (index >= 0) & (index < n_samples)  # ignore samples outside the record
        # Add up all echoes; bincount also handles samples that several echoes share
        rf[m] = np.bincount(index[inside], weights=echo[inside], minlength=n_samples)
    return rf


def cyst_phantom(
    n_scatterers: int,
    x_range: tuple[float, float],
    z_range: tuple[float, float],
    cyst_center: tuple[float, float],
    cyst_radius: float,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Random speckle-forming scatterers with a circular anechoic hole."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(*x_range, n_scatterers)  # lateral position, m
    z = rng.uniform(*z_range, n_scatterers)  # depth, m
    a = rng.standard_normal(n_scatterers)  # random echo strength
    # Keep only the scatterers outside the cyst
    keep = (x - cyst_center[0]) ** 2 + (z - cyst_center[1]) ** 2 > cyst_radius**2
    positions = np.column_stack([x, np.zeros(n_scatterers), z])  # all in the image plane, y = 0
    return positions[keep], a[keep]
