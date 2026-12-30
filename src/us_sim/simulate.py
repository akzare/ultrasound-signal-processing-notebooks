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
    scatterers = np.atleast_2d(np.asarray(scatterers, dtype=float))
    amplitudes = np.broadcast_to(np.asarray(amplitudes, dtype=float), len(scatterers))
    sigma = pulse_sigma(f0, fractional_bandwidth)
    half = int(np.ceil(4.0 * sigma * fs))
    offsets = np.arange(-half, half + 1)
    t_tx = plane_wave_delay(scatterers, angle, c)
    alpha = attenuation_np_per_m(alpha_db_mhz_cm, f0)
    rf = np.zeros((len(elements), n_samples))
    for m, element in enumerate(elements):
        delta = scatterers - element
        r = np.linalg.norm(delta, axis=1)
        tau = t_tx + r / c
        gain = amplitudes * np.exp(-alpha * (c * tau)) / np.maximum(r, 1e-3) * 1e-2
        if element_width > 0:
            sin_t = delta[:, 0] / r
            cos_t = delta[:, 2] / r
            gain = gain * np.sinc(element_width * sin_t * f0 / c) * cos_t
        index = np.floor(tau * fs).astype(int)[:, None] + offsets
        dt = index / fs - tau[:, None]
        echo = gain[:, None] * np.exp(-0.5 * (dt / sigma) ** 2) * np.cos(2 * np.pi * f0 * dt)
        inside = (index >= 0) & (index < n_samples)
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
    x = rng.uniform(*x_range, n_scatterers)
    z = rng.uniform(*z_range, n_scatterers)
    a = rng.standard_normal(n_scatterers)
    keep = (x - cyst_center[0]) ** 2 + (z - cyst_center[1]) ** 2 > cyst_radius**2
    positions = np.column_stack([x, np.zeros(n_scatterers), z])
    return positions[keep], a[keep]
