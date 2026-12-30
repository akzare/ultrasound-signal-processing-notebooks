"""Delay-and-sum with dynamic receive focusing for plane-wave data."""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert

from .acoustics import C_TISSUE
from .probe import plane_wave_delay


def pixel_grid(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Pixel positions ``(len(z), len(x), 3)`` in the imaging plane."""
    xx, zz = np.meshgrid(x, z, indexing="xy")
    return np.stack([xx, np.zeros_like(xx), zz], axis=-1)


def das(
    rf: np.ndarray,
    elements: np.ndarray,
    points: np.ndarray,
    fs: float,
    angle: float = 0.0,
    f_number: float | None = 1.0,
    window: str = "hann",
    c: float = C_TISSUE,
) -> np.ndarray:
    """Complex beamformed values at ``points[..., 3]``.

    The analytic signal is interpolated at each element's round-trip delay and
    summed, so ``abs()`` of the result is the envelope. ``f_number`` limits the
    receive aperture to ``depth / f_number`` wide; ``None`` uses every element.
    The sum is divided by the total apodisation weight.
    """
    if window not in ("hann", "rect"):
        raise ValueError("window must be 'hann' or 'rect'")
    shape = points.shape[:-1]
    p = points.reshape(-1, 3)
    iq = hilbert(rf, axis=-1)
    t = np.arange(rf.shape[-1])
    t_tx = plane_wave_delay(p, angle, c)
    total = np.zeros(len(p), dtype=complex)
    weight = np.zeros(len(p))
    half_width = np.inf if f_number is None else p[:, 2] / (2.0 * f_number)
    widest = np.max(np.abs(elements[:, :2])) + 1e-9
    for m, element in enumerate(elements):
        r = np.linalg.norm(p - element, axis=1)
        lateral = np.hypot(p[:, 0] - element[0], p[:, 1] - element[1])
        u = lateral / np.maximum(half_width, 1e-9) if f_number is not None else (
            np.hypot(element[0], element[1]) / widest * np.ones(len(p))
        )
        inside = u < 1.0
        w = np.where(inside, np.cos(0.5 * np.pi * u) ** 2 if window == "hann" else 1.0, 0.0)
        sample = (t_tx + r / c) * fs
        value = np.interp(sample, t, iq[m].real, left=0, right=0) + 1j * np.interp(
            sample, t, iq[m].imag, left=0, right=0
        )
        total += w * value
        weight += w
    return (total / np.maximum(weight, 1e-12)).reshape(shape)


def compound(rf_by_angle, elements, points, fs, angles, **kwargs) -> np.ndarray:
    """Coherent mean of the beamformed data over plane-wave angles."""
    if len(rf_by_angle) != len(angles):
        raise ValueError("need one data set per angle")
    return sum(
        das(rf, elements, points, fs, angle=a, **kwargs) for rf, a in zip(rf_by_angle, angles)
    ) / len(angles)
