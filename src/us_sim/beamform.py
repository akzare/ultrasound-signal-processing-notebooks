"""Delay-and-sum with dynamic receive focusing for plane-wave data."""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert

from .acoustics import C_TISSUE
from .probe import plane_wave_delay


def pixel_grid(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Pixel positions ``(len(z), len(x), 3)`` in the imaging plane."""
    xx, zz = np.meshgrid(x, z, indexing="xy")  # one row per depth, one column per lateral position
    return np.stack([xx, np.zeros_like(xx), zz], axis=-1)  # the imaging plane is y = 0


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
    shape = points.shape[:-1]  # image shape, restored at the end
    p = points.reshape(-1, 3)  # one row per pixel
    iq = hilbert(rf, axis=-1)  # complex analytic signal
    t = np.arange(rf.shape[-1])  # sample numbers of the record
    t_tx = plane_wave_delay(p, angle, c)  # wave reaches each pixel, s
    total = np.zeros(len(p), dtype=complex)  # weighted sum over the elements
    weight = np.zeros(len(p))  # sum of the weights
    # Half width of the receive aperture (m): it grows with depth to keep the f-number constant
    half_width = np.inf if f_number is None else p[:, 2] / (2.0 * f_number)
    # Distance of the outermost element from the centre: the aperture if there is no f-number
    widest = np.max(np.hypot(elements[:, 0], elements[:, 1])) + 1e-9
    for m, element in enumerate(elements):
        r = np.linalg.norm(p - element, axis=1)  # way back from each pixel to this element, m
        lateral = np.hypot(p[:, 0] - element[0], p[:, 1] - element[1])  # sideways distance, m
        # Place of the element in the aperture: 0 at the centre, 1 at the edge
        u = lateral / np.maximum(half_width, 1e-9) if f_number is not None else (
            np.hypot(element[0], element[1]) / widest * np.ones(len(p))
        )
        inside = u < 1.0
        # The Hann taper lowers side lobes; "rect" gives all elements the same weight
        w = np.where(inside, np.cos(0.5 * np.pi * u) ** 2 if window == "hann" else 1.0, 0.0)
        sample = (t_tx + r / c) * fs  # sample number at which the pixel's echo arrives
        # Interpolate linearly between samples, real and imaginary part separately
        value = np.interp(sample, t, iq[m].real, left=0, right=0) + 1j * np.interp(
            sample, t, iq[m].imag, left=0, right=0
        )
        total += w * value
        weight += w
    # Divide by the weights, so the level does not depend on the number of active elements
    return (total / np.maximum(weight, 1e-12)).reshape(shape)


def compound(rf_by_angle, elements, points, fs, angles, **kwargs) -> np.ndarray:
    """Coherent mean of the beamformed data over plane-wave angles."""
    if len(rf_by_angle) != len(angles):
        raise ValueError("need one data set per angle")
    # Average the complex data, not the envelopes: true echoes add in phase, clutter does not
    return sum(
        das(rf, elements, points, fs, angle=a, **kwargs) for rf, a in zip(rf_by_angle, angles)
    ) / len(angles)
