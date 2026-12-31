"""Delay-and-sum with dynamic receive focusing for plane-wave data.

Three options are off by default: the Tukey window, sampling the signals more finely before the
interpolation (``upsample``), and a receive filter (``band``).
"""

from __future__ import annotations

import numpy as np
from scipy.fft import next_fast_len
from scipy.signal import hilbert

from .acoustics import C_TISSUE
from .probe import plane_wave_delay


def pixel_grid(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Pixel positions ``(len(z), len(x), 3)`` in the imaging plane."""
    xx, zz = np.meshgrid(x, z, indexing="xy")  # one row per depth, one column per lateral position
    return np.stack([xx, np.zeros_like(xx), zz], axis=-1)  # the imaging plane is y = 0


def receive_weight(u: np.ndarray, window: str) -> np.ndarray:
    """Weight of an element at place ``u`` of the aperture: 0 at the centre, 1 at the edge.

    ``"rect"`` gives every element the same weight, and ``"hann"`` tapers from the centre on.
    ``"tukey25"`` is flat and tapers only the outer quarter of each half (Tukey window, 25 %).
    """
    if window == "rect":
        w = np.ones_like(u)
    elif window == "hann":
        w = np.cos(0.5 * np.pi * u) ** 2
    elif window == "tukey25":
        # The taper starts at u = 0.75 and is a quarter period of a cosine long
        w = np.cos(0.5 * np.pi * np.clip((u - 0.75) / 0.25, 0.0, 1.0)) ** 2
    else:
        raise ValueError("window must be 'hann', 'rect' or 'tukey25'")
    return np.where(u < 1.0, w, 0.0)  # elements outside the aperture do not count


def band_gain(f: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """Amplitude gain of the receive filter at frequency ``f`` (Hz), without any delay.

    It is 1 between the two edges of ``band`` (Hz). Outside, it falls as a squared cosine to 0
    within one fifth of the bandwidth.
    """
    low, high = band
    outside = np.maximum(low - np.abs(f), np.abs(f) - high)  # distance from the band, Hz
    skirt = 0.2 * (high - low)  # width of the slope on each side, Hz
    return np.cos(0.5 * np.pi * np.clip(outside / skirt, 0.0, 1.0)) ** 2


def analytic_signal(
    rf: np.ndarray, fs: float, upsample: int = 1, band: tuple[float, float] | None = None
) -> np.ndarray:
    """Complex analytic signal along the last axis, filtered and sampled more finely on request.

    With ``band`` (Hz) the signal passes the receive filter of ``band_gain``. ``upsample`` puts
    that many samples in place of one, exactly for a signal below half the sampling rate.
    """
    if upsample == 1 and band is None:
        return hilbert(rf, axis=-1)
    n = rf.shape[-1]
    zeros = 64  # behind the record: they keep ringing from wrapping around to the start
    if band is not None:
        zeros += int(np.ceil(20.0 * fs / (band[1] - band[0])))  # a filter rings for longer
    n_fft = 2 * next_fast_len((n + zeros + 1) // 2)  # even, and quick to transform
    spectrum = np.fft.rfft(rf, n_fft, axis=-1)  # frequencies from 0 to fs / 2
    # The analytic signal has no negative frequencies and twice the positive ones
    spectrum[..., 1:-1] *= 2.0
    if band is not None:
        spectrum *= band_gain(np.fft.rfftfreq(n_fft, 1.0 / fs), band)
    # A longer spectrum, filled up with zeros, gives more samples over the same time
    fine = np.fft.ifft(spectrum, n_fft * upsample, axis=-1) * upsample
    return fine[..., : n * upsample]


def das(
    rf: np.ndarray,
    elements: np.ndarray,
    points: np.ndarray,
    fs: float,
    angle: float = 0.0,
    f_number: float | None = 1.0,
    window: str = "hann",
    c: float = C_TISSUE,
    upsample: int = 1,
    band: tuple[float, float] | None = None,
    normalise: bool = True,
) -> np.ndarray:
    """Complex beamformed values at ``points[..., 3]``.

    The analytic signal is interpolated at each element's round-trip delay and
    summed, so ``abs()`` of the result is the envelope. ``f_number`` limits the
    receive aperture to ``depth / f_number`` wide; ``None`` uses every element.
    The sum is divided by the total apodisation weight unless ``normalise`` is False.
    ``window`` is a window of ``receive_weight``; ``upsample`` and ``band`` are options of
    ``analytic_signal``.
    """
    shape = points.shape[:-1]  # image shape, restored at the end
    p = points.reshape(-1, 3)  # one row per pixel
    iq = analytic_signal(rf, fs, upsample, band)  # complex analytic signal
    t = np.arange(iq.shape[-1])  # sample numbers, after the upsampling
    t_tx = plane_wave_delay(p, angle, c)  # wave reaches each pixel, s
    total = np.zeros(len(p), dtype=complex)  # weighted sum over the elements
    weight = np.zeros(len(p))  # sum of the weights
    # Half width of the receive aperture (m): it grows with depth to keep the f-number constant
    half_width = np.inf if f_number is None else p[:, 2] / (2.0 * f_number)
    # Distance of the outermost element from the centre: the aperture if there is no f-number
    widest = np.max(np.hypot(elements[:, 0], elements[:, 1])) + 1e-9
    for m, element in enumerate(elements):
        lateral = np.hypot(p[:, 0] - element[0], p[:, 1] - element[1])  # sideways distance, m
        # Place of the element in the aperture: 0 at the centre, 1 at the edge
        u = lateral / np.maximum(half_width, 1e-9) if f_number is not None else (
            np.hypot(element[0], element[1]) / widest * np.ones(len(p))
        )
        w = receive_weight(u, window)  # a taper lowers side lobes
        weight += w
        used = np.flatnonzero(w)  # the pixels that have this element in their aperture
        r = np.linalg.norm(p[used] - element, axis=1)  # way back from them to this element, m
        # Sample number at which each pixel's echo arrives
        sample = (t_tx[used] + r / c) * fs * upsample
        # Interpolate linearly between samples, real and imaginary part separately
        value = np.interp(sample, t, iq[m].real, left=0, right=0) + 1j * np.interp(
            sample, t, iq[m].imag, left=0, right=0
        )
        total[used] += w[used] * value
    if normalise:
        # Divide by the weights, so the level does not depend on the number of active elements
        total = total / np.maximum(weight, 1e-12)
    return total.reshape(shape)


def compound(rf_by_angle, elements, points, fs, angles, **kwargs) -> np.ndarray:
    """Coherent mean of the beamformed data over plane-wave angles."""
    if len(rf_by_angle) != len(angles):
        raise ValueError("need one data set per angle")
    # Average the complex data, not the envelopes: true echoes add in phase, clutter does not
    return sum(
        das(rf, elements, points, fs, angle=a, **kwargs) for rf, a in zip(rf_by_angle, angles)
    ) / len(angles)
