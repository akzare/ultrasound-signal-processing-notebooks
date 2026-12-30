"""Slow-time processing. The last axis of every IQ array is the pulse index.

Sign convention: flow towards the probe gives a positive frequency and velocity.
"""

from __future__ import annotations

import numpy as np

from .acoustics import C_TISSUE


def doppler_shift(v: float, f0: float, angle: float = 0.0, c: float = C_TISSUE) -> float:
    """Frequency shift for speed ``v`` at beam-flow angle ``angle`` (rad)."""
    return 2.0 * v * f0 * np.cos(angle) / c


def velocity(fd: np.ndarray | float, f0: float, angle: float = 0.0, c: float = C_TISSUE):
    if abs(np.cos(angle)) < 1e-3:
        raise ValueError("velocity cannot be recovered at 90 degrees")
    return np.asarray(fd) * c / (2.0 * f0 * np.cos(angle))


def nyquist_velocity(prf: float, f0: float, angle: float = 0.0, c: float = C_TISSUE) -> float:
    """Largest speed measured without aliasing."""
    return float(velocity(prf / 2.0, f0, angle, c))


def lag_one(iq: np.ndarray) -> np.ndarray:
    """Lag-1 autocorrelation along slow time (the Kasai estimator)."""
    iq = np.asarray(iq)
    return np.sum(iq[..., 1:] * np.conj(iq[..., :-1]), axis=-1)


def mean_frequency(iq: np.ndarray, prf: float) -> np.ndarray:
    return np.angle(lag_one(iq)) * prf / (2.0 * np.pi)


def power(iq: np.ndarray) -> np.ndarray:
    """Power Doppler: mean squared magnitude over the ensemble."""
    return np.mean(np.abs(iq) ** 2, axis=-1)


def wall_filter(iq: np.ndarray, order: int = 1) -> np.ndarray:
    """Remove slow tissue signal by subtracting a polynomial fit along slow time.

    ``order=0`` removes only the mean (perfectly still tissue).
    """
    n = iq.shape[-1]
    if not 0 <= order < n - 1:
        raise ValueError("order must be at least 0 and below the ensemble length - 1")
    q, _ = np.linalg.qr(np.vander(np.linspace(-1, 1, n), order + 1))
    return iq - (iq @ q) @ q.T


def spectrogram(iq: np.ndarray, prf: float, window: int = 64, hop: int = 16, n_fft: int = 256):
    """Short-time power spectrum. Returns ``times, frequencies, power[freq, time]``."""
    iq = np.asarray(iq)
    if iq.ndim != 1 or iq.size < window:
        raise ValueError("need a 1-D signal at least one window long")
    starts = np.arange(0, iq.size - window + 1, hop)
    frames = np.stack([iq[s : s + window] for s in starts]) * np.hanning(window)
    spectrum = np.fft.fftshift(np.fft.fft(frames, n_fft, axis=1), axes=1)
    f = np.fft.fftshift(np.fft.fftfreq(n_fft, 1.0 / prf))
    return (starts + window / 2.0) / prf, f, np.abs(spectrum.T) ** 2


def color_overlay(v: np.ndarray, mask: np.ndarray, v_max: float) -> np.ndarray:
    """RGBA layer: red towards, blue away, fully transparent outside ``mask``."""
    rgba = np.zeros((*v.shape, 4))
    level = np.clip(np.abs(v) / v_max, 0, 1)
    rgba[..., 0] = np.where(v >= 0, 0.35 + 0.65 * level, 0.0)
    rgba[..., 2] = np.where(v < 0, 0.35 + 0.65 * level, 0.0)
    rgba[..., 3] = np.where(mask, 0.85, 0.0)
    return rgba
