"""Slow-time processing. The last axis of every IQ array is the pulse index.

Sign convention: flow towards the probe gives a positive frequency and velocity.
"""

from __future__ import annotations

import numpy as np

from .acoustics import C_TISSUE


def doppler_shift(v: float, f0: float, angle: float = 0.0, c: float = C_TISSUE) -> float:
    """Frequency shift for speed ``v`` at beam-flow angle ``angle`` (rad)."""
    # Factor 2: the motion changes both the way down and the way back
    return 2.0 * v * f0 * np.cos(angle) / c


def velocity(fd: np.ndarray | float, f0: float, angle: float = 0.0, c: float = C_TISSUE):
    # At 90 degrees the flow has no component along the beam
    if abs(np.cos(angle)) < 1e-3:
        raise ValueError("velocity cannot be recovered at 90 degrees")
    # The inverse of doppler_shift
    return np.asarray(fd) * c / (2.0 * f0 * np.cos(angle))


def nyquist_velocity(prf: float, f0: float, angle: float = 0.0, c: float = C_TISSUE) -> float:
    """Largest speed measured without aliasing."""
    # Pulses at rate prf can show frequencies up to half that rate
    return float(velocity(prf / 2.0, f0, angle, c))


def lag_one(iq: np.ndarray) -> np.ndarray:
    """Lag-1 autocorrelation along slow time (the Kasai estimator)."""
    iq = np.asarray(iq)
    # Each product holds the phase step from one pulse to the next
    return np.sum(iq[..., 1:] * np.conj(iq[..., :-1]), axis=-1)


def mean_frequency(iq: np.ndarray, prf: float) -> np.ndarray:
    # Phase step per pulse interval (rad) to frequency (Hz)
    return np.angle(lag_one(iq)) * prf / (2.0 * np.pi)


def power(iq: np.ndarray) -> np.ndarray:
    """Power Doppler: mean squared magnitude over the ensemble."""
    return np.mean(np.abs(iq) ** 2, axis=-1)


def wall_filter(iq: np.ndarray, order: int = 1) -> np.ndarray:
    """Remove slow tissue signal by subtracting a polynomial fit along slow time.

    ``order=0`` removes only the mean (perfectly still tissue).
    """
    n = iq.shape[-1]  # pulses per ensemble
    if not 0 <= order < n - 1:
        raise ValueError("order must be at least 0 and below the ensemble length - 1")
    # Orthonormal polynomials over slow time: constant, slope, and so on
    q, _ = np.linalg.qr(np.vander(np.linspace(-1, 1, n), order + 1))
    # Subtract the part of the signal that follows these slow trends
    return iq - (iq @ q) @ q.T


def spectrogram(iq: np.ndarray, prf: float, window: int = 64, hop: int = 16, n_fft: int = 256):
    """Short-time power spectrum. Returns ``times, frequencies, power[freq, time]``."""
    iq = np.asarray(iq)
    if iq.ndim != 1 or iq.size < window:
        raise ValueError("need a 1-D signal at least one window long")
    starts = np.arange(0, iq.size - window + 1, hop)  # first pulse of every window
    # Overlapping windows; the Hann taper lowers spectral leakage
    frames = np.stack([iq[s : s + window] for s in starts]) * np.hanning(window)
    # One spectrum per window, with zero frequency in the middle
    spectrum = np.fft.fftshift(np.fft.fft(frames, n_fft, axis=1), axes=1)
    f = np.fft.fftshift(np.fft.fftfreq(n_fft, 1.0 / prf))  # frequency axis, Hz
    # The time of a window is its centre, in s
    return (starts + window / 2.0) / prf, f, np.abs(spectrum.T) ** 2


def color_overlay(v: np.ndarray, mask: np.ndarray, v_max: float) -> np.ndarray:
    """RGBA layer: red towards, blue away, fully transparent outside ``mask``."""
    rgba = np.zeros((*v.shape, 4))  # red, green, blue, opacity
    level = np.clip(np.abs(v) / v_max, 0, 1)  # colour strength, full at v_max
    rgba[..., 0] = np.where(v >= 0, 0.35 + 0.65 * level, 0.0)  # red: towards the probe
    rgba[..., 2] = np.where(v < 0, 0.35 + 0.65 * level, 0.0)  # blue: away from the probe
    rgba[..., 3] = np.where(mask, 0.85, 0.0)  # show the B-mode image where there is no flow
    return rgba
