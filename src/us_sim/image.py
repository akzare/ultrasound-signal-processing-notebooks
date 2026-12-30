"""Display compression and image-quality measures."""

from __future__ import annotations

import numpy as np


def log_compress(envelope: np.ndarray, dynamic_range_db: float = 60.0, reference: float | None = None):
    """``20 log10(env / reference)`` clipped to ``[-dynamic_range_db, 0]``."""
    envelope = np.abs(envelope)
    reference = envelope.max() if reference is None else reference
    if reference <= 0:
        return np.full(envelope.shape, -dynamic_range_db, dtype=float)
    floor = 10.0 ** (-dynamic_range_db / 20.0)
    return np.clip(20.0 * np.log10(np.maximum(envelope / reference, floor)), -dynamic_range_db, 0.0)


def width_at(profile: np.ndarray, axis: np.ndarray, level_db: float = -6.0) -> float:
    """Width of the main lobe of an envelope profile at ``level_db``, interpolated."""
    profile = np.abs(np.asarray(profile, dtype=float))
    peak = int(np.argmax(profile))
    level = profile[peak] * 10.0 ** (level_db / 20.0)
    edges = []
    for step in (-1, 1):
        i = peak
        while 0 <= i + step < profile.size and profile[i + step] >= level:
            i += step
        j = i + step
        if not 0 <= j < profile.size:
            raise ValueError("main lobe runs off the profile")
        frac = (profile[i] - level) / (profile[i] - profile[j])
        edges.append(axis[i] + frac * (axis[j] - axis[i]))
    return float(abs(edges[1] - edges[0]))


def gcnr(inside: np.ndarray, outside: np.ndarray, bins: int = 100) -> float:
    """Generalised contrast-to-noise ratio: 1 minus the histogram overlap (0 to 1)."""
    lo = min(np.min(inside), np.min(outside))
    hi = max(np.max(inside), np.max(outside))
    a, _ = np.histogram(inside, bins=bins, range=(lo, hi))
    b, _ = np.histogram(outside, bins=bins, range=(lo, hi))
    return float(1.0 - np.minimum(a / a.sum(), b / b.sum()).sum())


def contrast_db(inside: np.ndarray, outside: np.ndarray) -> float:
    """Mean envelope level inside a region relative to outside, in dB."""
    return float(20.0 * np.log10(np.mean(np.abs(inside)) / np.mean(np.abs(outside))))
