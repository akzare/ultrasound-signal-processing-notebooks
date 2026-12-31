"""Display compression and image-quality measures."""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp


def log_compress(envelope: np.ndarray, dynamic_range_db: float = 60.0, reference: float | None = None):
    """``20 log10(env / reference)`` clipped to ``[-dynamic_range_db, 0]``."""
    envelope = np.abs(envelope)  # complex beamformed data works too
    # The brightest pixel is 0 dB unless the caller gives another reference
    reference = envelope.max() if reference is None else reference
    if reference <= 0:  # an empty image has no logarithm: show it as black
        return np.full(envelope.shape, -dynamic_range_db, dtype=float)
    # Smallest amplitude ratio to show; it also keeps log10 away from zero
    floor = 10.0 ** (-dynamic_range_db / 20.0)
    # Amplitude ratio to dB, limited to the display range
    return np.clip(20.0 * np.log10(np.maximum(envelope / reference, floor)), -dynamic_range_db, 0.0)


def width_at(profile: np.ndarray, axis: np.ndarray, level_db: float = -6.0) -> float:
    """Width of the main lobe of an envelope profile at ``level_db``, interpolated."""
    profile = np.abs(np.asarray(profile, dtype=float))
    peak = int(np.argmax(profile))  # index of the brightest sample
    # Amplitude at the requested level: half of the peak at -6 dB
    level = profile[peak] * 10.0 ** (level_db / 20.0)
    edges = []
    for step in (-1, 1):  # walk to the left edge, then to the right edge
        i = peak
        # Move on while the next sample is still above the level
        while 0 <= i + step < profile.size and profile[i + step] >= level:
            i += step
        j = i + step  # first sample below the level
        if not 0 <= j < profile.size:
            raise ValueError("main lobe runs off the profile")
        # Where the straight line between samples i and j crosses the level (0 to 1)
        frac = (profile[i] - level) / (profile[i] - profile[j])
        edges.append(axis[i] + frac * (axis[j] - axis[i]))
    return float(abs(edges[1] - edges[0]))  # same unit as axis


def cyst_regions(x, z, center, radius, inner=0.8, ring=(1.2, 1.8)) -> tuple[np.ndarray, np.ndarray]:
    """Pixel masks ``(len(z), len(x))`` of a round cyst and of the background ring around it.

    ``x``, ``z``, ``center`` (lateral, depth) and ``radius`` are in metres. ``inner`` and
    ``ring`` are multiples of the radius. The gap between them leaves out the cyst edge, where
    blurring mixes the two regions.
    """
    xx, zz = np.meshgrid(x, z)  # one row per depth, one column per lateral position
    distance = np.hypot(xx - center[0], zz - center[1])  # of every pixel from the cyst centre, m
    return distance < inner * radius, (distance > ring[0] * radius) & (distance < ring[1] * radius)


def _share_below(region: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Share of the region's pixels that lie below each value; equal pixels count half."""
    ordered = np.sort(region)
    below = np.searchsorted(ordered, values, side="left")  # number of darker pixels
    up_to = np.searchsorted(ordered, values, side="right")  # darker or equal pixels
    # The mean of the two counts makes equal pixels count half
    return (below + up_to) / (2.0 * ordered.size)


def gcnr(inside: np.ndarray, outside: np.ndarray, bins: int = 30) -> float:
    """Generalised contrast-to-noise ratio: 1 minus the histogram overlap (0 to 1).

    The histograms count pixel ranks, not pixel values. Only the order of the pixels
    matters, so gain, log compression and gamma do not change the score; clipping can.
    Regions with few speckle cells score too high, see ``docs/VALIDATION.md``.
    """
    inside, outside = np.ravel(inside), np.ravel(outside)
    pixels = np.concatenate([inside, outside])  # inside pixels first, then outside pixels
    if np.isnan(pixels).any():
        raise ValueError("the regions contain NaN, which has no rank")
    # Rank of every pixel among both regions, from 0 (darkest) to 1 (brightest). Both regions
    # count equally whatever their size, so two separate regions always score 1.
    rank = (_share_below(inside, pixels) + _share_below(outside, pixels)) / 2.0
    # Histogram of each region over rank. Equal steps in rank make equally filled bins.
    a, _ = np.histogram(rank[: inside.size], bins=bins, range=(0.0, 1.0))
    b, _ = np.histogram(rank[inside.size :], bins=bins, range=(0.0, 1.0))
    # Turn counts into shares of the region, sum the smaller share of every bin (the overlap)
    return float(1.0 - np.minimum(a / a.sum(), b / b.sum()).sum())


def ks_distance(inside: np.ndarray, outside: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance: separability by one brightness threshold, without bins (0 to 1).

    It is the largest difference between the shares of the two regions that lie below a
    common threshold. It equals the exact gCNR if one threshold separates the regions best,
    as for speckle of two brightness levels. Otherwise it is lower.
    """
    # Only the distance is used; "asymp" avoids the slow exact p-value
    return float(ks_2samp(np.ravel(inside), np.ravel(outside), method="asymp").statistic)


def contrast_db(inside: np.ndarray, outside: np.ndarray) -> float:
    """Mean envelope level inside a region relative to outside, in dB."""
    # Ratio of the mean amplitudes in dB; negative if the inside is darker
    return float(20.0 * np.log10(np.mean(np.abs(inside)) / np.mean(np.abs(outside))))
