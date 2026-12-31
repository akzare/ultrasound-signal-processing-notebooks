"""A fast synthetic B-mode lesion set for the detection exercise.

Speckle is complex Gaussian noise smoothed by a Gaussian point-spread function,
an approximation far cheaper than channel-data simulation. Every label is
determined by what is drawn in the image. Nothing here is clinical.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def make_image(rng: np.random.Generator, size: int = 64, lesion: bool = True):
    """Return ``(image in [0, 1], mask)`` for one frame."""
    yy, xx = np.mgrid[:size, :size]  # pixel rows (depth) and columns (lateral)
    mask = np.zeros((size, size), dtype=bool)  # True inside the lesion
    reflectivity = np.ones((size, size))  # echo amplitude relative to the background
    if lesion:
        cx, cy = rng.uniform(0.25, 0.75, 2) * size  # centre, pixels
        a, b = rng.uniform(0.09, 0.2, 2) * size  # half axes, pixels
        theta = rng.uniform(0, np.pi)  # orientation, rad
        # Pixel positions in the axes of the ellipse
        u = (xx - cx) * np.cos(theta) + (yy - cy) * np.sin(theta)
        v = -(xx - cx) * np.sin(theta) + (yy - cy) * np.cos(theta)
        phi = np.arctan2(v / b, u / a)  # direction seen from the centre
        # Vary the outline by up to 20 %, with 3 to 6 bumps, so the shape is not a perfect ellipse
        wobble = 1 + rng.uniform(0, 0.2) * np.sin(rng.integers(3, 7) * phi + rng.uniform(0, 6.3))
        mask = (u / a) ** 2 + (v / b) ** 2 <= wobble**2
        gain_db = rng.uniform(5, 12) * rng.choice([-1.0, -1.0, 1.0])  # mostly darker
        reflectivity[mask] = 10 ** (gain_db / 20)
    # Complex noise is unresolved scattering; blurring it with the pulse shape gives speckle
    field = rng.standard_normal((size, size)) + 1j * rng.standard_normal((size, size))
    field *= reflectivity
    psf = (0.8, 1.4)  # axial, lateral blur in pixels
    envelope = np.abs(
        gaussian_filter(field.real, psf) + 1j * gaussian_filter(field.imag, psf)
    )
    depth_gain = np.exp(-rng.uniform(0, 0.6) * yy / size)  # imperfect gain compensation
    envelope *= depth_gain
    # Log compression: the brightest 1 % is 0 dB, and 40 dB map to the range 0 to 1
    db = 20 * np.log10(envelope / np.percentile(envelope, 99) + 1e-6)
    return np.clip(db / 40 + 1, 0, 1).astype(np.float32), mask


def make_dataset(n: int, seed: int, size: int = 64, lesion_fraction: float = 0.5):
    """``images (n, size, size)``, ``masks``, ``labels`` (1 if a lesion is present)."""
    rng = np.random.default_rng(seed)
    # Fix the number of lesion images exactly, then mix the order
    labels = (np.arange(n) < round(n * lesion_fraction)).astype(np.int64)
    rng.shuffle(labels)
    pairs = [make_image(rng, size, bool(v)) for v in labels]
    # Collect the images and the masks into one array each
    return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs]), labels


def classical_probability(images: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """Baseline: smoothed deviation from each depth row's median brightness."""
    smooth = gaussian_filter(images, (0, sigma, sigma))  # average out speckle, image by image
    background = np.median(smooth, axis=2, keepdims=True)  # brightness of each depth row
    return np.abs(smooth - background)  # darker and brighter lesions both count


def dice(pred: np.ndarray, truth: np.ndarray) -> float:
    """Mean Dice over the images that contain a lesion."""
    # Dice is twice the shared area divided by the sum of both areas: 1 is a perfect match
    scores = [
        2.0 * np.logical_and(p, t).sum() / (p.sum() + t.sum())
        for p, t in zip(pred, truth)
        if t.any()
    ]
    if not scores:
        raise ValueError("no image with a lesion")
    return float(np.mean(scores))
