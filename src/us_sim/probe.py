"""Array geometry and plane-wave timing."""

from __future__ import annotations

import numpy as np

from .acoustics import C_TISSUE


def linear_array(n_elements: int, pitch: float) -> np.ndarray:
    """Element centres ``(n, 3)`` on the x axis, centred on the origin."""
    # Element numbers centred on zero, times the pitch (m)
    x = (np.arange(n_elements) - (n_elements - 1) / 2.0) * pitch
    return np.column_stack([x, np.zeros(n_elements), np.zeros(n_elements)])


def matrix_array(n_side: int, pitch: float) -> np.ndarray:
    """A square 2-D array in the x-y plane, ``(n_side**2, 3)``."""
    u = (np.arange(n_side) - (n_side - 1) / 2.0) * pitch  # positions along one side, m
    # Every combination of the two positions
    x, y = np.meshgrid(u, u, indexing="xy")
    return np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])


def plane_wave_delay(points: np.ndarray, angle: float, c: float = C_TISSUE) -> np.ndarray:
    """Time for a plane wave steered by ``angle`` (rad) to reach each point.

    Time zero is the instant the wavefront passes the origin, so points left of
    the origin can be reached "early" when steering to the right.
    """
    points = np.atleast_2d(points)
    # Distance of the point along the direction of travel, divided by the speed
    return (points[:, 0] * np.sin(angle) + points[:, 2] * np.cos(angle)) / c


def focusing_delays(elements: np.ndarray, focus: np.ndarray, c: float = C_TISSUE) -> np.ndarray:
    """Extra travel time from the focus to each element, relative to the nearest one."""
    r = np.linalg.norm(elements - np.asarray(focus, dtype=float), axis=1)  # focus to element, m
    # The nearest element receives first; the others receive later by their extra path
    return (r - r.min()) / c
