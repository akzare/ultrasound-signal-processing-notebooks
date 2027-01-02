"""Noise on single channels: what the noise level means and how to measure it.

The noise level of this project is the per-channel signal-to-noise ratio (SNR) in dB: the power of
the speckle signal over the power of the noise, in background speckle at the lesion's depth, after
the common receive filter and before beamforming.

In a simulation the signal and the noise are known separately (``known_snr_db``). Measured data
holds only their sum. ``measure_snr`` estimates the noise power in it with two independent methods,
and what remains of the total power is signal:

* ``neighbour_noise`` compares neighbouring elements. Both record the same echo if the wave comes
  from a slightly different direction for the second one. What still differs is noise.
* ``quiet_band_noise`` measures the noise in a deep part of the record without echoes. Frequencies
  far below the pulse, where no echo is, show how much the noise changes from there to the lesion.

``rf`` arrays have the shape (transmissions, elements, samples). Sample 0 is the moment when the
wave passes the centre of the array, as everywhere in this package.
"""

from __future__ import annotations

import numpy as np

from .acoustics import C_TISSUE
from .beamform import analytic_signal


def receive_band(f0: float) -> tuple[float, float]:
    """Pass band of the common receive filter, Hz. PICMUS filters its own simulations like this."""
    return 0.665 * f0, 1.335 * f0


def quiet_band(f0: float) -> tuple[float, float]:
    """Frequencies far below the pulse, Hz. They hold noise but no echo."""
    return 0.1 * f0, 0.3 * f0


def background_elements(elements: np.ndarray, x_lesion: float, radius: float) -> np.ndarray:
    """Indices of the elements beside a lesion: 2 to 5 radii sideways from its centre.

    Closer elements receive less echo from the lesion's depth, because the lesion is dark.
    """
    distance = np.abs(elements[:, 0] - x_lesion)
    return np.flatnonzero((distance >= 2.0 * radius) & (distance <= 5.0 * radius))


def depth_gate(
    n_samples: int, fs: float, shallow: float, deep: float, c: float = C_TISSUE
) -> np.ndarray:
    """True for samples with echoes from ``shallow`` to ``deep`` (m), straight below an element."""
    depth = np.arange(n_samples) / fs * c / 2.0  # the wave goes there and back
    return (depth >= shallow) & (depth <= deep)


def filtered_power(rf: np.ndarray, fs: float, band: tuple[float, float]) -> np.ndarray:
    """Mean square of the filtered signals over the transmissions, ``(elements, samples)``."""
    total = np.zeros(rf.shape[1:])
    for one in rf:  # one transmission at a time, to save memory
        # The real part of the analytic signal is the filtered signal
        total += analytic_signal(one, fs, band=band).real ** 2
    return total / len(rf)


def known_snr_db(
    signal: np.ndarray, noise: np.ndarray, fs: float, band: tuple[float, float], gate: np.ndarray
) -> float:
    """Per-channel SNR in dB from the separate signal and noise of a simulation.

    ``gate`` marks the samples at the lesion's depth. ``signal`` is the 0 degree transmission.
    """
    signal_power = filtered_power(signal, fs, band)[:, gate].mean()
    noise_power = filtered_power(noise, fs, band)[:, gate].mean()
    return float(10.0 * np.log10(signal_power / noise_power))


def neighbour_pairs(x: np.ndarray) -> list[int]:
    """First elements of pairs of direct neighbours, for sorted positions ``x`` (m).

    No element is used twice. Elements with a gap between them are not neighbours.
    """
    pitch = np.diff(x).min()
    pairs, m = [], 0
    while m < len(x) - 1:
        if x[m + 1] - x[m] < 1.5 * pitch:
            pairs.append(m)
            m += 2  # both elements are taken
        else:
            m += 1  # a gap follows this element
    return pairs


def neighbour_noise(
    rf: np.ndarray,
    elements: np.ndarray,
    angles: np.ndarray,
    fs: float,
    band: tuple[float, float],
    depths: np.ndarray,
    c: float = C_TISSUE,
    span: float = 0.135,
    upsample: int = 4,
) -> np.ndarray:
    """Noise power per channel after the receive filter, one estimate per pair of neighbours.

    ``angles`` (rad) are the steering angles of the transmissions: close together, evenly spaced
    and symmetric around zero. ``depths`` (m) are closely spaced depths around the lesion's depth.

    For a pixel midway between two neighbours, the echo of the second element equals that of the
    first if the sine of the steering angle is larger by pitch / distance. So groups of
    transmissions, ``span`` wide in sin(angle) and shifted by this step, are focused on the pixel,
    once for each element. The share of the two sums that does not agree is noise.
    """
    sines = np.sin(angles)[:, None]  # one row per transmission; the columns below are depths
    rows = np.arange(len(angles))[:, None]
    estimates = []
    for first in neighbour_pairs(elements[:, 0]):
        x = elements[first : first + 2, 0].mean()  # the pixels lie midway between the two, m
        pitch = elements[first + 1, 0] - elements[first, 0]
        way = np.hypot(depths, pitch / 2.0)  # from each pixel to either element, m
        step = pitch / way  # shift between the two groups in sin(angle), one value per depth
        # Sample number at which the echo of each pixel arrives, for every transmission
        arrival = (x * sines + depths * np.cos(angles)[:, None] + way) / c * fs * upsample
        before = np.floor(arrival).astype(int)
        part = arrival - before  # position between two samples, 0 to 1
        echoes = []  # value of each element at the arrival times, (transmissions, depths)
        for m in (first, first + 1):
            iq = analytic_signal(rf[:, m], fs, upsample, band)
            echoes.append((1.0 - part) * iq[rows, before] + part * iq[rows, before + 1])
        # Centres of the groups in sin(angle): half overlapping, as many as fit on each side
        n_side = int((np.abs(sines).max() - (span + step.max()) / 2.0) / (span / 2.0))
        centres = span / 2.0 * np.arange(-n_side, n_side + 1)
        cross, power, noise_gain = 0.0, np.zeros(2), 0.0
        for centre in centres:
            sums = []
            # The first element takes the waves half a step lower, the second half a step higher
            for echo, shift in zip(echoes, (-step / 2.0, step / 2.0)):
                u = np.clip((sines - centre - shift) / (span / 2.0), -1.0, 1.0)
                weight = np.cos(0.5 * np.pi * u) ** 2  # smooth, so any shift gives the same focus
                weight /= weight.sum(axis=0)  # the echo passes unchanged at every depth
                sums.append(np.sum(weight * echo, axis=0))
                # The noise of the transmissions is independent and adds in power
                noise_gain += np.mean(np.sum(weight**2, axis=0)) / (2 * len(centres))
            cross += np.vdot(sums[1], sums[0])  # what both have in common
            power += [np.vdot(s, s).real for s in sums]  # all of each one
        # Common share of the power. Its magnitude and the two powers leave out a constant
        # difference in gain or phase between the elements, which is not noise.
        common = np.abs(cross) / np.sqrt(power.prod())
        # The analytic signal has twice the power of the real signal
        mean_power = power.mean() / (len(centres) * len(depths)) / 2.0
        estimates.append((1.0 - common) * mean_power / noise_gain)
    return np.array(estimates)


def quiet_band_noise(
    filtered: np.ndarray, quiet: np.ndarray, gate: np.ndarray, deep: np.ndarray
) -> tuple[float, float]:
    """Noise power per channel after the receive filter, and how it compares with the deep noise.

    ``filtered`` and ``quiet`` are the powers of ``filtered_power`` for the receive filter and for
    the quiet band. ``deep`` marks samples without echoes, where all of the filtered power is
    noise. The quiet band gives the ratio of the noise at the samples of ``gate`` to that noise. It
    is 1 for constant noise and changes with time-gain compensation.
    """
    ratio = quiet[:, gate].mean() / quiet[:, deep].mean()
    return float(ratio * filtered[:, deep].mean()), float(ratio)


def snr_db(total_power: float, noise_power: float) -> float:
    """SNR in dB: what remains of the total power without the noise, over the noise.

    It is minus infinity if the noise explains all of the power.
    """
    signal_power = max(total_power - noise_power, 0.0)
    with np.errstate(divide="ignore"):  # the logarithm of 0 is wanted here
        return float(10.0 * np.log10(signal_power / noise_power))


def measure_snr(
    rf: np.ndarray,
    elements: np.ndarray,
    angles: np.ndarray,
    fs: float,
    f0: float,
    depth: float,
    half_depth: float,
    deep: np.ndarray | None = None,
    c: float = C_TISSUE,
) -> dict[str, float]:
    """Per-channel SNR at ``depth`` (m) from measured data, by both methods.

    ``rf`` and ``elements`` hold only the background elements (``background_elements``). The total
    power comes from the 0 degree transmission, the noise from all transmissions. Both come from
    ``half_depth`` (m) above to ``half_depth`` below the depth. Without ``deep`` (samples without
    echoes) only the neighbour method is used. Powers are in squared units of ``rf``.
    """
    band = receive_band(f0)
    gate = depth_gate(rf.shape[-1], fs, depth - half_depth, depth + half_depth, c)
    straight = int(np.argmin(np.abs(angles)))  # the 0 degree transmission
    # Speckle varies from element to element, so the total power has a standard error
    by_element = filtered_power(rf[straight : straight + 1], fs, band)[:, gate].mean(axis=1)
    total = float(by_element.mean())
    # Depths 0.1 mm apart: closer than the pulse is long
    depths = np.arange(depth - half_depth, depth + half_depth, 0.1e-3)
    pairs = neighbour_noise(rf, elements, angles, fs, band, depths, c)
    # Standard errors: the scatter over the elements or pairs, divided by the root of their number
    result = {
        "depth": depth,
        "total_power": total,
        "total_error": float(by_element.std(ddof=1) / np.sqrt(len(by_element))),
        "neighbour_noise": float(pairs.mean()),
        "neighbour_error": float(pairs.std(ddof=1) / np.sqrt(len(pairs))),
        "neighbour_snr_db": snr_db(total, pairs.mean()),
    }
    if deep is not None:
        noise, ratio = quiet_band_noise(
            filtered_power(rf, fs, band), filtered_power(rf, fs, quiet_band(f0)), gate, deep)
        result |= {"quiet_noise": noise, "quiet_ratio": ratio, "quiet_snr_db": snr_db(total, noise)}
    return result


def record_ratio(
    rf: np.ndarray, fs: float, f0: float, part: np.ndarray, deep: np.ndarray
) -> float:
    """Noise level as in PR 1: rms of the noise over rms of the noise-free data, without a filter.

    ``part`` marks the samples to include, ``deep`` those without echoes. The quiet band carries
    the noise from the deep samples to every other depth.
    """
    quiet = filtered_power(rf, fs, quiet_band(f0)).mean(axis=0)  # one value per sample
    square = np.mean(np.asarray(rf, dtype=float) ** 2, axis=(0, 1))  # noise plus signal
    noise = square[deep].mean() * quiet[part].mean() / quiet[deep].mean()
    return float(np.sqrt(noise / (square[part].mean() - noise)))
