"""Wave quantities, attenuation, the transmit pulse and a frequency-domain echo."""

from __future__ import annotations

import numpy as np

C_TISSUE = 1540.0  # average speed of sound in soft tissue, m/s
NEPER_PER_DB = np.log(10.0) / 20.0  # an amplitude change of 1 dB, in nepers


def wavelength(f0: float, c: float = C_TISSUE) -> float:
    return c / f0  # m


def attenuation_db(alpha_db_mhz_cm: float, f: np.ndarray | float, path_m: np.ndarray | float):
    """Loss in dB (positive) over ``path_m`` of tissue at frequency ``f`` in Hz."""
    # The coefficient is per MHz and per cm, so convert Hz to MHz and m to cm
    return alpha_db_mhz_cm * (np.abs(f) / 1e6) * (np.asarray(path_m) * 100.0)


def attenuation_np_per_m(alpha_db_mhz_cm: float, f: np.ndarray | float):
    """Amplitude attenuation coefficient in nepers per metre."""
    # Loss over exactly 1 m, converted from dB to nepers for use in exp(-alpha * path)
    return attenuation_db(alpha_db_mhz_cm, f, 1.0) * NEPER_PER_DB


def pulse_sigma(f0: float, fractional_bandwidth: float) -> float:
    """Time-domain standard deviation of a Gaussian pulse.

    ``fractional_bandwidth`` is the -6 dB (half amplitude) width of its
    spectrum divided by ``f0``.
    """
    # The half-amplitude width of a Gaussian is 2 sqrt(2 ln 2) = 2.355 standard deviations
    sigma_f = fractional_bandwidth * f0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    # A Gaussian spectrum belongs to a Gaussian pulse; the wider the band, the shorter the pulse
    return 1.0 / (2.0 * np.pi * sigma_f)


def gaussian_pulse(t: np.ndarray, f0: float, fractional_bandwidth: float = 0.6) -> np.ndarray:
    """Gaussian-windowed cosine **centred at t = 0**, so an echo peaks at its delay."""
    t = np.asarray(t, dtype=float)
    sigma = pulse_sigma(f0, fractional_bandwidth)  # pulse length, s
    # Gaussian envelope times the carrier
    return np.exp(-0.5 * (t / sigma) ** 2) * np.cos(2.0 * np.pi * f0 * t)


def amplitude_spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """One-sided amplitude spectrum; ``fs`` must be the rate ``x`` was sampled at."""
    x = np.asarray(x, dtype=float)
    # Half of the amplitude sits at negative frequencies, so count every bin twice ...
    scale = np.full(x.size // 2 + 1, 2.0 / x.size)
    # ... except 0 Hz and, for an even length, the last bin: these exist only once
    scale[0] = 1.0 / x.size
    if x.size % 2 == 0:
        scale[-1] = 1.0 / x.size
    return np.fft.rfftfreq(x.size, 1.0 / fs), np.abs(np.fft.rfft(x)) * scale


def echo_frequency_domain(
    depth: float,
    fs: float,
    n_samples: int,
    f0: float,
    fractional_bandwidth: float = 0.6,
    alpha_db_mhz_cm: float = 0.0,
    c: float = C_TISSUE,
) -> np.ndarray:
    """Pulse-echo from one reflector, built as spectrum x delay x attenuation.

    Attenuation is applied per frequency, so the centre frequency drifts down
    with depth. A record too short for the delay raises instead of letting the
    circular inverse FFT wrap the echo to the start.
    """
    tau = 2.0 * depth / c  # round-trip time, s
    sigma = pulse_sigma(f0, fractional_bandwidth)  # pulse length, s
    # The pulse is practically over 5 sigma after its centre
    if tau + 5.0 * sigma >= n_samples / fs:
        raise ValueError("record is too short for this depth; the echo would wrap around")
    n_fft = 2 * n_samples  # zero padding keeps the pulse tail from wrapping around
    f = np.fft.rfftfreq(n_fft, 1.0 / fs)  # frequency axis, Hz
    sigma_f = 1.0 / (2.0 * np.pi * sigma)
    # Spectrum of the pulse: one Gaussian lobe at +f0 and one at -f0
    lobes = sum(np.exp(-0.5 * ((f - s * f0) / sigma_f) ** 2) for s in (1.0, -1.0))
    spectrum = lobes * sigma * np.sqrt(np.pi / 2.0) * fs  # the factor fs matches the FFT scaling
    spectrum = spectrum * np.exp(-2j * np.pi * f * tau)  # a delay is a linear phase
    # Higher frequencies lose more on the way down and back
    spectrum *= np.exp(-attenuation_np_per_m(alpha_db_mhz_cm, f) * 2.0 * depth)
    return np.fft.irfft(spectrum, n=n_fft)[:n_samples]  # back to time, padding removed


def delay_signal(x: np.ndarray, delay: float, fs: float) -> np.ndarray:
    """Delay ``x`` by ``delay`` seconds (negative advances) without wrap-around."""
    x = np.asarray(x, dtype=float)
    # Zeros on both sides give the shifted signal room, so nothing wraps around
    pad = int(np.ceil(abs(delay) * fs)) + 16
    padded = np.pad(x, pad)
    f = np.fft.rfftfreq(padded.size, 1.0 / fs)
    # Shift by a linear phase, which also works for a fraction of a sample
    out = np.fft.irfft(np.fft.rfft(padded) * np.exp(-2j * np.pi * f * delay), n=padded.size)
    return out[pad : pad + x.size]  # cut out the original time window
