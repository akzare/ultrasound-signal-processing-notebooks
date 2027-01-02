"""Plant small bugs one at a time and confirm the unit tests notice each one."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # repository root
# The unit tests, without the slow files that run the notebooks, the network and the examples
TESTS = [path for path in sorted(ROOT.glob("tests/test_*.py"))
         if path.name not in ("test_notebooks.py", "test_deep.py", "test_examples.py")]
# One planted bug per entry: file in src/us_sim, correct code, wrong code
MUTANTS = [
    ("acoustics.py", "* 100.0)\n", "* 1.0)\n"),
    ("acoustics.py", "np.log(10.0) / 20.0", "np.log(10.0) / 10.0"),
    ("acoustics.py", "for s in (1.0, -1.0)", "for s in (1.0,)"),
    ("acoustics.py", "tau = 2.0 * depth / c", "tau = depth / c"),
    ("acoustics.py", "tau + 5.0 * sigma >= n_samples / fs", "False"),
    ("acoustics.py", "* 2.0 * depth)\n", "* depth)\n"),
    ("acoustics.py", "f * delay), n=", "f * -delay), n="),
    ("probe.py", "points[:, 0] * np.sin(angle)", "-points[:, 0] * np.sin(angle)"),
    ("probe.py", "(r - r.min()) / c", "(r.max() - r) / c"),
    ("simulate.py", "tau = t_tx + r / c", "tau = t_tx + 2 * r / c"),
    ("simulate.py", "np.exp(-alpha * (down + r))", "np.exp(-alpha * r)"),
    # Loss over c times the arrival time: the original defect for steered waves
    ("simulate.py", "down = scatterers[:, 2] / np.cos(angle)", "down = c * t_tx"),
    ("simulate.py", "gain * np.sinc(element_width * sin_t * f0 / c) * cos_t", "gain"),
    # The fast simulation: echo split the wrong way, shifted record, pulse without its mirror image
    ("simulate.py", "gain * late, n_grid * FINE", "gain * (1.0 - late), n_grid * FINE"),
    ("simulate.py", "place = (arrival + half) * FINE", "place = arrival * FINE"),
    ("simulate.py", "for center in (f0, -f0))", "for center in (f0, f0))"),
    ("simulate.py", "inside = (step >= 0) &", "inside = (step >= half * FINE) &"),
    ("beamform.py", "sample = (t_tx[used] + r / c) * fs", "sample = (t_tx[used] - r / c) * fs"),
    ("beamform.py", "total[used] += w[used] * value", "total[used] += w[used] * value.real"),
    ("beamform.py", "(u - 0.75) / 0.25", "(u - 0.5) / 0.5"),
    ("beamform.py", "skirt = 0.2 * (high - low)", "skirt = 0.4 * (high - low)"),
    ("beamform.py", "n_fft * upsample, axis=-1) * upsample", "n_fft * upsample, axis=-1)"),
    ("beamform.py", "if normalise:", "if True:"),
    ("beamform.py", "/ len(angles)", ""),
    # Largest |x| or |y| instead of the distance: drops the corners of a matrix array
    ("beamform.py", "np.max(np.hypot(elements[:, 0], elements[:, 1]))", "np.max(np.abs(elements[:, :2]))"),
    ("image.py", "20.0 * np.log10(np.maximum", "10.0 * np.log10(np.maximum"),
    ("image.py", "return float(1.0 - np.minimum", "return float(np.minimum"),
    ("image.py", "zz - center[1])", "zz - center[0])"),
    ("gcnr_bias.py", "2.0 * np.pi * blur_px**2", "np.pi * blur_px**2"),
    ("gcnr_bias_analysis.py", '"bias": mean - record["exact"]', '"bias": mean'),
    # Equal-width bins on the pixel values: the original gCNR defect
    ("image.py", "(_share_below(inside, pixels) + _share_below(outside, pixels)) / 2.0",
     "(pixels - pixels.min()) / np.ptp(pixels)"),
    ("image.py", 'method="asymp").statistic', 'method="asymp").pvalue'),
    ("channel_noise.py", "return 0.665 * f0, 1.335 * f0", "return 0.5 * f0, 1.5 * f0"),
    ("channel_noise.py", "distance >= 2.0 * radius", "distance >= 1.0 * radius"),
    ("channel_noise.py", "/ fs * c / 2.0", "/ fs * c"),
    ("channel_noise.py", "< 1.5 * pitch", "< 9.5 * pitch"),
    # Compares the wrong waves: echo then counts as noise
    ("channel_noise.py", "step = pitch / way", "step = -pitch / way"),
    ("channel_noise.py", "common = np.abs(cross)", "common = cross.real"),
    ("channel_noise.py", "* mean_power / noise_gain", "* mean_power"),
    ("channel_noise.py", "* len(depths)) / 2.0", "* len(depths))"),
    # Ignores time-gain compensation
    ("channel_noise.py", "ratio = quiet[:, gate].mean() / quiet[:, deep].mean()", "ratio = 1.0"),
    ("channel_noise.py", "max(total_power - noise_power, 0.0)", "total_power"),
    ("channel_noise.py", "(square[part].mean() - noise)", "square[part].mean()"),
    ("noise_check.py", "((drawn_db - level) / 20.0)", "((drawn_db - level) / 10.0)"),
    ("noise_check_analysis.py", "for row in same]) - level", "for row in same])"),
    ("noise_check_analysis.py", "break  # a higher", "continue  # a higher"),
    ("noise_check_analysis.py", "20.0 * np.log10(r)", "10.0 * np.log10(r)"),
    ("picmus.py", "np.arange(387) * WAVELENGTH / 3.0", "np.arange(387) * WAVELENGTH / 4.0"),
    ("picmus.py", "margin = 1.206 * WAVELENGTH", "margin = 0.5 * WAVELENGTH"),
    ("picmus.py", "_width_mm(patch[row], x[columns])", "_width_mm(patch[:, column], z[rows])"),
    ("picmus.py", "return (np.abs(x - position[0]) < 1.8e-3)",
     "return (np.abs(x - position[0]) < 9e-3)"),
    ("picmus.py", "- lead).max() > 0.1 / fs", "- lead).max() > 1e9 / fs"),
    ("fetch_picmus.py", "continues = answer.status == 206", "continues = True"),
    ("fetch_picmus.py", "f\"bytes={have}-\"", "f\"bytes={have + 1}-\""),
    ("fetch_picmus.py", "if file_sha256(part) != file.sha256:", "if False:"),
    ("checkpoint.py", "if key not in self.results:", "if True:"),
    ("checkpoint.py", "if not resume:", "if False:"),
    ("checkpoint.py", "(saved.read_text(encoding=\"utf-8\"))) != text:", "(text)) != text:"),
    ("runs.py", "if file_sha256(folder / name) != checksum:", "if False:"),
    ("picmus_validation.py", "sums.get(name, 0) + image", "image"),
    ("picmus_validation.py", "\"published\": {\"normalise\": False}", "\"published\": {}"),
    ("picmus_analysis.py", "np.abs(found - true - shift)", "np.abs(found - true + 0 * shift)"),
    ("picmus_analysis.py", "else WIDTH_LIMIT * published", "else WIDTH_LIMIT"),
    ("picmus_analysis.py", "if not abs(snr - second) <= AGREEMENT_DB:", "if False:"),
    ("picmus_analysis.py", "elif snr > limit:", "elif False:"),
    # Adds up magnitudes of steered waves for 1 angle, drops the phase, or mixes up the columns
    ("beamformer_score.py", "if number in picmus.ANGLE_SETS[count]:", "if True:"),
    ("beamformer_score.py", "images[count][used] = np.abs(total)",
     "images[count][used] = total.real"),
    ("beamformer_score.py", "(scores.yours[count][name], scores.das[count][name])",
     "(scores.das[count][name], scores.yours[count][name])"),
    ("beamformer_score.py", "used |= inside | ring", "used |= inside"),
    ("beamformer_score.py", "if not np.iscomplexobj(values):", "if False:"),
    ("beamformer_score.py", "rf.copy(), data.elements.copy()", "rf, data.elements"),
    ("beamformer_score.py", "< CYST_RADIUS] = 0.0", "< CYST_RADIUS] *= 1.0"),
    ("beamformer_score.py", "10.0 ** (-SNR_DB / 20.0)", "10.0 ** (-SNR_DB / 10.0)"),
    ("beamformer_score.py", "data.rf[list(WAVES)]", "data.rf[: len(WAVES)]"),
    # Whole-number DAS: wrong rounding, no saturation, I and Q swapped, filter off by one sample,
    # window off by one entry
    ("fixed_point.py", "(values + (1 << (bits - 1))) >> bits", "values >> bits"),
    ("fixed_point.py", "(values + (1 << (bits - 1))) >> bits",
     "(values + (1 << (bits - 1)) - 1) >> bits"),
    ("fixed_point.py", "return np.clip(values, -(2 ** (bits - 1)), 2 ** (bits - 1) - 1)",
     "return values"),
    ("fixed_point.py", "filtered.append(saturate(values, fmt.value_bits))",
     "filtered.append(values)"),
    ("fixed_point.py", "np.hstack([wanted, -1j * wanted])", "np.hstack([-1j * wanted, wanted])"),
    ("fixed_point.py", "np.clip(number - (taps // 2 - 1), -taps",
     "np.clip(number - taps // 2, -taps"),
    ("fixed_point.py", "offsets = np.arange(taps) - (taps // 2 - 1)",
     "offsets = np.arange(taps) - taps // 2"),
    ("fixed_point.py", "tables.window[place]", "tables.window[np.maximum(place - 1, 0)]"),
    ("fixed_point.py", "np.flatnonzero(place < WINDOW_SIZE)",
     "np.flatnonzero(place < WINDOW_SIZE - 1)"),
    ("fixed_point.py", "-taps, n_samples) + 2 * taps", "0, n_samples) + 2 * taps"),
    ("fixed_point.py", "+ x * tables.sine[wave]", "- x * tables.sine[wave]"),
    ("fixed_point.py", "round_shift(there[used] + back, GUARD_BITS)",
     "(there[used] + back) >> GUARD_BITS"),
    ("fixed_point.py", "np.sqrt(values.astype(float))", "np.sqrt(values.astype(np.float32))"),
    ("fixed_point.py", "np.minimum(np.arange(n_samples), N_SAMPLES - 1)", "np.arange(n_samples)"),
    ("fixed_point.py", "gain))[first:].max()", "gain)).max()"),
    ("fixed_point.py", "!= content[\"sha256\"]:", "== \"\":"),
    ("fixed_point_study.py", "return max(largest[name] / limit",
     "return min(largest[name] / limit"),
    ("fixed_point_study.py", "nan=np.inf", "nan=0.0"),
    # Width through the brightest pixel of each image instead of the same pixel in both
    ("fixed_point_study.py", "_width_change(before[row], after[row], x)",
     "_width_change(before[row], after[after.max(axis=1).argmax()], x)"),
    ("fixed_point_study.py", "if wave in picmus.ANGLE_SETS[count]:", "if True:"),
    ("fixed_point_study.py", "our_das(rf * depth_gain(rf.shape[1], gain)", "our_das(rf"),
    # Keeps the filter output of another format
    ("fixed_point_study.py", "replace(fmt, weight_bits=0, term_bits=0)",
     "replace(fmt, weight_bits=0, term_bits=0, coefficient_bits=0)"),
    ("fixed_point_study.py", "best = int(np.argmin(tried))", "best = 0"),
    ("fixed_point_study.py", "if share <= RESERVE), None)", "if share <= 1.0), None)"),
    ("fixed_point_study.py", "return choose(shares, settings, alone, (1, 11, 75))",
     "return choose(shares, settings, alone, (1, 11))"),
    ("fixed_point_study.py", "current, shorter = coarser, True", "current = coarser"),
    # Opens PICMUS in a quick run, or although the test has failed
    ("fixed_point_confirm.py", "        if args.quick:\n            print",
     "        if False:\n            print"),
    ("fixed_point_confirm.py", "elif share > 1.0:", "elif False:"),
    ("fixed_point_confirm.py", "((drawn - SNR_DB) / 20.0)", "((drawn - SNR_DB) / 10.0)"),
    ("fixed_point_confirm.py", "if not same:", "if False:"),
    ("fixed_point_analysis.py", "bool(share <= 1.0)", "bool(share < 1.0)"),
    ("fixed_point_analysis.py", "[exact, -1j * exact]", "[exact, 1j * exact]"),
    ("fixed_point_analysis.py", "(2 * fmt.taps + 2) + 2) + 2 * waves",
     "(2 * fmt.taps + 4)) + 2 * waves"),
    ("fixed_point_analysis.py", "current = best[\"format\"] if kept else",
     "current = best[\"format\"] if True else"),
    ("fixed_point_vectors.py", "(value + 2 ** (bits - 1)) // 2**bits", "value // 2**bits"),
    ("fixed_point_vectors.py", "int(value) & (16**digits - 1)", "abs(int(value))"),
    ("fixed_point_vectors.py", "if sums.T.tolist() != image:", "if False:"),
    ("doppler.py", "return 2.0 * v * f0", "return v * f0"),
    ("doppler.py", "iq[..., 1:] * np.conj(iq[..., :-1])", "np.conj(iq[..., 1:]) * iq[..., :-1]"),
    ("doppler.py", "return iq - (iq @ q) @ q.T", "return iq"),
    ("doppler.py", "(starts + window / 2.0) / prf", "starts / prf"),
    ("doppler.py", "np.where(mask, 0.85, 0.0)", "0.85"),
    ("flow.py", "-np.sin(self.tilt)])", "np.sin(self.tilt)])"),
    ("flow.py", "speed * k / prf", "speed * 0"),
    ("lesions.py", "mask = (u / a) ** 2", "_unused = (u / a) ** 2"),
    ("lesions.py", "for p, t in zip(pred, truth)\n        if t.any()", "for p, t in zip(pred, truth)"),
]


def main() -> int:
    missed = 0  # planted bugs that no test noticed
    for name, old, new in MUTANTS:
        path = ROOT / "src" / "us_sim" / name
        original = path.read_bytes()  # kept as bytes, to restore the line endings too
        code = path.read_text(encoding="utf-8")
        # The pattern must match exactly one place, otherwise the entry is out of date
        if code.count(old) != 1:
            print(f"BAD PATTERN {name}: {old!r}")
            missed += 1
            continue
        # The test files that use this module come first: they find the bug soonest
        module = name.removesuffix(".py")
        tests = sorted(TESTS, key=lambda test: module not in test.read_text(encoding="utf-8"))
        path.write_text(code.replace(old, new), encoding="utf-8")  # plant the bug
        try:
            # Run the fast unit tests and stop at the first failure (-x)
            result = subprocess.run(
                [sys.executable, "-B", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                 *tests],
                cwd=ROOT, capture_output=True,
            )
        finally:
            path.write_bytes(original)  # always restore the correct code
        caught = result.returncode != 0  # a failing test means the bug was noticed
        missed += not caught
        print(f"{'caught' if caught else 'MISSED'}  {name}: {old.strip()!r} -> {new.strip()!r}")
    print(f"{len(MUTANTS) - missed}/{len(MUTANTS)} caught")
    return 1 if missed else 0  # exit code for the shell: 0 if all bugs were caught


if __name__ == "__main__":
    raise SystemExit(main())
