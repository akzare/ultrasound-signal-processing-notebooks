"""Plant small bugs one at a time and confirm the unit tests notice each one."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # repository root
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
    ("beamform.py", "sample = (t_tx + r / c) * fs", "sample = (t_tx - r / c) * fs"),
    ("beamform.py", "total += w * value", "total += w * value.real"),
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
        path.write_text(code.replace(old, new), encoding="utf-8")  # plant the bug
        try:
            # Run the fast unit tests and stop at the first failure (-x)
            result = subprocess.run(
                [sys.executable, "-B", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                 "--ignore=tests/test_notebooks.py", "--ignore=tests/test_deep.py"],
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
