"""Plant small bugs one at a time and confirm the unit tests notice each one."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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
    ("simulate.py", "np.exp(-alpha * (c * tau))", "np.exp(-alpha * r)"),
    ("simulate.py", "gain * np.sinc(element_width * sin_t * f0 / c) * cos_t", "gain"),
    ("beamform.py", "sample = (t_tx + r / c) * fs", "sample = (t_tx - r / c) * fs"),
    ("beamform.py", "total += w * value", "total += w * value.real"),
    ("beamform.py", "/ len(angles)", ""),
    ("image.py", "20.0 * np.log10(np.maximum", "10.0 * np.log10(np.maximum"),
    ("image.py", "return float(1.0 - np.minimum", "return float(np.minimum"),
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
    missed = 0
    for name, old, new in MUTANTS:
        path = ROOT / "src" / "us_sim" / name
        original = path.read_text()
        if original.count(old) != 1:
            print(f"BAD PATTERN {name}: {old!r}")
            missed += 1
            continue
        path.write_text(original.replace(old, new))
        try:
            result = subprocess.run(
                [sys.executable, "-B", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                 "--ignore=tests/test_notebooks.py", "--ignore=tests/test_deep.py"],
                cwd=ROOT, capture_output=True,
            )
        finally:
            path.write_text(original)
        caught = result.returncode != 0
        missed += not caught
        print(f"{'caught' if caught else 'MISSED'}  {name}: {old.strip()!r} -> {new.strip()!r}")
    print(f"{len(MUTANTS) - missed}/{len(MUTANTS)} caught")
    return 1 if missed else 0


if __name__ == "__main__":
    raise SystemExit(main())
