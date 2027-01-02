"""Analysis of a run of us_sim.noise_check. Nothing is measured here.

    python -m us_sim.noise_check_analysis data/ml_beamforming/noise-check-v1

It reads results.json and manifest.json and answers:

1. How far is the measured SNR from the known one, for both methods?
2. Up to which SNR can the neighbour method be trusted at each depth? This limit is the highest
   level where the mean error is at most 1 dB in every case, there and at every lower level.
3. Which per-channel SNR belongs to the noise levels of the PR 1 table?

The tables go to analysis.md and all numbers to analysis.json, into the run folder or --output.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .noise_check import RUN_VERSION
from .runs import read_run, write_analysis

ANALYSIS_VERSION = "noise-check-analysis-v1"  # change it whenever a number is defined differently
METHODS = {"neighbour": "Neighbouring elements", "quiet": "Quiet band"}
TOLERANCE_DB = 1.0  # largest mean error of a trusted level
PR1_RATIOS = (0.05, 1.0)  # noise levels of the PR 1 table


def summarise(rows: list[dict]) -> list[dict]:
    """Mean error and scatter over the phantoms: one record per case, depth and known level."""
    groups = {}  # the rows of all phantoms, by case, depth and known level
    for row in rows:
        groups.setdefault((row["case"], row["depth"], row["known_snr_db"]), []).append(row)
    records = []
    for (case, depth, level), same in groups.items():
        record = {"case": case, "depth_mm": 1e3 * depth, "known_snr_db": level}
        for method in METHODS:
            # Measured minus known SNR, one value per phantom
            errors = np.array([row[f"{method}_snr_db"] for row in same]) - level
            record[method] = {
                "error_db": float(errors.mean()),
                "scatter_db": float(errors.std(ddof=1)) if len(errors) > 1 else None,
            }
        records.append(record)
    return records


def trusted_limits(records: list[dict]) -> dict[float, float | None]:
    """Highest SNR (dB) that the neighbour method measures within 1 dB, by depth in mm.

    None means that not even the lowest level was measured well.
    """
    limits = {}
    for depth in sorted({r["depth_mm"] for r in records}):
        limits[depth] = None
        here = [r for r in records if r["depth_mm"] == depth]
        for level in sorted({r["known_snr_db"] for r in here}):
            errors = [r["neighbour"]["error_db"] for r in here if r["known_snr_db"] == level]
            if np.abs(errors).max() > TOLERANCE_DB:
                break  # a higher level can be right only by chance
            limits[depth] = level
    return limits


def pr1_levels(snr_at_ratio_1: list[float]) -> dict[str, float]:
    """Per-channel SNR (dB) of the noise levels in the PR 1 table, by noise level."""
    # A ratio r of the rms values lowers the SNR by 20 log10(r) from its value at equal rms
    return {str(r): float(np.mean(snr_at_ratio_1) - 20.0 * np.log10(r)) for r in PR1_RATIOS}


def error_table(records: list[dict], method: str) -> list[str]:
    """Table lines: one row per known level, one column per case and depth."""
    # The columns keep the order of the run
    columns = list(dict.fromkeys((r["case"], r["depth_mm"]) for r in records))
    find = {(r["case"], r["depth_mm"], r["known_snr_db"]): r[method] for r in records}
    lines = ["| Known SNR |" + "".join(f" {case}, {depth:.1f} mm |" for case, depth in columns)]
    lines.append("|---|" + "---|" * len(columns))
    for level in sorted({r["known_snr_db"] for r in records}):
        cells = [find[(*column, level)] for column in columns]
        # Adding 0.0 after rounding turns -0.0 into +0.0
        lines.append(f"| {level:.0f} dB |"
                     + "".join(f" {round(c['error_db'], 1) + 0.0:+.1f} |" for c in cells))
    return lines


def render(manifest: dict, records: list[dict], limits: dict, pr1: dict[str, float]) -> str:
    """The Markdown report."""
    # Largest standard deviation from phantom to phantom, over all columns and levels
    scatter = [r[m]["scatter_db"] for r in records for m in METHODS if r[m]["scatter_db"]]
    lines = [
        "# Noise measurement at known noise", "",
        f"Run `{manifest['run_version']}`, {manifest['phantoms']} simulated phantoms from seed "
        f"{manifest['seed']}. Entries are the measured minus the known per-channel SNR in dB, "
        "averaged over the phantoms.", "",
    ]
    for number, (method, title) in enumerate(METHODS.items(), start=1):
        lines += [f"## {number}. {title}", "", *error_table(records, method), ""]
    if scatter:
        lines += [f"Scatter from phantom to phantom: at most {max(scatter):.1f} dB.", ""]
    # A dash stands for a depth where not even the lowest level was measured well
    lines += [
        "## 3. Trusted range of the neighbour method", "",
        f"Highest level with a mean error of at most {TOLERANCE_DB:.0f} dB in every case.", "",
        "| Depth | Trusted up to |", "|---|---|",
        *(f"| {depth:.1f} mm | {'–' if limit is None else f'{limit:.0f} dB'} |"
          for depth, limit in limits.items()), "",
        "## 4. Noise levels of the PR 1 table", "",
        "| Noise rms over echo rms, whole record | Per-channel SNR |", "|---|---|",
        *(f"| {ratio} | {snr:.1f} dB |" for ratio, snr in pr1.items()), "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Analyze a run of us_sim.noise_check")
    parser.add_argument("run", type=Path, help="folder with results.json and manifest.json")
    parser.add_argument("--output", type=Path,
                        help="folder for analysis.md and analysis.json (default: the run folder)")
    args = parser.parse_args(argv)
    manifest, results, _ = read_run(args.run, RUN_VERSION)
    records = summarise(results["rows"])
    limits = trusted_limits(records)
    pr1 = pr1_levels(results["pr1_snr_at_ratio_1_db"])
    # Everything the report shows, not rounded
    numbers = {
        "analysis_version": ANALYSIS_VERSION,
        "run": manifest,
        "records": records,
        "trusted_up_to_db": limits,
        "pr1_snr_db": pr1,
    }
    write_analysis(args.output or args.run, render(manifest, records, limits, pr1), numbers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
