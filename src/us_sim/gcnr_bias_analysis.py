"""Analysis of a run of us_sim.gcnr_bias. Nothing is measured here.

    python -m us_sim.gcnr_bias_analysis data/ml_beamforming/gcnr-bias-v1
    python -m us_sim.gcnr_bias_analysis data/ml_beamforming/gcnr-bias-v1 --compare OTHER_RUN

It reads scores.csv and manifest.json and answers:

1. Bias: how much too high is the mean score?
2. Scatter: how far is the score of a single pair of regions from that mean?
3. Effort: how many pairs give a mean with a standard error of 0.01?
4. Sampling: what happens with few pixels per speckle cell?
5. With --compare: do two runs agree within their standard errors?

The tables go to analysis.md and all numbers to analysis.json, into the run folder or --output.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .gcnr_bias import exact_score

ANALYSIS_VERSION = "gcnr-bias-analysis-v1"  # change it whenever a number is defined differently
SCORES = ("gcnr", "ks_distance")  # columns of scores.csv, in the order of every table entry
TARGET_ERROR = 0.01  # standard error for the effort table
LARGE_DIFFERENCE = 3.0  # standard errors; two runs differ by more than this only rarely by chance


def load_run(folder: Path) -> tuple[dict, dict]:
    """Manifest and scores of a run.

    The scores are ``{(cells, pixels per cell, power ratio): array (pairs, 2)}``.
    """
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    data = (folder / "scores.csv").read_bytes()
    # A cut-off or edited file would give wrong means without any other sign
    if hashlib.sha256(data).hexdigest() != manifest["scores_sha256"]:
        raise ValueError(f"{folder}: scores.csv has changed since the run, measure again")
    rows = defaultdict(list)  # the score pairs of every case
    for row in csv.DictReader(io.StringIO(data.decode("utf-8"))):
        case = int(row["cells"]), float(row["pixels_per_cell"]), float(row["power_ratio"])
        rows[case].append([float(row[name]) for name in SCORES])
    return manifest, {case: np.array(values) for case, values in rows.items()}


def summarise(scores: dict) -> list[dict]:
    """One record per case: the exact value, then bias, scatter and standard error of each score."""
    records = []
    for (cells, sampling, ratio), values in sorted(scores.items()):
        record = {
            "cells": cells,
            "pixels_per_cell": sampling,
            "power_ratio": ratio,
            "contrast_db": 10.0 * math.log10(ratio),
            "exact": exact_score(ratio),
        }
        for column, name in enumerate(SCORES):
            mean = float(values[:, column].mean())
            scatter = float(values[:, column].std(ddof=1))  # standard deviation of a single pair
            record[name] = {
                "mean": mean,
                "bias": mean - record["exact"],
                "scatter": scatter,
                "standard_error": scatter / math.sqrt(len(values)),  # uncertainty of the mean
            }
        records.append(record)
    return records


def compare(records: list[dict], others: list[dict]) -> list[dict]:
    """Difference of every mean score between two runs, also in standard errors."""
    # summarise() sorts the cases, so equal lists mean that every pair below belongs together
    case = ("cells", "pixels_per_cell", "power_ratio")
    if [[r[k] for k in case] for r in records] != [[r[k] for k in case] for r in others]:
        raise ValueError("the two runs measured different cases")
    differences = []
    for first, second in zip(records, others):
        for name in SCORES:
            a, b = first[name], second[name]
            step = b["mean"] - a["mean"]
            # Uncertainty of the difference of two independent means
            error = math.hypot(a["standard_error"], b["standard_error"])
            differences.append({
                "score": name,
                "cells": first["cells"],
                "pixels_per_cell": first["pixels_per_cell"],
                "contrast_db": first["contrast_db"],
                "difference": step,
                "standard_errors": abs(step) / error if step else 0.0,
            })
    return differences


def contrast_table(records: list[dict], entry) -> list[str]:
    """Table lines: one row per contrast, one column per region size.

    ``entry`` formats the numbers of one score; every table entry shows gCNR / KS distance.
    """
    sizes = sorted({r["cells"] for r in records})
    find = {(r["power_ratio"], r["cells"]): r for r in records}
    lines = ["| Contrast | Exact value |" + "".join(f" {n} cells |" for n in sizes)]
    lines.append("|---|---|" + "---|" * len(sizes))
    for ratio in sorted({r["power_ratio"] for r in records}):
        first = find[ratio, sizes[0]]  # contrast and exact value are the same for all sizes
        line = f"| {first['contrast_db']:.0f} dB | {first['exact']:.2f} |"
        for n in sizes:
            line += " " + " / ".join(entry(find[ratio, n][name]) for name in SCORES) + " |"
        lines.append(line)
    return lines


def render(manifest: dict, records: list[dict], differences: list[dict] | None = None) -> str:
    """The Markdown report."""
    # Tables 1 to 3 use the sampling that was measured at every contrast
    sampling = next(r["pixels_per_cell"] for r in records if r["power_ratio"] > 1)
    fine = [r for r in records if r["pixels_per_cell"] == sampling]
    largest_error = max(r[name]["standard_error"] for r in fine for name in SCORES)
    # Adding 0.0 after rounding turns -0.00 into +0.00
    bias = contrast_table(fine, lambda s: f"{round(s['bias'], 2) + 0.0:+.2f}")
    scatter = contrast_table(fine, lambda s: f"{s['scatter']:.2f}")
    # The standard error of a mean falls with the square root of the number of pairs
    effort = contrast_table(fine, lambda s: f"{math.ceil((s['scatter'] / TARGET_ERROR) ** 2)}")
    lines = [
        "# Bias of gCNR and KS distance in small regions", "",
        f"Run `{manifest['run_version']}`, seed {manifest['seed']}, "
        f"{manifest['pairs']} pairs of speckle regions per case, "
        f"{sampling:.0f} pixels per speckle cell.", "",
        "Entries are gCNR / KS distance.", "",
        "## 1. Bias: mean score minus exact value", "", *bias, "",
        f"The standard error of an entry is at most {largest_error:.4f}.", "",
        "## 2. Scatter: standard deviation of a single pair", "", *scatter, "",
        f"## 3. Effort: pairs needed for a standard error of {TARGET_ERROR}", "", *effort, "",
    ]
    # Table 4: the smallest region without contrast was measured at every sampling
    size = min(r["cells"] for r in records)
    same = [r for r in records if r["cells"] == size and r["power_ratio"] == 1]
    lines += [
        f"## 4. Sampling: two identical regions of {size} cells, exact value 0", "",
        "| Pixels per cell |" + "".join(f" {r['pixels_per_cell']:.0f} |" for r in same),
        "|---|" + "---|" * len(same),
        "| gCNR |" + "".join(f" {r['gcnr']['mean']:.2f} |" for r in same),
        "| KS distance |" + "".join(f" {r['ks_distance']['mean']:.2f} |" for r in same), "",
    ]
    if differences:
        largest = max(d["standard_errors"] for d in differences)
        above = sum(d["standard_errors"] > LARGE_DIFFERENCE for d in differences)
        lines += [
            "## 5. Agreement with the second run", "",
            f"{len(differences)} mean scores compared. Largest difference: {largest:.1f} standard "
            f"errors; {above} exceed {LARGE_DIFFERENCE:.0f}.", "",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Analyze a run of us_sim.gcnr_bias")
    parser.add_argument("run", type=Path, help="folder with scores.csv and manifest.json")
    parser.add_argument("--compare", type=Path, help="a second run, made with another seed")
    parser.add_argument("--output", type=Path,
                        help="folder for analysis.md and analysis.json (default: the run folder)")
    args = parser.parse_args(argv)
    manifest, scores = load_run(args.run)
    records, differences = summarise(scores), None
    if args.compare:
        other_manifest, other_scores = load_run(args.compare)
        if other_manifest["seed"] == manifest["seed"]:
            parser.error("both runs used the same seed, so they are not independent")
        differences = compare(records, summarise(other_scores))
    # Replace earlier analysis files; the measured data stays as it is
    output = args.output or args.run
    output.mkdir(parents=True, exist_ok=True)
    (output / "analysis.md").write_text(render(manifest, records, differences), encoding="utf-8")
    numbers = {
        "analysis_version": ANALYSIS_VERSION,
        "run": manifest,
        "cases": records,
        "comparison": differences,
    }
    (output / "analysis.json").write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output / 'analysis.md'} and {output / 'analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
