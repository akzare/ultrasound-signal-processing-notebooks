"""Analysis of a run of us_sim.picmus_validation. Nothing is measured here.

    python -m us_sim.picmus_analysis data/ml_beamforming/picmus-v1
        --noise-check data/ml_beamforming/noise-check-v1

(one line). It reads both runs and answers:

1. Image quality: do our images reach the published widths and contrast?
2. Geometry: are the points and wires at the right places?
3. Contrast scores: gCNR and KS distance of the cysts, for the later stages.
4. Channel noise: what is the per-channel SNR of the phantom data, and can it be trusted?

The limits are those of docs/design_doc/ML_BEAMFORMING_PROPOSAL.md, stage U1. The tables go to
analysis.md and all numbers to analysis.json, into the run folder or --output.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from . import noise_check, noise_check_analysis, picmus
from .picmus_validation import RUN_VERSION
from .runs import read_run, write_analysis

ANALYSIS_VERSION = "picmus-analysis-v1"  # change it whenever a number is defined differently
# Gate, image quality: largest difference from the published values
WIDTH_LIMIT = 0.10  # share of the published width
CNR_LIMIT_DB = 1.0
# Gate, geometry: largest error of a position in either direction, in wavelengths
POSITION_LIMIT = {"phantom": 1.0, "simulated": 0.5}
# The noise measurement counts as reliable if both methods agree within this, dB
AGREEMENT_DB = 3.0
# File with the points or wires of each data source
POINTS_FILES = {"phantom": "phantom-wires", "simulated": "simulated-points"}
WAVELENGTH_MM = 1e3 * picmus.WAVELENGTH
MEASURES = {"lateral_mm": "Lateral width, mm", "axial_mm": "Axial width, mm", "cnr_db": "CNR, dB"}


def score_images(images: dict[str, np.ndarray], counts: list[int], step: int) -> list[dict]:
    """Scores of all images: one record per kind of image, data source and number of angles."""
    x, z = (axis[::step] for axis in picmus.image_axes())
    records = []
    for kind in ("published", "filtered"):
        for source, points_file in POINTS_FILES.items():
            cysts_file = f"{source}-cysts"
            for count in counts:
                # Widths and places of all points, from the image of the points
                image = images[f"{points_file}.{kind}.{count}"]
                points = [picmus.point_scores(image, x, z, position)
                          for position in picmus.POINTS[points_file]]
                # Contrast of all cysts, from the image of the cysts
                image = images[f"{cysts_file}.{kind}.{count}"]
                cysts = [picmus.cyst_scores(image, x, z, center, picmus.CYST_RADIUS[cysts_file])
                         for center in picmus.CYSTS[cysts_file]]
                record = {"kind": kind, "source": source, "angles": count,
                          "points": points, "cysts": cysts}
                # PICMUS averages every score over the targets
                for name in ("lateral_mm", "axial_mm"):
                    record[name] = float(np.mean([p[name] for p in points]))
                for name in ("cnr_db", "gcnr", "ks_distance"):
                    record[name] = float(np.mean([c[name] for c in cysts]))
                record |= position_errors(points, points_file)
                records.append(record)
    return records


def position_errors(points: list[dict], name: str) -> dict[str, float]:
    """Largest position errors in mm: with and without the depth shift, and of the wire spacing."""
    found = np.array([(p["x_mm"], p["z_mm"]) for p in points])  # places in our image
    true = 1e3 * np.array(picmus.POINTS[name])  # places in the PICMUS list
    shift = np.array([0.0, 1e3 * picmus.DEPTH_SHIFT[name]])  # only the depth is shifted
    errors = {
        # The larger of the lateral and the depth error, as in the square test area of PICMUS
        "position_error_mm": float(np.abs(found - true - shift).max()),
        "position_error_unshifted_mm": float(np.abs(found - true).max()),
    }
    if name == "phantom-wires":
        down = np.diff(found[:5, 1])  # distances in the vertical row, the first five wires
        errors["spacing_error_mm"] = float(np.abs(down - 1e3 * picmus.WIRE_SPACING).max())
    return errors


def compare_with_published(records: list[dict]) -> list[dict]:
    """One line of the image-quality gate per data source, measure and number of angles."""
    lines = []
    for record in records:
        if record["kind"] != "published":
            continue  # the gate compares like with like: only the images without a filter
        # Place of this number of angles in the published tables
        place = list(picmus.ANGLE_SETS).index(record["angles"])
        for name in MEASURES:
            published = picmus.PUBLISHED[record["source"]][name][place]
            difference = record[name] - published
            limit = CNR_LIMIT_DB if name == "cnr_db" else WIDTH_LIMIT * published
            lines.append({
                "source": record["source"], "angles": record["angles"], "measure": name,
                "value": record[name], "published": published, "limit": limit,
                # Rounded, so that a difference of exactly the limit passes
                "passed": bool(round(abs(difference), 6) <= round(limit, 6)),
            })
    return lines


def check_geometry(records: list[dict]) -> list[dict]:
    """One line of the geometry gate per data source and number of angles."""
    return [{
        "source": r["source"], "angles": r["angles"],
        "error_wavelengths": r["position_error_mm"] / WAVELENGTH_MM,
        "limit_wavelengths": POSITION_LIMIT[r["source"]],
        "passed": bool(r["position_error_mm"] / WAVELENGTH_MM <= POSITION_LIMIT[r["source"]]),
    } for r in records if r["kind"] == "published"]


def judge_noise(row: dict, check: list[dict] | None) -> dict:
    """Uncertainty of the SNR measured at one cyst, and whether it can be trusted.

    ``row`` is a result of ``channel_noise.measure_snr``. ``check`` holds the records of the
    noise check (``noise_check_analysis.summarise``).
    """
    snr, second = row["neighbour_snr_db"], row["quiet_snr_db"]
    result = {"depth_mm": 1e3 * row["depth"], "snr_db": snr, "second_method_db": second}
    # Statistical error: the relative errors of the total and of the noise power, in dB
    relative = math.hypot(row["total_error"] / row["total_power"],
                          row["neighbour_error"] / row["neighbour_noise"])
    share = 1.0 - row["neighbour_noise"] / row["total_power"]  # signal in the total power
    result["standard_error_db"] = 10.0 / math.log(10.0) * relative / max(share, 1e-3)
    reasons = []  # why the value cannot be trusted
    if check is None:
        reasons.append("no noise check was given")
    else:
        # The records of the noise check at this depth
        near = [r for r in check if abs(r["depth_mm"] - result["depth_mm"]) < 0.1]
        limit = noise_check_analysis.trusted_limits(near)[near[0]["depth_mm"]]
        result["trusted_up_to_db"] = limit
        if limit is None or snr < min(r["known_snr_db"] for r in near):
            reasons.append("the noise check does not cover this SNR")
        elif snr > limit:
            # The method counts everything it cannot match as noise, so the true SNR is higher
            reasons.append(f"above {limit:.0f} dB this value is only a lower bound")
        else:
            # Method error: the largest mean error in the check at the trusted levels
            result["method_error_db"] = max(
                abs(r["neighbour"]["error_db"]) for r in near if r["known_snr_db"] <= limit)
    if not abs(snr - second) <= AGREEMENT_DB:
        reasons.append(f"the two methods differ by more than {AGREEMENT_DB:.0f} dB")
    return result | {"reliable": not reasons, "reasons": reasons}


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Lines of a Markdown table."""
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(row) + " |" for row in rows)]


def verdict(lines: list[dict]) -> str:
    """Word for a gate: it passes only if every line passes."""
    return "pass" if all(line["passed"] for line in lines) else "**FAIL**"


def quality_section(quality: list[dict]) -> list[str]:
    """Report section 1: every value of the image-quality gate."""
    rows = [[q["source"], str(q["angles"]), MEASURES[q["measure"]], f"{q['value']:.2f}",
             f"{q['published']:.2f}", verdict([q])] for q in quality]
    return [f"## 1. Image quality: {verdict(quality)}", "",
            f"Limits: widths within {WIDTH_LIMIT:.0%}, CNR within {CNR_LIMIT_DB:.0f} dB.", "",
            *table(["Data", "Angles", "Measure", "Ours", "Published", "Result"], rows), ""]


def geometry_section(geometry: list[dict], records: list[dict]) -> list[str]:
    """Report section 2: the position errors, in wavelengths because their limits are."""
    published = [r for r in records if r["kind"] == "published"]  # in the order of ``geometry``
    rows = [[g["source"], str(g["angles"]), f"{g['error_wavelengths']:.2f}",
             f"{g['limit_wavelengths']:.1f}", verdict([g]),
             f"{r['position_error_unshifted_mm'] / WAVELENGTH_MM:.2f}",
             f"{r['spacing_error_mm']:.2f}" if "spacing_error_mm" in r else "–"]
            for g, r in zip(geometry, published)]
    header = ["Data", "Angles", "Error", "Limit", "Result", "Without the shift", "Spacing, mm"]
    return [f"## 2. Geometry: {verdict(geometry)}", "",
            f"Largest position error in wavelengths ({WAVELENGTH_MM:.2f} mm). The expected depth "
            "of the simulated points includes the 0.2 mm that PICMUS adds.", "",
            *table(header, rows), "",
            "The wire positions were read from the published image. They show whether our image "
            "agrees with it. Only the simulated points have known true positions.", "",
            "Spacing: largest difference between the distances in the vertical row of wires and "
            "the 10 mm of the data sheet. It is reported, but it is not part of the gate.", ""]


def contrast_section(records: list[dict], counts: list[int]) -> list[str]:
    """Report section 3: gCNR and KS distance for both kinds of images."""
    rows = []
    for source, published in picmus.PUBLISHED_GCNR.items():
        for kind in ("published", "filtered"):
            same = [r for r in records if (r["source"], r["kind"]) == (source, kind)]
            for name, title in (("gcnr", "gCNR"), ("ks_distance", "KS distance")):
                rows.append([source, kind, title, *(f"{r[name]:.2f}" for r in same)])
        # The literature has the numbers of angles in the same order
        rows.append([source, "Zhang et al. 2023", "gCNR",
                     *(f"{value:.2f}" for value in published[: len(counts)])])
    header = ["Data", "Images", "Score", *(f"{n} angle{'s' if n > 1 else ''}" for n in counts)]
    return ["## 3. gCNR and KS distance of the cysts", "", *table(header, rows), ""]


def noise_section(noise: dict, judged: list[dict], pr1: dict | None) -> list[str]:
    """Report section 4: the noise over depth, the SNR at both cysts and the level of PR 1."""
    rows = []
    for d in noise["phantom-cysts"]["depths"]:
        # Both noise powers relative to the echo-free part of the record
        deep = d["quiet_noise"] / d["quiet_ratio"]
        rows.append([f"{1e3 * d['depth']:.1f}", f"{d['neighbour_snr_db']:.1f}",
                     f"{d['quiet_snr_db']:.1f}",
                     f"{10 * math.log10(d['neighbour_noise'] / deep):+.1f}",
                     f"{10 * math.log10(d['quiet_ratio']):+.1f}"])
    lines = ["## 4. Channel noise of the phantom data", "",
             "Per-channel SNR in dB, and the noise in dB relative to the deep, echo-free part of "
             "the record. Constant noise gives 0 dB; time-gain compensation gives less.", "",
             *table(["Depth, mm", "SNR, neighbours", "SNR, quiet band", "Noise, neighbours",
                     "Noise, quiet band"], rows), ""]
    for j in judged:
        errors = f"standard error {j['standard_error_db']:.1f} dB"
        if "method_error_db" in j:
            errors += f", method error up to {j['method_error_db']:.1f} dB"
        result = "Reliable." if j["reliable"] else f"**Not reliable:** {'; '.join(j['reasons'])}."
        lines.append(f"- **Cyst at {j['depth_mm']:.1f} mm:** {j['snr_db']:.1f} dB ({errors}). "
                     + result)
    # The highest SNR that the method can show at all, on data from another simulator
    limits = " and ".join(f"{d['neighbour_snr_db']:.0f} dB at {1e3 * d['depth']:.0f} mm"
                          for d in noise["simulated-cysts"]["depths"])
    lines += [f"- **PICMUS simulation, neighbours:** {limits}.", ""]
    levels = " and ".join(f"{value:.3f} ({part})"
                          for part, value in noise["phantom-cysts"]["record_ratio"].items())
    lines.append(f"Noise level as in PR 1 (rms of the noise over rms of the echoes): {levels}.")
    if pr1:
        lines.append("The levels of the PR 1 table are per-channel SNRs of " + " and ".join(
            f"{snr:.1f} dB ({ratio})" for ratio, snr in pr1.items()) + " in its own phantom.")
    return [*lines, ""]


def render(manifest: dict, numbers: dict) -> str:
    """The Markdown report from the numbers of ``analysis.json``."""
    # Which run and which code the numbers come from
    head = ["# DAS on PICMUS", "", f"Run `{manifest['run_version']}`, code {manifest['commit']}."]
    if manifest["quick"]:
        head.append("**Quick run with coarse pixels: do not use these numbers.**")
    return "\n".join([
        *head, "",
        *quality_section(numbers["image_quality"]),
        *geometry_section(numbers["geometry"], numbers["scores"]),
        *contrast_section(numbers["scores"], manifest["angles"]),
        *noise_section(numbers["noise"], numbers["noise_at_cysts"], numbers["pr1_snr_db"]),
    ])


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Analyze a run of us_sim.picmus_validation")
    parser.add_argument("run", type=Path, help="folder that us_sim.picmus_validation wrote")
    parser.add_argument("--noise-check", type=Path,
                        help="run of us_sim.noise_check; without it, no SNR counts as reliable")
    parser.add_argument("--output", type=Path,
                        help="folder for analysis.md and analysis.json (default: the run folder)")
    args = parser.parse_args(argv)
    manifest, results, images = read_run(args.run, RUN_VERSION)
    check, pr1 = None, None  # what the noise check found, if it is given
    if args.noise_check:
        _, known, _ = read_run(args.noise_check, noise_check.RUN_VERSION)
        check = noise_check_analysis.summarise(known["rows"])
        pr1 = noise_check_analysis.pr1_levels(known["pr1_snr_at_ratio_1_db"])
    records = score_images(images, manifest["angles"], manifest["pixel_step"])
    noise = results["noise"]
    # Judge the noise only at the depths of the two cysts
    centers = [z for _, z in picmus.CYSTS["phantom-cysts"]]
    judged = [judge_noise(row, check) for row in noise["phantom-cysts"]["depths"]
              if any(math.isclose(row["depth"], z) for z in centers)]
    # Everything the report shows, not rounded
    numbers = {
        "analysis_version": ANALYSIS_VERSION,
        "run": manifest,
        "image_quality": compare_with_published(records),
        "geometry": check_geometry(records),
        "scores": records,
        "noise": noise,
        "noise_at_cysts": judged,
        "pr1_snr_db": pr1,
    }
    write_analysis(args.output or args.run, render(manifest, numbers), numbers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
