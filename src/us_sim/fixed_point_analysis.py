"""Tables of a run of us_sim.fixed_point_study or us_sim.fixed_point_confirm. It measures nothing.

    python -m us_sim.fixed_point_analysis data/ml_beamforming/fixed-point-study-v1
    python -m us_sim.fixed_point_analysis data/ml_beamforming/fixed-point-confirm-v1

For the study it shows what every word length costs alone, how the combination was found, and the
word lengths, operations and memory of the chosen format. For the confirmation it shows the gate:
the largest change of every score against floating-point DAS. The tables go to analysis.md and all
numbers to analysis.json, into the run folder or --output.

The operations and the memory are counts of the algorithm. They say nothing about the resources or
the speed of an FPGA, because nothing is synthesised.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import fixed_point_confirm, fixed_point_study, picmus
from .acoustics import pulse_sigma
from .channel_noise import receive_band
from .fixed_point import PLACE_BITS, WINDOW_SIZE, N_SAMPLES, Format, word_lengths
from .fixed_point_study import (
    BANDWIDTH, LIMITS, RESERVE, image_tables, largest_changes, used_share)
from .picmus_analysis import table
from .runs import read_run, write_analysis

ANALYSIS_VERSION = "fixed-point-analysis-v1"  # change it whenever a number is defined differently
# Title, factor and digits of every change in the tables
SCORES = {"contrast_db": ("Contrast, dB", 1.0, 2), "ks_distance": ("KS distance", 1.0, 4),
          "gcnr": ("gCNR, mean", 1.0, 4), "lateral": ("Lateral width, %", 100.0, 2),
          "axial": ("Axial width, %", 100.0, 2)}
SETTINGS = {"step_bits": "Delay step", "sample_bits": "Sample bits", "taps": "Filter taps",
            "coefficient_bits": "Coefficient bits", "weight_bits": "Weight bits",
            "term_bits": "Kept bits"}
# The numbers of the model, as us_sim.fixed_point calls them, in the order of the calculation
WORDS = {"x": "Lateral position", "z": "Depth", "dx": "Sideways distance",
         "place_product": "Place in the window, before the shift", "place": "Place in the window",
         "there_product": "Way to the pixel, before the shift", "there": "Way to the pixel",
         "squares": "Sum of squares under the root", "back": "Way back", "delay": "Delay",
         "number": "Sample number", "phase": "Fraction of a sample",
         "exact": "I or Q, before rounding", "value": "I or Q", "weight": "Window weight",
         "term": "Weighted I or Q", "sum": "Sum of I or Q, 75 waves"}


def value_text(name: str, value: int) -> str:
    """Value of a setting as it is called in the text: the delay step as a fraction of a sample."""
    return str(value) if name != "step_bits" else "1" if value == 0 else f"1/{2**value}"


def change_cells(largest: dict[str, float]) -> list[str]:
    """Table cells with the largest change of every score."""
    return [f"{factor * largest[name]:.{digits}f}"
            for name, (_, factor, digits) in SCORES.items()]


# --- The chosen format ------------------------------------------------------------------------


def filter_error(fmt: Format) -> dict[str, float]:
    """Error of the interpolation filter alone in dB, relative to the signal of one channel.

    ``pulse`` is the mean over the spectrum of the simulated pulse and all fractions of a sample,
    ``worst`` the largest error at any frequency of the receive band.
    """
    f = np.linspace(0.0, 0.5, 4001)  # cycles per sample
    coefficients = image_tables(fmt).coefficients / 2.0 ** (fmt.coefficient_bits - 2)
    offsets = np.arange(fmt.taps) - (fmt.taps // 2 - 1)
    got = coefficients @ np.exp(2j * np.pi * np.outer(offsets, f))  # (fractions, I or Q, frequency)
    steps = len(coefficients)
    exact = np.exp(2j * np.pi * np.outer(np.arange(steps) / steps, f))
    error = np.abs(got - np.stack([exact, -1j * exact], axis=1)) ** 2
    # The pulse is a Gaussian around the centre frequency
    spread = 1.0 / (2.0 * np.pi * pulse_sigma(picmus.F0, BANDWIDTH) * picmus.FS)
    power = np.exp(-(((f - picmus.F0 / picmus.FS) / spread) ** 2))
    low, high = (edge / picmus.FS for edge in receive_band(picmus.F0))
    inside = (f >= low) & (f <= high)
    return {"pulse": float(10.0 * np.log10((error * power).sum(axis=-1).mean() / power.sum())),
            "worst": float(10.0 * np.log10(error[..., inside].max()))}


def active_elements(fmt: Format) -> float:
    """Mean number of elements that a pixel of the PICMUS image uses."""
    tables = image_tables(fmt)
    distance = np.abs(tables.x[:, None] - tables.elements)  # (columns, elements)
    used = [np.count_nonzero((distance * reciprocal) >> PLACE_BITS < WINDOW_SIZE)
            for reciprocal in tables.reciprocal]
    return float(np.sum(used) / (tables.x.size * tables.z.size))


def count_work(fmt: Format, active: float, waves: int) -> dict[str, float]:
    """Operations and memory for one pixel, with ``active`` elements on average."""
    bits, _ = word_lengths(fmt, waves=waves)["sum"]
    return {
        "waves": waves,
        # Per element: the square of dx and the aperture test. Per element and wave: the filter
        # for I and Q and the two weights. Per wave: the way of the wave to the pixel.
        "multiplications": active * (waves * (2 * fmt.taps + 2) + 2) + 2 * waves,
        # Per element: dx and the sum under the root. Per element and wave: the delay, the filter
        # and the two sums. Per wave: the way of the wave. The halves for rounding are not counted.
        "additions": active * (waves * (2 * fmt.taps + 1) + 2) + waves,
        "square_roots": active,
        "samples_read": active * waves * fmt.taps,
        "sum_bits": bits,
        "memory_bits": 2 * bits,
    }


def count_memory(fmt: Format) -> dict[str, int]:
    """Bits of the samples of one wave and of all tables."""
    tables, words = image_tables(fmt), word_lengths(fmt)
    position_bits, _ = words["x"]
    return {
        "samples_of_one_wave": tables.elements.size * N_SAMPLES * fmt.sample_bits,
        "filter": tables.coefficients.size * fmt.coefficient_bits,
        "window": tables.window.size * fmt.weight_bits,
        "positions": (tables.elements.size + tables.x.size + tables.z.size) * position_bits,
        "reciprocals": tables.reciprocal.size * int(tables.reciprocal.max()).bit_length(),
    }


def describe_format(fmt: Format) -> dict:
    """Everything that follows from the word lengths alone."""
    active = active_elements(fmt)
    return {"word_lengths": word_lengths(fmt), "filter_error_db": filter_error(fmt),
            "active_elements": active,
            "work": [count_work(fmt, active, waves) for waves in (1, 11, 75)],
            "memory_bits": count_memory(fmt)}


# --- Report of the study ----------------------------------------------------------------------


def single_rows(rounds: list[dict], gain: bool) -> list[dict]:
    """Step 1: one record per setting and value, with or without depth gain."""
    rows = []
    for tried in (one["tried"] for one in rounds if one["step"] == "1"):
        # Every round of step 1 varies one setting, and the last one has no depth gain
        varied = [name for name in SETTINGS if len({t["format"][name] for t in tried}) > 1]
        if varied and (tried[0]["format"]["gain"] > 0) == gain:
            rows += [{"setting": varied[0], "value": t["format"][varied[0]], "share": t["share"],
                      "largest": t["largest"]} for t in reversed(tried)]  # from fine to coarse
    return rows


def search_rows(rounds: list[dict]) -> list[dict]:
    """Steps 2 to 4 in order: the best format of every round, and whether it was kept."""
    rows, current = [], None
    for one in rounds:
        if one["step"] == "1":
            continue
        # Step 2 keeps the format with the smallest change, steps 3 and 4 only one that passes
        best = min(one["tried"], key=lambda t: t["share"])
        kept = one["step"] == "2" or best["share"] <= RESERVE
        changed = [name for name in SETTINGS if current and best["format"][name] != current[name]]
        rows.append({"step": one["step"], "angles": one["angles"], "changed": changed, "kept": kept,
                     "format": best["format"], "share": best["share"], "largest": best["largest"]})
        # A failed step 4 starts the search again
        current = best["format"] if kept else None if one["step"] == "4" else current
    return rows


def study_report(manifest: dict, numbers: dict) -> list[str]:
    """Lines of the report of a study."""
    titles = [title for title, _, _ in SCORES.values()]
    lines = ["## 1. One setting at a time", "",
             "Largest change at 1 and 11 angles over all phantoms, all other settings at their "
             f"finest value. Limits: {limits_text()}. A format passes with at most {RESERVE:.0%} "
             "of them.", ""]
    for key, title in (("single", None), ("single_without_gain", "Without depth gain:")):
        rows = [[SETTINGS[r["setting"]], value_text(r["setting"], r["value"]),
                 *change_cells(r["largest"]), f"{r['share']:.0%}",
                 "pass" if r["share"] <= RESERVE else "fail"] for r in numbers[key]]
        if title:
            lines += [title, ""]
        lines += [*table(["Setting", "Value", *titles, "Of the limit", "Result"], rows), ""]
    lines += ["## 2. All together", "",
              "Step 2 makes one setting finer at a time and shows the best one of every round. "
              "Step 3 tries to make each setting coarser. Step 4 checks 75 angles too. \"Kept\" "
              "marks the formats that the search went on with.", ""]
    rows = []
    for r in numbers["search"]:
        values = {name: value_text(name, r["format"][name]) for name in SETTINGS}
        changed = ", ".join(f"{SETTINGS[name].lower()} {values[name]}" for name in r["changed"])
        rows.append([r["step"], "/".join(map(str, r["angles"])), changed or "–", *values.values(),
                     f"{r['share']:.0%}", "yes" if r["kept"] else "no"])
    titles = ["Step", "Angles", "Changed", *SETTINGS.values(), "Of the limit", "Kept"]
    lines += [*table(titles, rows), ""]
    lines += ["## 3. The chosen format", ""]
    if numbers["chosen"] is None:
        return [*lines, "**No combination passes.**", ""]
    return lines + format_lines(numbers["chosen"], numbers["chosen_format"])


def limits_text() -> str:
    """The limits in words."""
    return (f"contrast {LIMITS['contrast_db']} dB and KS distance {LIMITS['ks_distance']} for "
            f"every cyst, widths {LIMITS['lateral']:.0%} for every point, gCNR {LIMITS['gcnr']} "
            "for the mean of an image")


def format_lines(chosen: dict, facts: dict) -> list[str]:
    """Settings, word lengths, filter error, operations and memory of the chosen format."""
    lines = table(["Setting", "Value"], [
        [title, value_text(name, chosen[name])] for name, title in SETTINGS.items()])
    words = facts["word_lengths"]
    lines += ["", "Word lengths in bits, for the array and the image of PICMUS:", ""]
    lines += table(["Number", "Bits", "Sign"], [
        [title, str(words[name][0]), "yes" if words[name][1] else "no"]
        for name, title in WORDS.items()])
    error = facts["filter_error_db"]
    lines += ["", f"The filter alone has an error of {error['pulse']:.0f} dB over the spectrum of "
              f"the pulse, and {error['worst']:.0f} dB at the worst frequency of the receive band.",
              "", f"Operations and memory per pixel, with {facts['active_elements']:.1f} active "
              "elements on average:", ""]
    lines += table(["Per pixel", *(f"{work['waves']} waves" if work["waves"] > 1 else "1 wave"
                                   for work in facts["work"])], [
        [title, *(f"{work[name]:,.0f}" for work in facts["work"])] for name, title in (
            ("multiplications", "Multiplications"), ("additions", "Additions, without rounding"),
            ("square_roots", "Square roots"), ("samples_read", "Samples read"),
            ("sum_bits", "Bits of each of the two sums"),
            ("memory_bits", "Memory for the sums, bits"))])
    lines += ["", *table(["Memory", "Bits"], [
        [name.replace("_", " ").capitalize(), f"{bits:,}"]
        for name, bits in facts["memory_bits"].items()]), "",
        "These are counts of the algorithm. Nothing is synthesised, so they say nothing about the "
        "resources or the speed of an FPGA.", ""]
    return lines


def analyse_study(manifest: dict, results: dict) -> dict:
    """All numbers of the report of a study."""
    chosen = results["chosen"]
    return {
        "single": single_rows(results["rounds"], gain=True),
        "single_without_gain": single_rows(results["rounds"], gain=False),
        "search": search_rows(results["rounds"]),
        "chosen": chosen,
        "chosen_format": describe_format(Format(**chosen)) if chosen else None,
    }


# --- Report of the confirmation ---------------------------------------------------------------


def gate_rows(groups: dict[str, list[dict]], counts: list[int]) -> list[dict]:
    """Largest changes for every group of images and number of angles."""
    rows = []
    for name, records in groups.items():
        for count in counts:
            images = [record for record in records if record["angles"] == count]
            share = used_share(images)
            rows.append({"data": name, "angles": count, "largest": largest_changes(images),
                         "share": share, "passed": bool(share <= 1.0)})
    return rows


def analyse_confirmation(manifest: dict, results: dict) -> dict:
    """All numbers of the report of a confirmation."""
    # Phantoms of the test, all together for each kind of noise
    test = {f"Simulated, {noise}": [record for phantom in results["test"].values()
                                    for record in phantom[noise]]
            for noise in ("without noise", "with noise")}
    return {"test": gate_rows(test, manifest["angles"]),
            "picmus": gate_rows(results["picmus"], manifest["angles"])}


def confirmation_report(manifest: dict, numbers: dict) -> list[str]:
    """Lines of the report of a confirmation."""
    lines = ["Largest change against floating-point DAS on the same data. Limits: "
             f"{limits_text()}.", ""]
    for number, (key, title, missing) in enumerate((
            ("test", "Test on new simulated phantoms", "not run"),
            ("picmus", "Confirmation on PICMUS", "not run")), start=1):
        rows = numbers[key]
        verdict = missing if not rows else "pass" if all(r["passed"] for r in rows) else "**FAIL**"
        lines += [f"## {number}. {title}: {verdict}", ""]
        if rows:
            lines += [*table(
                ["Data", "Angles", *(title for title, _, _ in SCORES.values()), "gCNR, each cyst",
                 "Of the limit", "Result"],
                [[r["data"], str(r["angles"]), *change_cells(r["largest"]),
                  f"{r['largest']['gcnr_each']:.4f}", f"{r['share']:.0%}",
                  "pass" if r["passed"] else "**FAIL**"] for r in rows]), ""]
    lines += ["A file without cysts or without points has no change there (0). The gCNR of each "
              "cyst is only reported, because it moves by chance. It is not part of the gate.", ""]
    return lines


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Analyze a fixed-point study or confirmation")
    parser.add_argument("run", type=Path, help="folder that one of the two commands wrote")
    parser.add_argument("--output", type=Path,
                        help="folder for analysis.md and analysis.json (default: the run folder)")
    args = parser.parse_args(argv)
    kinds = {fixed_point_study.RUN_VERSION: ("the study", analyse_study, study_report),
             fixed_point_confirm.RUN_VERSION: (
                 "the confirmation", analyse_confirmation, confirmation_report)}
    version = json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))["run_version"]
    if version not in kinds:
        raise ValueError(f"{args.run} is a run of {version}, not one of {', '.join(kinds)}")
    title, analyse, report = kinds[version]
    manifest, results, _ = read_run(args.run, version)
    numbers = analyse(manifest, results)
    head = [f"# Fixed-point DAS: {title}", "", f"Run `{version}`, code {manifest['commit']}."]
    if manifest["quick"]:
        head.append("**Quick run with one phantom: do not use these numbers.**")
    write_analysis(
        args.output or args.run, "\n".join([*head, "", *report(manifest, numbers)]),
        {"analysis_version": ANALYSIS_VERSION, "run": manifest, **numbers})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
