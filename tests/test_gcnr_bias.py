"""Tests of the small-region bias: measurement, analysis tool and table in docs/VALIDATION.md."""

import json

import numpy as np
import pytest

from us_sim import gcnr_bias, gcnr_bias_analysis


@pytest.mark.parametrize("power_ratio", [1, 2, 10])
def test_exact_score_matches_a_numerical_integral(power_ratio):
    # gCNR is half the area between the two probability densities, here of speckle power
    step = 1e-3
    power = np.arange(0, 300, step)
    gap = np.exp(-power) - np.exp(-power / power_ratio) / power_ratio
    area = 0.5 * np.abs(gap).sum() * step
    assert gcnr_bias.exact_score(power_ratio) == pytest.approx(area, abs=1e-3)


def test_a_region_holds_the_requested_number_of_cells():
    # The mean power over N independent speckle cells varies by 1 / sqrt(N) from region to region
    rng = np.random.default_rng(0)
    means = [np.mean(gcnr_bias.speckle_region(rng, 60) ** 2) for _ in range(600)]
    cells = (np.mean(means) / np.std(means)) ** 2
    assert cells == pytest.approx(60, rel=0.2)  # the edge of the region adds about 7 %


@pytest.mark.parametrize(
    "cells, documented",
    # Bias of (gCNR, KS distance) at 0, 6 and 20 dB contrast, from docs/VALIDATION.md
    [
        (16, [(0.18, 0.14), (0.02, 0.02), (0.00, 0.01)]),
        (60, [(0.10, 0.08), (0.01, 0.01), (-0.01, 0.00)]),
    ],
)
def test_bias_matches_the_documented_table(cells, documented):
    ratios = (1, 4, 100)
    exact = np.array([gcnr_bias.exact_score(r) for r in ratios])[:, None]
    # Fewer pairs than in the document, so allow a wider tolerance
    bias = gcnr_bias.measure(cells, ratios, pairs=150, seed=1).mean(axis=0) - exact
    np.testing.assert_allclose(bias, documented, atol=0.02)


@pytest.fixture(scope="module")
def quick_run(tmp_path_factory):
    # One quick run of the command, shared by the tests below
    folder = tmp_path_factory.mktemp("data") / "run"
    gcnr_bias.main(["--quick", "--output", str(folder), "--workers", "2"])
    return folder


def test_analysis_reports_the_measured_scores(quick_run, tmp_path):
    gcnr_bias_analysis.main([str(quick_run), "--output", str(tmp_path)])
    cases = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))["cases"]
    assert len(cases) == 19  # 3 region sizes at 5 contrasts, and 4 more samplings
    # The same 50 pairs measured directly: 16 cells, power ratio 4
    direct = gcnr_bias.measure(16, (4,), pairs=50)[:, 0]
    case = next(c for c in cases if c["cells"] == 16 and c["power_ratio"] == 4)
    for column, name in enumerate(("gcnr", "ks_distance")):
        bias = direct[:, column].mean() - gcnr_bias.exact_score(4)
        assert case[name]["bias"] == pytest.approx(bias, abs=1e-5)
        assert case[name]["standard_error"] == pytest.approx(
            direct[:, column].std(ddof=1) / np.sqrt(50), abs=1e-5)
    # One line of the bias table and one of the sampling table
    text = (tmp_path / "analysis.md").read_text(encoding="utf-8")
    assert "| 20 dB | 0.95 |" in text and "| Pixels per cell | 1 | 4 | 14 | 57 | 226 |" in text


def test_a_run_is_never_overwritten_and_a_changed_file_is_refused(quick_run, tmp_path):
    with pytest.raises(FileExistsError):
        gcnr_bias.main(["--quick", "--output", str(quick_run)])
    # Copy the run without its last row
    (tmp_path / "manifest.json").write_bytes((quick_run / "manifest.json").read_bytes())
    lines = (quick_run / "scores.csv").read_text(encoding="utf-8").splitlines()
    (tmp_path / "scores.csv").write_text("\n".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="has changed"):
        gcnr_bias_analysis.load_run(tmp_path)


def test_comparison_counts_differences_in_standard_errors(quick_run):
    records = gcnr_bias_analysis.summarise(gcnr_bias_analysis.load_run(quick_run)[1])
    # A second run whose first mean gCNR is higher by five standard errors of the difference
    others = json.loads(json.dumps(records))
    others[0]["gcnr"]["mean"] += 5 * np.sqrt(2) * records[0]["gcnr"]["standard_error"]
    differences = gcnr_bias_analysis.compare(records, others)
    assert len(differences) == 2 * len(records)
    assert differences[0]["standard_errors"] == pytest.approx(5)
    assert max(d["standard_errors"] for d in differences[1:]) == 0
    # A run with other cases cannot be compared
    with pytest.raises(ValueError, match="different cases"):
        gcnr_bias_analysis.compare(records, others[1:])
    # The same seed is refused: such runs are copies, not independent
    with pytest.raises(SystemExit):
        gcnr_bias_analysis.main([str(quick_run), "--compare", str(quick_run)])
