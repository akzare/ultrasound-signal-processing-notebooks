# ML beamforming: run commands

Every command that collects or analyzes data for the beamforming study, one section per stage. Run them
from the repository root.

## Before you start

| Shell | Python | Paths | Continue a long command on the next line |
|---|---|---|---|
| Windows PowerShell | `python` | `data\ml_beamforming\...` | end the line with `` ` `` |
| WSL (Linux) | `python3` | `data/ml_beamforming/...` | end the line with `\` |

Rules for every data command:

- **New output folder.** A command stops at once if its output folder already exists. Choose a new name,
  or delete the old folder first.
- **Results come at the end.** Files are written when the run finishes. An interrupted run must be
  started again.
- **Quick runs** (`--quick`) only show that a command works. Do not use their numbers.
- **Analysis tools** (names ending in `_analysis`) measure nothing. They add `analysis.md` and
  `analysis.json` to the run folder (or to `--output`) and change nothing else. They refuse a run whose
  data file was changed.
- **`data/` is never committed.** Git ignores it.

## Stage map

```mermaid
flowchart LR
    G["Measure, seed 0<br/>gcnr-bias-v1"] --> A["Analyze<br/>analysis.md"]
    S["Measure, seed 1 (optional)<br/>gcnr-bias-seed1"] -->|compare| A
```

All folders are under `data/ml_beamforming/`.

| Stage | Command | Question | Time | Result |
|---|---|---|---|---|
| PR 1 | `gcnr_bias` | How much do gCNR and the KS distance overstate the contrast of small regions? | 1–2 min | Up to +0.18 and +0.14 without contrast, at most +0.02 from 6 dB on (2026-12-30) |

Times are for an 8-core machine. Later stages add their commands here.

## 1. Set up the environment

Once per machine:

```powershell
python -m venv .venv
# Only if activation is blocked: allow scripts for this PowerShell window.
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,notebooks]"
```

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,notebooks]"
```

- Activate the environment in every new terminal.
- Windows and WSL need separate environments.
- Notebook 06 and the network tests also need TensorFlow: add `deep` to the list of extras.
- To run without installing the package, set its path first: `$env:PYTHONPATH = "src"` in PowerShell,
  `export PYTHONPATH=src` in WSL.

## 2. Tests

The full suite (unit tests and all notebooks) takes about 4 minutes:

```powershell
python -m pytest -q
```

GitHub runs the same suite for every push and pull request, on Python 3.10 and 3.12.

The mutation check plants one bug at a time in `src/us_sim` and confirms that the unit tests notice it.
It takes 5 to 10 minutes and restores every file. Do not edit or commit while it runs.

```powershell
python scripts\mutation_check.py
```

## 3. gCNR bias in small regions

| Item | Value |
|---|---|
| Why | Two small regions differ by chance, and both scores count that as contrast |
| Measures | 19 cases: 16, 30 and 60 speckle cells at 0, 3, 6, 10 and 20 dB contrast, and 16 cells without contrast at four more pixel sizes |
| Per case | 2,000 pairs of simulated speckle regions whose exact score is known |
| Result (2026-12-30) | [Tables and rules](../VALIDATION.md#gcnr-in-small-regions) |

**Step 1: check the code.**

```powershell
python -m pytest tests/test_gcnr_bias.py tests/test_imaging.py -q
python -m us_sim.gcnr_bias --help
python -m us_sim.gcnr_bias_analysis --help
```

```bash
python3 -m pytest tests/test_gcnr_bias.py tests/test_imaging.py -q
python3 -m us_sim.gcnr_bias --help
python3 -m us_sim.gcnr_bias_analysis --help
```

**Step 2: quick run (seconds).** 50 pairs per case, written to `gcnr-bias-quick`.

```powershell
python -m us_sim.gcnr_bias --quick
```

```bash
python3 -m us_sim.gcnr_bias --quick
```

**Step 3: main run (1–2 minutes).** It uses all CPU cores but one (`--workers N` changes that).

```powershell
python -m us_sim.gcnr_bias --output data\ml_beamforming\gcnr-bias-v1
```

```bash
python3 -m us_sim.gcnr_bias --output data/ml_beamforming/gcnr-bias-v1
```

**Step 4: analysis (seconds).**

```powershell
python -m us_sim.gcnr_bias_analysis data\ml_beamforming\gcnr-bias-v1
```

```bash
python3 -m us_sim.gcnr_bias_analysis data/ml_beamforming/gcnr-bias-v1
```

**Step 5 (optional): is the result stable?** A second run with another seed uses new random speckle.
`--compare` counts how far the two runs differ, in standard errors.

```powershell
python -m us_sim.gcnr_bias --seed 1 --output data\ml_beamforming\gcnr-bias-seed1
python -m us_sim.gcnr_bias_analysis data\ml_beamforming\gcnr-bias-v1 `
  --compare data\ml_beamforming\gcnr-bias-seed1
```

```bash
python3 -m us_sim.gcnr_bias --seed 1 --output data/ml_beamforming/gcnr-bias-seed1
python3 -m us_sim.gcnr_bias_analysis data/ml_beamforming/gcnr-bias-v1 \
  --compare data/ml_beamforming/gcnr-bias-seed1
```

The analysis has five sections:

| Section | Question |
|---|---|
| 1. Bias | How much too high is the mean score? |
| 2. Scatter | How far is the score of a single pair from that mean? |
| 3. Effort | How many pairs give a mean with a standard error of 0.01? |
| 4. Sampling | What happens with few pixels per speckle cell? |
| 5. Agreement | Do two runs agree within their standard errors? (only with `--compare`) |

| File | Content |
|---|---|
| `scores.csv` | One row per pair: cells, pixels per cell, power ratio, pair number, gCNR, KS distance (38,000 rows) |
| `manifest.json` | Run version, git commit, seed, number of pairs, every case, software versions, checksum of `scores.csv` |
| `analysis.md` | The tables. Read this first |
| `analysis.json` | Every number in the tables, not rounded |
