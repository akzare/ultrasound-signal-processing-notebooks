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
- **Results come at the end.** Files are written when the run finishes.
- **A stopped run can continue.** The U1 and U4 commands keep every finished task and continue with
  `--resume`, see [Long runs](#long-runs). `gcnr_bias` takes only 1 to 2 minutes: start it again.
- **Quick runs** (`--quick`) only show that a command works. Do not use their numbers.
- **Analysis tools** (names ending in `_analysis`) measure nothing. They add `analysis.md` and
  `analysis.json` to the run folder (or to `--output`) and change nothing else. They refuse a run whose
  data file was changed.
- **`data/` is never committed.** Git ignores it.

| Option | Commands | Meaning |
|---|---|---|
| `--output FOLDER` | All | New folder for the results |
| `--quick` | All that measure | Small and fast, only to see that the command works |
| `--workers N` | All that measure | Parallel processes. Default: CPU cores minus one. Fewer need less memory |
| `--resume` | `noise_check`, `picmus_validation`, `fixed_point_study`, `fixed_point_confirm` | Continue a stopped run of the same command |
| `--seed N` | `gcnr_bias`, `noise_check` | Other random numbers |
| `--data FOLDER` | `picmus_validation`, `fixed_point_confirm` | Folder with the PICMUS files. Default: `data/picmus` |
| `--noise-check FOLDER` | `picmus_analysis` | The finished noise check. Without it, no SNR counts as reliable |

## Stage map

```mermaid
flowchart LR
    subgraph P1["PR 1: gCNR"]
        G["Measure, seed 0<br/>gcnr-bias-v1"] --> A["Analyze<br/>analysis.md"]
        S["Measure, seed 1 (optional)<br/>gcnr-bias-seed1"] -->|compare| A
    end
    subgraph U1["U1: measured data"]
        F["Download<br/>data/picmus"] --> V["Form images, measure noise<br/>picmus-v1"]
        V --> VA["Analyze: gates and<br/>noise level"]
        N["Noise check<br/>noise-check-v1"] --> NA["Analyze<br/>analysis.md"]
        N -->|"which SNR can<br/>be trusted?"| VA
    end
    subgraph U4["U4: fixed point"]
        ST["Choose word lengths<br/>on simulated data<br/>fixed-point-study-v1"] --> FF["Committed format file"]
        FF --> CO["Test on new phantoms,<br/>then PICMUS once<br/>fixed-point-confirm-v1"]
        FF --> TV["Test vectors<br/>tests/vectors"]
    end
    F --> CO
```

All result folders are under `data/ml_beamforming/`.

| Stage | Command | Question | Time | Result |
|---|---|---|---|---|
| PR 1 | `gcnr_bias` | How much do gCNR and the KS distance overstate the contrast of small regions? | 1–2 min | Up to +0.18 and +0.14 without contrast, at most +0.02 from 6 dB on (2026-12-30) |
| U1 | `fetch_picmus` | – (download, 323 MB) | 2 min | Complete, checksums right (2027-01-01) |
| U1 | `noise_check` | How well can the noise on a single channel be measured? | About 5 min | Within 1 dB up to 25 dB SNR at 15 mm and 35 dB at 42.5 mm (2027-01-01) |
| U1 | `picmus_validation` | Does our DAS reach the published values, and how noisy is the phantom data? | 10–20 min | Image quality passes, wire positions fail, noise not reliable: [report](../VALIDATION.md#das-on-measured-data-picmus-stage-u1-2027-01-01) (2027-01-01) |

| U4 | `fixed_point_study` | How few bits does DAS need to give the same image? | 15–25 min | Not run yet |
| U4 | `fixed_point_confirm` | Does the choice hold on new phantoms and on PICMUS? | 10–15 min | Not run yet. It needs the result of the study |

Times are for a laptop with 4 cores (8 threads). Later stages add their commands here.

## 1. Set up the environment

Once per machine:

```powershell
python -m venv .venv
# Only if activation is blocked: allow scripts for this PowerShell window.
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,notebooks,data]"
```

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,notebooks,data]"
```

- Activate the environment in every new terminal.
- Windows and WSL need separate environments.
- The extra `data` holds `h5py` and `hdf5plugin`, which read the PICMUS files. For an environment that
  exists already: `python -m pip install h5py hdf5plugin`.
- Notebook 06 and the network tests also need TensorFlow: add `deep` to the list of extras.
- To run without installing the package, set its path first: `$env:PYTHONPATH = "src"` in PowerShell,
  `export PYTHONPATH=src` in WSL.

### Long runs

A run of more than 10 minutes can be stopped by a crash, a restart or a sleeping computer. So every
finished task (one phantom, one data file or one round of a search) is kept in the folder
`<output>.checkpoint/`.

| Rule | Why |
|---|---|
| After a stop, repeat the same command with `--resume` | It measures only the missing tasks. Use the same code, options and environment: anything else is refused. Only `--workers` may differ |
| To start again instead, delete the `.checkpoint` folder | A new run refuses to start while it exists, so finished work is not lost by mistake |
| Keep the computer awake: plugged in, lid open, the script below running | Sleep freezes the run, and the worker processes may not recover |
| In WSL, start long runs with `nohup` and `python3 -u` | The run survives a closed terminal, and every progress line is written at once |
| Do not use PowerShell `Start-Process -NoNewWindow` | The run would share the console, so a Ctrl+C there stops it too |

This keeps Windows (and WSL) awake while its own PowerShell window stays open. It changes no settings:

```powershell
$sig = '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
$k = Add-Type -MemberDefinition $sig -Name Awake -Namespace Win -PassThru
# 0x80000003 = keep the system and the display awake until this window closes
$k::SetThreadExecutionState([uint32]"0x80000003") | Out-Null
while ($true) { Start-Sleep 60; $k::SetThreadExecutionState([uint32]"0x80000003") | Out-Null }
```

**Is it still progressing?** `noise_check` and the two U4 commands print a line about every minute,
`picmus_validation` about every 4 minutes. If no line comes for 15 minutes, look at the Python processes
(Task Manager in Windows, `top -u "$USER"` in WSL). If they do not use the CPU, stop the run with Ctrl+C
and continue it with `--resume`.

## 2. Tests

The full suite (unit tests and all notebooks) takes about 8 minutes:

```powershell
python -m pytest -q
```

GitHub runs the same suite for every push and pull request, on Python 3.10 and 3.12.

The mutation check plants one bug at a time in `src/us_sim` and confirms that the unit tests notice it.
It takes 25 to 40 minutes and restores every file. Do not edit or commit while it runs.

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

## 4. PICMUS download

| Item | Value |
|---|---|
| Why | U1 compares our DAS with published values, on data that this project did not generate |
| Loads | Four files with unprocessed channel data (323 MB): cysts and wires of a phantom, cysts and points of a simulation |
| Source | The copy [`zeahub/picmus`](https://huggingface.co/datasets/zeahub/picmus) on Hugging Face, always the same version |
| Terms | Free to use. Cite Liebgott et al., "Plane-Wave Imaging Challenge in Medical Ultrasound", IEEE IUS 2016 |
| Into | `data/picmus/`, never committed |

```powershell
python -m us_sim.fetch_picmus
```

```bash
python3 -m us_sim.fetch_picmus
```

- **After an interruption,** run the same command again. It continues where it stopped. An unfinished file
  is called `<file>.part`.
- **Checksums:** a file gets its real name only if its SHA-256 checksum is right. The last line must be
  "All 4 files are complete".
- **Running it again** only verifies the files.

## 5. Noise check

| Item | Value |
|---|---|
| Why | Nobody knows the true noise of the phantom data. So the measurement is first tried where it is known |
| Measures | 4 simulated phantoms like the one of PICMUS, with 0 to 35 dB per-channel SNR, at the depth of both cysts |
| Three cases | Constant noise; coloured noise with time-gain compensation; a sound speed 2% too high and echoes 0.3 µs late |
| Also | Which per-channel SNR the two noise levels of the PR 1 table have |
| How it works | [Noise on single channels](ML_BEAMFORMING_ALGORITHM_AND_MODEL.md#36-noise-on-single-channels) |

It does not need the PICMUS files.

**Step 1: check the code.**

```powershell
python -m pytest tests/test_channel_noise.py tests/test_runs.py -q
python -m us_sim.noise_check --help
python -m us_sim.noise_check_analysis --help
```

```bash
python3 -m pytest tests/test_channel_noise.py tests/test_runs.py -q
python3 -m us_sim.noise_check --help
python3 -m us_sim.noise_check_analysis --help
```

**Step 2: quick run (half a minute).** One sparse phantom and two noise levels, written to
`noise-check-quick`.

```powershell
python -m us_sim.noise_check --quick
```

```bash
python3 -m us_sim.noise_check --quick
```

**Step 3: main run (about 5 minutes).** Written to `noise-check-v1`. After a stop, add `--resume`.

```powershell
python -m us_sim.noise_check
```

```bash
nohup python3 -u -m us_sim.noise_check > ~/noise-check.log 2>&1 &
tail -f ~/noise-check.log        # Ctrl+C ends only this display
```

**Step 4: analysis (seconds).**

```powershell
python -m us_sim.noise_check_analysis data\ml_beamforming\noise-check-v1
```

```bash
python3 -m us_sim.noise_check_analysis data/ml_beamforming/noise-check-v1
```

**Step 5 (optional): other phantoms.** `--seed 100 --output` with a new folder repeats the check with four
independent phantoms.

| Section of the analysis | Question |
|---|---|
| 1. Neighbouring elements | How far is the main method from the known SNR? |
| 2. Quiet band | How far is the second method? |
| 3. Trusted range | Up to which SNR is the mean error at most 1 dB in every case? |
| 4. PR 1 | Which per-channel SNR belongs to the noise levels 0.05 and 1.0? |

| File | Content |
|---|---|
| `results.json` | One entry per phantom, case, depth and level: known SNR, both measured SNRs and the powers behind them. Then the levels of the PR 1 phantoms |
| `manifest.json` | Run version, git commit, seed, levels, software versions, checksum of `results.json` |
| `analysis.md`, `analysis.json` | The tables (read these first), and every number in them |

## 6. PICMUS validation

| Item | Value |
|---|---|
| Why | The first comparison of our DAS with measured data. U2a also needs the noise level of the phantom |
| Images | Four files, each with 1, 11 and 75 angles. Two kinds: made like the published ones, and with our receive filter |
| Noise | Per-channel SNR of the phantom data at 8 depths, both cysts included, and the noise level as in PR 1 |
| Gates | Fixed before the run, see [U1 in the proposal](ML_BEAMFORMING_PROPOSAL.md#u1-does-our-das-work-on-data-we-did-not-generate) |
| Needs | The download (section 4). The analysis also needs the noise check (section 5) |

**Step 1: check the code.**

```powershell
python -m pytest tests/test_picmus.py tests/test_references.py -q
python -m us_sim.picmus_validation --help
python -m us_sim.picmus_analysis --help
```

```bash
python3 -m pytest tests/test_picmus.py tests/test_references.py -q
python3 -m us_sim.picmus_validation --help
python3 -m us_sim.picmus_analysis --help
```

**Step 2: quick run (one minute).** 1 and 11 angles with every 4th pixel, written to `picmus-quick`. The
pixels are too coarse for the gates, so the quick run fails them.

```powershell
python -m us_sim.picmus_validation --quick
```

```bash
python3 -m us_sim.picmus_validation --quick
```

**Step 3: main run (10 to 20 minutes).** Written to `picmus-v1`. After a stop, add `--resume`.

```powershell
python -m us_sim.picmus_validation
```

```bash
nohup python3 -u -m us_sim.picmus_validation > ~/picmus.log 2>&1 &
tail -f ~/picmus.log             # Ctrl+C ends only this display
```

**Step 4: analysis (seconds).**

```powershell
python -m us_sim.picmus_analysis data\ml_beamforming\picmus-v1 `
  --noise-check data\ml_beamforming\noise-check-v1
```

```bash
python3 -m us_sim.picmus_analysis data/ml_beamforming/picmus-v1 \
  --noise-check data/ml_beamforming/noise-check-v1
```

| Section of the analysis | Question |
|---|---|
| 1. Image quality (gate) | Are widths and contrast close enough to the published values? |
| 2. Geometry (gate) | Are points and wires at the right places? |
| 3. gCNR and KS distance | How well do the cysts separate, with and without our receive filter? |
| 4. Channel noise | What is the per-channel SNR at both cysts, how uncertain is it, and is it reliable? |

The headings of sections 1 and 2 say "pass" or "FAIL".

| File | Content |
|---|---|
| `arrays.npz` | 24 envelope images of 387 x 609 pixels, called `<file>.<published or filtered>.<angles>` |
| `results.json` | The noise measurements: powers, their standard errors, and the SNR by both methods |
| `manifest.json` | Run version, git commit, options, software versions, checksums of the PICMUS files and of the results |
| `analysis.md`, `analysis.json` | The tables (read these first), and every number in them |

## 7. README figure and examples

These commands take less than a minute and write nothing under `data/`.

| Command | What it does | Needs |
|---|---|---|
| `picmus_figure.py` | Draws `docs/figures/picmus_angles.png` from the recorded images | The run `picmus-v1` (section 6) |
| `first_image.py` | Simulates, forms and measures an image, and saves `first_image.png` | – |
| `my_beamformer.py` | Scores a simple beamformer beside our DAS, on simulated data | – |
| `my_beamformer.py --picmus` | The same on the real phantom | The download (section 4) |

```powershell
python examples\picmus_figure.py data\ml_beamforming\picmus-v1
python examples\first_image.py
python examples\my_beamformer.py
python examples\my_beamformer.py --picmus data\picmus
```

```bash
python3 examples/picmus_figure.py data/ml_beamforming/picmus-v1
python3 examples/first_image.py
python3 examples/my_beamformer.py
python3 examples/my_beamformer.py --picmus data/picmus
```

`--seed N` gives `my_beamformer.py` another simulated phantom. Tune a beamformer only on simulated data.

## 8. Fixed-point DAS

| Item | Value |
|---|---|
| Why | An FPGA calculates with whole numbers. The study finds the shortest ones that still give the same image |
| Reference | Floating-point DAS on the same recording. Limits: contrast 0.5 dB, widths 2%, gCNR 0.01, KS distance 0.01 |
| Chooses on | 8 simulated phantoms at 1 and 11 angles, checked at 75 |
| Tests on | 8 other simulated phantoms, without and with noise. Then PICMUS, once |
| Rules | Fixed before the run, see the [plan](FIXED_POINT_DAS_PLAN.md) |

**Step 1: check the code (one minute).**

```powershell
python -m pytest tests/test_fixed_point.py tests/test_fixed_point_study.py -q
python -m us_sim.fixed_point_study --help
```

```bash
python3 -m pytest tests/test_fixed_point.py tests/test_fixed_point_study.py -q
python3 -m us_sim.fixed_point_study --help
```

**Step 2: quick run (1 to 2 minutes).** One phantom and few values, written to `fixed-point-study-quick`.

```powershell
python -m us_sim.fixed_point_study --quick
```

```bash
python3 -m us_sim.fixed_point_study --quick
```

**Step 3: the study (15 to 25 minutes).** Written to `fixed-point-study-v1`. It does not need PICMUS. While
it runs, its checkpoint folder holds about 500 MB of recordings. After a stop, add `--resume`.

```powershell
python -m us_sim.fixed_point_study
```

```bash
nohup python3 -u -m us_sim.fixed_point_study > ~/fixed-point-study.log 2>&1 &
tail -f ~/fixed-point-study.log  # Ctrl+C ends only this display
```

**Step 4: analysis (seconds).**

```powershell
python -m us_sim.fixed_point_analysis data\ml_beamforming\fixed-point-study-v1
```

```bash
python3 -m us_sim.fixed_point_analysis data/ml_beamforming/fixed-point-study-v1
```

| Section of the analysis | Question |
|---|---|
| 1. One setting at a time | What does every word length cost alone, and what does the depth gain save? |
| 2. All together | How was the combination found? |
| 3. The chosen format | Which word lengths, operations and memory follow from it? |

**Step 5: fix the formats.** The file `format.json` of the run is copied to
`src/us_sim/fixed_point_format.json` and committed. From now on nothing is chosen any more. Then the test
vectors are written and committed (seconds):

```powershell
Copy-Item data\ml_beamforming\fixed-point-study-v1\format.json src\us_sim\fixed_point_format.json
python -m us_sim.fixed_point_vectors
```

```bash
cp data/ml_beamforming/fixed-point-study-v1/format.json src/us_sim/fixed_point_format.json
python3 -m us_sim.fixed_point_vectors
```

**Step 6: quick run of the confirmation (half a minute).** One simulated phantom, written to
`fixed-point-confirm-quick`. It never opens PICMUS.

```powershell
python -m us_sim.fixed_point_confirm --quick
```

```bash
python3 -m us_sim.fixed_point_confirm --quick
```

**Step 7: the confirmation (10 to 15 minutes), once.** Written to `fixed-point-confirm-v1`. It needs the
download (section 4) and the format file of step 5. After a stop, add `--resume`. If the test on simulated
phantoms fails, PICMUS stays closed. No result changes the formats.

```powershell
python -m us_sim.fixed_point_confirm
python -m us_sim.fixed_point_analysis data\ml_beamforming\fixed-point-confirm-v1
```

```bash
nohup python3 -u -m us_sim.fixed_point_confirm > ~/fixed-point-confirm.log 2>&1 &
tail -f ~/fixed-point-confirm.log  # Ctrl+C ends only this display
python3 -m us_sim.fixed_point_analysis data/ml_beamforming/fixed-point-confirm-v1
```

The headings of its analysis say "pass" or "FAIL".

| File | Content |
|---|---|
| `results.json` | Study: every round of the search with the changes of all scores, and the chosen format. Confirmation: the changes for every phantom and every PICMUS file |
| `format.json` | Only from the study: the chosen format with all tables as whole numbers, and a checksum |
| `manifest.json` | Run version, git commit, phantoms, limits, software versions, checksums |
| `analysis.md`, `analysis.json` | The tables (read these first), and every number in them |
