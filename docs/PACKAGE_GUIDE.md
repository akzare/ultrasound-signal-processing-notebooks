# Package guide

The package `us_sim` holds the building blocks behind the [README](../README.md) and the notebooks. It needs
only NumPy and SciPy.

- [Quick start](#quick-start)
- [Modules](#modules)
- [Examples](#examples)
- [Results of the notebooks](#results-of-the-notebooks)
- [Tests](#tests)
- [Project layout](#project-layout)

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
python -m pip install -e ".[notebooks]"    # matplotlib and what the notebooks need
```

One echo from simulation to image:

```python
import numpy as np
from us_sim import beamform, image, probe, simulate

elements = probe.linear_array(64, 0.3e-3)
rf = simulate.channel_data(elements, [0, 0, 0.02], 1.0, fs=40e6, n_samples=2048, f0=5e6)
x, z = np.linspace(-3e-3, 3e-3, 121), np.linspace(0.018, 0.022, 161)
envelope = np.abs(beamform.das(rf, elements, beamform.pixel_grid(x, z), fs=40e6))
picture = image.log_compress(envelope, 50)
iz, ix = np.unravel_index(envelope.argmax(), envelope.shape)
print(f"target found at x={x[ix]*1e3:.2f} mm, z={z[iz]*1e3:.2f} mm")
```

The code uses metres, seconds, hertz and radians.

## Modules

| Area | Modules |
|---|---|
| Waves, loss and the pulse | `acoustics` |
| Arrays and plane-wave timing | `probe` |
| Simulated channel data and phantoms | `simulate` |
| Delay-and-sum and compounding | `beamform` |
| Display and image scores | `image` |
| Scoring another beamformer | `beamformer_score` |
| Doppler and colour flow | `doppler`, `flow` |
| Lesion images and the U-Net | `lesions`, `deep` |
| PICMUS: download, loader and scores | `fetch_picmus`, `picmus` |
| Noise on single channels | `channel_noise` |
| Delay-and-sum in whole numbers (in progress) | `fixed_point`, `fixed_point_vectors` |
| Measuring commands, each with an analysis tool | `gcnr_bias`, `noise_check`, `picmus_validation`; `gcnr_bias_analysis`, `noise_check_analysis`, `picmus_analysis` |
| The same for whole numbers (in progress) | `fixed_point_study`, `fixed_point_confirm`; `fixed_point_analysis` |
| Result folders and resuming | `runs`, `checkpoint` |

The [commands document](design_doc/ML_BEAMFORMING_COMMANDS.md) explains the measuring commands. The
[algorithms document](design_doc/ML_BEAMFORMING_ALGORITHM_AND_MODEL.md) explains what the modules calculate.

## Examples

| Script in [examples/](../examples/) | What it does |
|---|---|
| `first_image.py` | Simulates 11 plane waves, forms the image and measures it (about 20 seconds) |
| `my_beamformer.py` | Scores a simple beamformer beside ours. Replace it with your own |
| `picmus_figure.py` | The README figure, from the recorded run `picmus-v1` |
| `overview_figure.py` | The figure below |

## Results of the notebooks

![B-mode and colour-flow images of the notebooks](figures/overview.png)

*Simulated data. Drawn by `python examples/overview_figure.py`.*

| Result | Value |
|---|---|
| SNR gain of 64-element delay-and-sum | 18 dB (`10 log10 N`, not `20 log10 N`) |
| Lateral −6 dB width at f/1, 5 MHz | 0.64 mm |
| Colour flow, median axial velocity | 0.166 m/s estimated, 0.175 m/s true |
| Lesion segmentation Dice (synthetic test set) | U-Net 0.85, classical baseline 0.71 |
| Model size, float32 to int8 | 128 kB to 47 kB, same Dice |

Network numbers vary slightly between machines. The lesions are drawn by the code, so the scores say nothing
about real ones.

## Tests

```bash
python -m pip install -e ".[dev,notebooks,data,deep]"
python -m pytest -q                  # unit tests, examples and every notebook
python scripts/mutation_check.py     # checks that the tests catch planted bugs
```

[VALIDATION.md](VALIDATION.md) lists what is checked and how.

## Project layout

```text
src/us_sim/    the package
examples/      scripts that print or draw something
notebooks/     the six notebooks, with outputs
tests/         unit tests, examples and notebook execution
scripts/       the check with planted bugs
docs/          results, limits, algorithms, commands and plans
data/          downloaded data and results of the measuring commands, never committed
legacy/        the original notebook, unmodified
```
