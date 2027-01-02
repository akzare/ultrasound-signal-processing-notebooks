# Ultrasound Signal Processing Notebooks

From a transmitted pulse to B-mode, Doppler, M-mode, volume imaging and an int8 detection network,
with a small tested library underneath. The notebooks use only simulated data.

![B-mode and colour-flow images produced by the library](docs/figures/overview.png)

> Educational material. Not a medical device and compared with measured data only for delay-and-sum, on one
> phantom ([result](docs/VALIDATION.md)).

## Notebooks

| # | Notebook | What you will see |
|---|---|---|
| 01 | [Acoustics and pulse-echo](notebooks/01_acoustics_and_pulse_echo.ipynb) | Pulse, delays as phase ramps, attenuation and centre-frequency downshift |
| 02 | [Array beamforming](notebooks/02_array_beamforming.ipynb) | Why the delay sign matters, measured SNR gain, point-spread function |
| 03 | [B-mode imaging](notebooks/03_bmode_imaging.ipynb) | Cyst phantom, envelope, log compression, compounding, contrast and gCNR |
| 04 | [Doppler](notebooks/04_doppler.ipynb) | Aliasing, angle error, spectrogram, colour flow from moving scatterers |
| 05 | [M-mode and volume imaging](notebooks/05_mmode_and_volume.ipynb) | Moving wall; 3-D focusing with a matrix array |
| 06 | [On-device anomaly detection](notebooks/06_on_device_anomaly_detection.ipynb) | Classical baseline, tiny U-Net, TFLite int8 |

## Some measured results

| Result | Value |
|---|---|
| SNR gain of 64-element delay-and-sum | 18 dB (`10 log10 N`, not `20 log10 N`) |
| Lateral −6 dB width at f/1, 5 MHz | 0.64 mm |
| Colour flow, median axial velocity | 0.166 m/s estimated, 0.175 m/s true |
| Lesion segmentation Dice (synthetic test set) | U-Net 0.85, classical baseline 0.71 |
| Model size, float32 to int8 | 128 kB to 47 kB, same Dice |

Network numbers vary slightly between machines.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[notebooks]"
jupyter lab notebooks                # install jupyterlab, or open in VS Code
```

Notebook 06 also needs TensorFlow: `pip install -e ".[deep,notebooks]"`.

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

## Tests

```bash
pip install -e ".[dev,notebooks,data,deep]"
pytest                               # unit tests and every notebook
python scripts/mutation_check.py     # checks that the tests catch planted bugs
```

## Layout

```text
src/us_sim/    building blocks: acoustics, probe, simulate, beamform, image, doppler, flow,
               lesions, deep, channel_noise, picmus;
               commands: gcnr_bias, noise_check and picmus_validation, each with an _analysis
               tool, and fetch_picmus (download); runs and checkpoint store their results
notebooks/     the six notebooks, with outputs
tests/         unit tests and notebook execution
docs/          validation, model and limits, provenance, migration guide
data/          downloaded data and results of the measuring commands, never committed
legacy/        the original notebook, unmodified
```

## Documentation

- [What was wrong in the original, and where its content went](docs/MIGRATION_GUIDE.md)
- [What is checked, and how](docs/VALIDATION.md)
- [Assumptions and limits](docs/MODEL_AND_LIMITS.md)
- [How the algorithms work](docs/design_doc/ML_BEAMFORMING_ALGORITHM_AND_MODEL.md)
- [Commands that collect and analyze data](docs/design_doc/ML_BEAMFORMING_COMMANDS.md)
- [Provenance](docs/PROVENANCE.md) and [legacy material](docs/legacy_notes.md)

## Licence

See [LICENSE.md](LICENSE.md): educational and non-commercial use.
