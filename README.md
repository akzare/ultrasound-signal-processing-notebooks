# Ultrasound Beamforming Lab: plane-wave imaging in Python, checked on real phantom data

[![Tests](https://github.com/akzare/ultrasound-signal-processing-notebooks/actions/workflows/tests.yml/badge.svg)](https://github.com/akzare/ultrasound-signal-processing-notebooks/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](pyproject.toml)

**How many transmissions does a sharp ultrasound image need? On the PICMUS phantom, 11 steering angles
gave the same lateral resolution as 75 (0.56 and 0.58 mm); 75 added only contrast.** Our widths and
contrast agree with published values, within limits that were fixed in advance.

In plane-wave imaging, a probe sends one flat wave and records the echoes on 128 small elements.
*Beamforming* turns these recordings into an image. One wave gives a blurry image. Adding up waves from
several directions, the *steering angles*, makes it better.

![Images of the PICMUS phantom at 1, 11 and 75 steering angles. Lateral width 0.90, 0.56 and 0.58 mm; gCNR 0.85, 0.93 and 0.96.](docs/figures/picmus_angles.png)

*Our images of the real PICMUS phantom, all on the same brightness scale. PICMUS is a public set of
ultrasound recordings. Its phantom is a block that imitates tissue, with thin wires and dark cysts inside.
Data: H. Liebgott et al., [Plane-Wave Imaging Challenge in Medical
Ultrasound](https://doi.org/10.1109/ULTSYM.2016.7728908), IEEE IUS 2016.*

- **Lateral width** (the lateral resolution): how wide a thin wire appears sideways, at half its brightness.
  Smaller is sharper. Mean of seven wires; three are shown.
- **gCNR** (generalized contrast-to-noise ratio): how well a cyst separates from its surroundings, from 0
  (not at all) to 1 (completely). Mean of both cysts.

## Three practical results

1. **Use 11 angles for sharpness, more only for contrast.** From 1 to 11 angles, the lateral width improves
   from 0.90 to 0.56 mm. From 11 to 75, only the contrast rises: gCNR from 0.93 to 0.96.
2. **gCNR overstates small regions.** Ultrasound images are grainy, and one grain is a *speckle cell*. Two
   identical regions of 16 speckle cells score 0.18 instead of 0. From 6 dB contrast on (a factor of 2), the
   error is at most 0.02.
3. **Do not read the noise of the PICMUS phantom data from a quiet frequency band.** The data was filtered
   before publication. Two ways to measure the noise differ by 14 dB at 42.5 mm depth.

[VALIDATION.md](docs/VALIDATION.md) shows how each number was measured.

## Try it

With Python 3.10 or newer:

```bash
git clone https://github.com/akzare/ultrasound-signal-processing-notebooks.git
cd ultrasound-signal-processing-notebooks
python -m pip install -e ".[notebooks]"
python examples/first_image.py
```

The last command needs no download. It simulates 11 waves in a phantom with two cysts and five single
points, and saves the images as `first_image.png`. On a laptop with 4 cores it printed:

```text
Simulating 11 plane waves, received by 128 elements ...
Forming the images with 1 and 11 steering angles ...

                       1 angle   11 angles
Lateral width, mm         0.74        0.48
gCNR                      0.91        0.99

Wrote first_image.png. Done in 16 s.
```

## Test your own beamformer

Write one function and score it:

```python
from us_sim import beamformer_score

def my_beamformer(rf, elements, angle, fs, c, pixels):
    # rf: recorded signals (elements, samples); sample 0 is when the wave passes the array centre
    # elements, pixels: positions x, y, z in m, one row each; z is the depth
    # angle: steering angle in rad; fs: sampling rate in Hz; c: speed of sound in m/s
    values = ...   # your method here
    return values  # one complex number per pixel

print(beamformer_score.format_scores(beamformer_score.score_beamformer(my_beamformer)))
```

It is called once per wave. The result appears beside our *delay-and-sum* (DAS), the standard method: shift
every signal by its travel time, then add them up. [`examples/my_beamformer.py`](examples/my_beamformer.py)
scores a simpler DAS that always uses all 128 elements:

```text
Simulated phantom, seed 0              1 angle           11 angles
                               yours   our DAS     yours   our DAS
Lateral width, mm               0.32      0.74      0.29      0.48
Axial width, mm                 0.39      0.40      0.40      0.40
CNR, dB                         9.19     10.22     13.32     13.67
gCNR                            0.88      0.91      0.98      0.99
KS distance                     0.88      0.91      0.98      0.99

Smaller widths are sharper. CNR, gCNR and KS distance: higher is better.
Done in 14 s.
```

The axial width is the width in depth. CNR (contrast-to-noise ratio) and KS distance
(Kolmogorov-Smirnov) are two other contrast scores.

**A gain in simulation can vanish on a real phantom.** In the simulation, this example is much sharper. On
the PICMUS phantom it is worse than our DAS: 0.60 against 0.56 mm at 11 angles, and gCNR 0.80 against 0.93.
To test yours there:

```bash
python -m pip install -e ".[data]"
python -m us_sim.fetch_picmus                            # once, 323 MB
python examples/my_beamformer.py --picmus data/picmus
```

**Please tune on the simulation, never on PICMUS.** PICMUS has only one phantom. A method tuned on it says
little about other data. `--seed 1` gives another simulated phantom.

## Notebooks

Six tested notebooks teach the basics with simulated data:

| # | Notebook | What it shows |
|---|---|---|
| 1 | [Acoustics and pulse-echo](notebooks/01_acoustics_and_pulse_echo.ipynb) | Pulse, delay, loss in tissue |
| 2 | [Array beamforming](notebooks/02_array_beamforming.ipynb) | Why the sign of a delay matters, and what 64 elements gain |
| 3 | [B-mode imaging](notebooks/03_bmode_imaging.ipynb) | From echoes to a grey image, and its contrast |
| 4 | [Doppler](notebooks/04_doppler.ipynb) | Blood flow in colour, and its errors |
| 5 | [M-mode and volume imaging](notebooks/05_mmode_and_volume.ipynb) | A moving wall; focusing in 3-D |
| 6 | [On-device anomaly detection](notebooks/06_on_device_anomaly_detection.ipynb) | A small neural network against a classical method, on drawn lesions |

Notebook 6 also needs TensorFlow: `python -m pip install -e ".[notebooks,deep]"`.

## Learn more

| Document | What it explains |
|---|---|
| [Validation](docs/VALIDATION.md) | Every result, and how the code is checked |
| [Algorithms and models](docs/design_doc/ML_BEAMFORMING_ALGORITHM_AND_MODEL.md) | How each step works |
| [Model and limits](docs/MODEL_AND_LIMITS.md) | What the simulator leaves out |
| [Commands](docs/design_doc/ML_BEAMFORMING_COMMANDS.md) | Every data run, for Windows PowerShell and Linux |
| [Package guide](docs/PACKAGE_GUIDE.md) | Modules, examples, tests and project layout |
| [Proposal](docs/design_doc/ML_BEAMFORMING_PROPOSAL.md) | Plans and decisions. DAS with whole numbers only (fixed point) is in progress |
| [Migration guide](docs/MIGRATION_GUIDE.md) | What was wrong in the original notebook |

## Limits

- **One real phantom.** Only DAS was compared with measured data, and only on PICMUS.
- **The wire positions failed their test.** They lie up to 0.49 mm from the positions that PICMUS lists. The
  cause is unknown.
- **The noise level of the phantom data is not reliable,** so we do not state one.
- **No comparison with another simulator,** such as Field II or k-Wave.
- **No learned beamformer was tested.**
- **Not a medical device.** There is no patient data here.

## License and citation

- The code and the documents are under the [MIT License](LICENSE). The PICMUS data is not included; please
  cite its paper if you use it.
- To cite this work, use [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button reads it).
The code and the documents are under the [MIT License](LICENSE).
