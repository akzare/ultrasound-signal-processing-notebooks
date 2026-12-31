# Validation

## Checks in the test suite

| Area | Check |
|---|---|
| Attenuation | dB and Np/m values worked by hand; echo amplitude matches the path loss |
| Pulse and echo | Requested bandwidth; frequency-domain echo equals the analytic delayed pulse; no wrap-around |
| Simulator | Arrival time equals the geometric round trip |
| Beamforming | Point targets appear at their true position, including steered transmits |
| Beamforming options | Without them, every bit is as before; finer sampling against the exactly delayed pulse; windows against SciPy; receive filter against its design; width of a point against the Fourier transform of the window |
| SNR | Measured delay-and-sum gain matches `10 log10 N` |
| gCNR and KS distance | Within 0.02 of the exact value for speckle; unchanged by log, square and power laws; bias in small regions as listed below |
| Channel noise | The per-channel SNR of a tone in white noise; both measuring methods find a known noise within 0.7 dB, also with time-gain compensation; uneven gains and small delays are not counted as noise |
| PICMUS stage | The download continues after an interruption and refuses a wrong checksum (local test server); loader, scores and gate limits on small synthetic files and images |
| Results on disk | A stopped run continues with the same results; other settings, changed files and existing folders are refused |
| Doppler | Velocity round trip, aliasing, wall filter, and the full chain for both flow directions |
| Independent references | Steered wave and its loss against a sum of small sources; channel data against a direct sum of echoes; delay-and-sum against the exact pulse; echo with loss against its closed form; wall filter and spectrogram against NumPy and SciPy |
| Network | float32 and int8 TFLite outputs against Keras on a small model |
| Notebooks | All six execute from a clean kernel |

`scripts/mutation_check.py` plants 69 bugs; all are caught. It does not cover `deep.py`.

## gCNR in small regions

`gcnr` and `ks_distance` score how well two regions separate, from 0 to 1. Both read too high when a
region holds few independent speckle cells. One cell is the area over which speckle stays
correlated, roughly the lateral times the axial -6 dB width of a point target.

Mean score minus exact value, as gCNR / KS distance. Both regions hold the same number of cells:

| Contrast | Exact value | 16 cells | 30 cells | 60 cells |
|---|---|---|---|---|
| 0 dB | 0.00 | +0.18 / +0.14 | +0.14 / +0.11 | +0.10 / +0.08 |
| 3 dB | 0.25 | +0.05 / +0.03 | +0.02 / +0.02 | +0.01 / +0.01 |
| 6 dB | 0.47 | +0.02 / +0.02 | +0.01 / +0.01 | +0.01 / +0.01 |
| 10 dB | 0.70 | +0.01 / +0.02 | +0.01 / +0.01 | +0.00 / +0.01 |
| 20 dB | 0.95 | +0.00 / +0.01 | -0.01 / +0.01 | -0.01 / +0.00 |

Each entry is the mean of 2,000 pairs of simulated speckle discs with 57 pixels per cell; the standard
error is at most 0.003. A single pair scatters much more: with 16 cells, by about 0.10 (standard
deviation) at 6 dB and 0.02 at 20 dB.

Coarse sampling makes it worse, above all for gCNR. Two identical regions of 16 cells, exact value 0:

| Pixels per cell | 1 | 4 | 14 | 57 | 226 |
|---|---|---|---|---|---|
| gCNR | 0.94 | 0.39 | 0.25 | 0.18 | 0.17 |
| KS distance | 0.28 | 0.19 | 0.15 | 0.14 | 0.14 |

Both tables come from the run `gcnr-bias-v1` (seed 0); the
[commands](design_doc/ML_BEAMFORMING_COMMANDS.md#3-gcnr-bias-in-small-regions) repeat it. Two further
checks were run once: a background with four times as many cells lowers the 0 dB row by about a fifth,
and images from `us_sim` (1 angle, 38 pixels per cell) show the same bias within 0.02.

What follows for comparisons:

- Compare two images only at the same number of cells and pixels per region. Smoothing leaves fewer
  cells, so the bias alone raises the score of a weak lesion.
- For a weak lesion, also report the score of two background regions of the same size. It is not zero.
- For strong contrast, the 30 rank bins read up to 0.012 too low, because the best threshold falls
  inside a bin. The KS distance has no such step, and it is the safer score in small regions.

## Code audit, December 2026

Every signal-processing step was compared with a reference that shares no code with it. The comparisons
now run as `tests/test_references.py`. They found two defects, both fixed:

| Defect | Effect |
|---|---|
| `channel_data` calculated the loss of a steered wave over the wrong path | Echoes up to 0.5 dB too strong or too weak at 9 degrees. Notebook 03 at 7 angles: contrast -33.05 dB before, -33.01 dB after; gCNR 0.978 both times |
| `das` without an f-number ignored the corners of a matrix array | 32 of the 64 elements of an 8 x 8 array were used. No notebook does this |

Checked once, no defect found:

- Colour flow is 2 to 6 % below the velocity expected from the geometry, at vessel tilts of 20 to 60
  degrees.
- Lesion images: labels and masks match the content, two thirds of the lesions are darker as intended
  (4,000 images), and no image repeats across the three sets of notebook 06.

Two properties of the simulated data are limits, not defects: sparse speckle and linear interpolation.
[MODEL_AND_LIMITS.md](MODEL_AND_LIMITS.md) gives the numbers.

## Not validated

- **Measured data:** the comparison with the PICMUS phantom data is ready but has not been run yet. The
  [commands](design_doc/ML_BEAMFORMING_COMMANDS.md#6-picmus-validation) are there, and the
  [gates](design_doc/ML_BEAMFORMING_PROPOSAL.md#u1-does-our-das-work-on-data-we-did-not-generate) are fixed.
- **Other simulators:** no comparison with an established one such as Field II or k-Wave.
- **Hardware:** no target.
- **Network:** evaluated only on the synthetic generator.
