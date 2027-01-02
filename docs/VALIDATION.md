# Validation

## Checks in the test suite

| Area | Check |
|---|---|
| Attenuation | dB and Np/m values worked by hand; echo amplitude matches the path loss |
| Pulse and echo | Requested bandwidth; frequency-domain echo equals the analytic delayed pulse; no wrap-around |
| Simulator | Arrival time equals the geometric round trip; the fast way agrees with a direct sum of echoes |
| Beamforming | Point targets appear at their true position, including steered transmits |
| Beamforming options | Without them, every bit is as before; finer sampling against the exactly delayed pulse; windows against SciPy; receive filter against its design; width of a point against the Fourier transform of the window |
| SNR | Measured delay-and-sum gain matches `10 log10 N` |
| gCNR and KS distance | Within 0.02 of the exact value for speckle; unchanged by log, square and power laws; bias in small regions as listed below |
| Channel noise | The per-channel SNR of a tone in white noise; both measuring methods find a known noise within 0.7 dB, also with time-gain compensation; uneven gains and small delays are not counted as noise |
| PICMUS stage | The download continues after an interruption and refuses a wrong checksum (local test server); loader, scores and gate limits on small synthetic files and images |
| Scoring other beamformers | What the function receives; scores of a drawn image with known widths and contrast; our DAS, passed in as somebody else's function, reproduces its recorded scores |
| DAS in whole numbers | Two models that share no code agree at every step; rounding, saturation and the integer square root by hand; the filter for I and Q against the exact pulse; every number fits its word at the corners of the image and for the largest possible samples; noise of the delay step and of the sample bits within 1 dB of the textbook value; very fine words within 0.05 dB and 0.2% of floating-point DAS |
| Search for word lengths | The rule on a worked example, step by step; every limit passes exactly at its value; a stopped search ends with the same choice; PICMUS stays closed in quick runs and after a failed test |
| Examples | The scripts print the numbers that the README shows |
| Results on disk | A stopped run continues with the same results; other settings, changed files and existing folders are refused |
| Doppler | Velocity round trip, aliasing, wall filter, and the full chain for both flow directions |
| Independent references | Steered wave and its loss against a sum of small sources; channel data against a direct sum of echoes; delay-and-sum against the exact pulse; echo with loss against its closed form; wall filter and spectrogram against NumPy and SciPy |
| Network | float32 and int8 TFLite outputs against Keras on a small model |
| Notebooks | All six execute from a clean kernel |

`scripts/mutation_check.py` plants 120 bugs; all are caught. It does not cover `deep.py`.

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

## DAS on measured data: PICMUS (stage U1, 2027-01-01)

Runs `noise-check-v1` and `picmus-v1`, code `040c55a`. The
[commands](design_doc/ML_BEAMFORMING_COMMANDS.md#6-picmus-validation) repeat them.

| Question | Result |
|---|---|
| Image quality (gate) | **Pass**, all 18 values. Widths within 4% of the published ones, contrast-to-noise ratio (CNR) within 0.3 dB, with one exception: the phantom at 75 angles passes by only 0.01 dB (12.99 dB against 12.00 dB, limit 1 dB) |
| Geometry of simulated points (gate) | **Pass**: 0.15 wavelengths, limit 0.5 |
| Geometry of the phantom's wires (gate) | **Fail**: 1.5 to 1.7 wavelengths (up to 0.49 mm) from the PICMUS list, limit 1.0 |
| Spacing of the phantom's wires (only reported) | Up to 0.83 mm from the 10 mm of the data sheet. The PICMUS list itself misses it by up to 0.69 mm. Our spacing agrees with the list within 0.15 mm |
| Per-channel SNR of the phantom | **Not reliable** at either cyst |

Ours / published ([Goudarzi et al. 2020](https://arxiv.org/abs/2012.00151)), for the phantom. Every value is
the mean over the seven wires or both cysts. The limits were fixed before the run: widths within 10%, CNR
within 1 dB.

| Phantom | 1 angle | 11 angles | 75 angles |
|---|---|---|---|
| Lateral width, mm | 0.90 / 0.88 | 0.56 / 0.54 | 0.58 / 0.56 |
| Axial width, mm | 0.58 / 0.57 | 0.57 / 0.56 | 0.57 / 0.56 |
| CNR, dB | 8.27 / 8.15 | 11.36 / 11.25 | 12.99 / 12.00 |

So 11 angles give the same lateral width as 75. The additional angles improve only the contrast.

| gCNR, 1 / 11 / 75 angles | Ours, like the published images | Ours, with receive filter | Zhang et al. 2023 |
|---|---|---|---|
| Phantom | 0.85 / 0.93 / 0.96 | 0.84 / 0.93 / 0.95 | 0.87 / 0.94 / 0.95 |
| Simulated | 0.88 / 0.96 / 0.99 | 0.87 / 0.96 / 0.99 | 0.91 / 0.97 / 1.00 |

**More about the wires: found after the run, not part of the gate.** Most of the error is one common offset.
On average, our wires lie 0.21 mm to the side (towards negative x) and 0.28 mm shallower than listed:

| Largest wire error, in wavelengths | 1 angle | 11 angles | 75 angles |
|---|---|---|---|
| From the list (the gate, limit 1.0) | 1.67 | 1.51 | 1.51 |
| After removing the mean offset | 0.90 | 0.72 | 0.72 |

Four observations point away from our beamformer:

- The simulated points do not show this shift: their mean offset is 0.02 mm or less.
- The depth of the 15 mm cyst does not show it either: the cyst fits best within 0.1 mm of the listed depth.
- Echo arrival times read from the raw channels at 0 degrees, without any beamforming, give the same wire
  depths as our images within 0.05 mm.
- Each wire appears at the same place at every steering angle, within 0.1 mm.

The 42.5 mm cyst fits best about 0.3 mm deeper than listed (0.2 to 0.35 mm, depending on the fit), so its
shift has the opposite direction. **The cause is unknown, and the gate stays failed.**

**Why the noise is not reliable.** The two methods differ by 8 dB at 15 mm and by 14 dB at 42.5 mm:

| Depth of the cyst | Neighbouring elements | Quiet band |
|---|---|---|
| 15.05 mm | 14.4 dB | 22.0 dB |
| 42.55 mm | 17.4 dB | 31.3 dB |

- **Quiet band: not valid here.** The data were band-pass filtered before they were published. Below the
  pulse there is about 100 dB less than in it, so this band holds no noise. The noise level as in PR 1
  (0.445) uses the same band and is not valid either.
- **Neighbouring elements: a lower bound.** At small depths neighbours differ for reasons other than noise.
  The noise this method reports is 21 dB stronger at 15 mm than in the echo-free part, which is not plausible.
- **Later estimate, not part of the rule:** the SNR at 42.5 mm is probably at least about 24 dB. At the edge
  of the filter (7.1 to 7.6 MHz) the signal there is nearly random and 6 to 8 dB weaker than in the
  echo-free part, so the scanner probably amplified late echoes. **Assumption:** the noise at the filter
  edge changes with depth like the noise inside the band.

| Frequencies used for the estimate | Independent check | Our repeat |
|---|---|---|
| 7.1 to 7.6 MHz | 24 dB | 25 dB |
| 3.0 to 3.2 MHz, where echoes remain, so this is the weaker limit | 20 dB | 22 dB |

With the noise of the echo-free part at every depth, the PR 1 level would be 0.03 (5 to 50 mm), probably an
upper limit.

What follows: if U2a is done, it uses the one free noise level that its plan allows for this case.

**Noise check.** On simulated phantoms the neighbour method is right within 1 dB up to 25 dB at 15 mm and up
to 35 dB at 42.5 mm. The PR 1 noise levels 0.05 and 1.0 are 35.6 and 9.6 dB per channel. The simulated
phantoms did not include what makes neighbours differ in the real data.

## Scores of another beamformer

`us_sim.beamformer_score` compares any beamformer with our DAS. `examples/my_beamformer.py` uses it for a
simpler DAS, with all 128 elements at every depth and equal weights. Recorded on 2027-01-01, as our DAS /
the example:

| Score | Simulated, 1 angle | Simulated, 11 angles | PICMUS phantom, 1 angle | PICMUS phantom, 11 angles |
|---|---|---|---|---|
| Lateral width, mm | 0.74 / 0.32 | 0.48 / 0.29 | 0.90 / 1.19 | 0.56 / 0.60 |
| Axial width, mm | 0.40 / 0.39 | 0.40 / 0.40 | 0.58 / 0.59 | 0.57 / 0.59 |
| CNR, dB | 10.22 / 9.19 | 13.67 / 13.32 | 8.27 / 4.74 | 11.36 / 7.94 |
| gCNR | 0.91 / 0.88 | 0.99 / 0.98 | 0.85 / 0.66 | 0.93 / 0.80 |
| KS distance | 0.91 / 0.88 | 0.99 / 0.98 | 0.85 / 0.66 | 0.94 / 0.81 |

- **The simulation did not predict the phantom.** The example is much sharper there, but on the phantom it is
  worse in every score. Why was not examined. A gain in simulation needs a check on measured data.
- **Chance:** over five simulated phantoms (seeds 0 to 4), the scores of our DAS vary by at most 0.005 mm,
  0.5 dB, 0.013 (gCNR) and 0.016 (KS distance). A small gain needs several seeds.
- The example was run once on PICMUS and not changed afterwards.

## Not validated

- **Measured data:** only DAS, on one phantom. Its absolute geometry and its noise level are not confirmed.
- **Other simulators:** no comparison with an established one such as Field II or k-Wave.
- **Hardware:** no target.
- **Network:** evaluated only on the synthetic generator.
