# Validation

## Checks in the test suite

| Area | Check |
|---|---|
| Attenuation | dB and Np/m values worked by hand; echo amplitude matches the path loss |
| Pulse and echo | Requested bandwidth; frequency-domain echo equals the analytic delayed pulse; no wrap-around |
| Simulator | Arrival time equals the geometric round trip |
| Beamforming | Point targets appear at their true position, including steered transmits |
| SNR | Measured delay-and-sum gain matches `10 log10 N` |
| gCNR and KS distance | Within 0.02 of the exact value for speckle; unchanged by log, square and power laws; bias in small regions as listed below |
| Doppler | Velocity round trip, aliasing, wall filter, and the full chain for both flow directions |
| Network | float32 and int8 TFLite outputs against Keras on a small model |
| Notebooks | All six execute from a clean kernel |

`scripts/mutation_check.py` plants 31 bugs; all are caught. It does not cover `deep.py`.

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

## Not validated

No comparison with measured data or with an established simulator such as Field II or k-Wave. No
hardware target. The network is evaluated only on the synthetic generator.
