# Plane-wave beamforming: algorithms and models

**Status, 2026-12-30.** The simulator, the beamformer and the image scores are implemented and checked. The
comparison with better receive weights and the learned method are planned, not built. Everything here is a
software simulation, not measured hardware and not a medical device.

## 1. The problem

A plane-wave scanner sends one broad wave and records its echoes on every element of the array. One
transmission gives an image at a very high frame rate, but with weak contrast. Averaging the images of
several steered waves (compounding) helps, and costs frame rate.

The question of this project: **with few transmissions, how much better can the receive side do, and does
that need machine learning?**

```mermaid
flowchart LR
    TX["Transmit<br/>1 to 15 steered<br/>plane waves"] --> T["Tissue<br/>speckle, cyst, points"]
    T --> E["Echoes on<br/>64 elements"]
    E --> B["Beamformer<br/>delays and weights"]
    B --> I["Envelope image"]
    I --> S["Score<br/>gCNR, KS distance,<br/>contrast, width"]
```

## 2. Words used here

| Word | Meaning |
|---|---|
| Channel data | The recorded signal of every element, before any image is formed |
| Per-channel SNR | Speckle signal power divided by noise power on a single channel, in dB. The [proposal](ML_BEAMFORMING_PROPOSAL.md#noise-level-one-definition-for-simulation-and-phantom) has the exact definition |
| Delay-and-sum (DAS) | The standard beamformer: undo the travel times, then add up the elements |
| Receive weights, window | How much each element counts in that sum |
| f-number | Depth divided by the width of the active part of the array |
| Envelope | Brightness of a pixel before the display changes it |
| Speckle | The grainy texture that many small scatterers make |
| Speckle cell | One grain: the area over which speckle stays correlated |
| Speckle SNR | Mean of the envelope divided by its standard deviation. Ideal speckle has 1.91 |
| gCNR | How well a lesion separates from its background, from 0 (not at all) to 1 (completely) |
| KS distance | Kolmogorov-Smirnov distance: the same question with a single brightness threshold and no bins |

Units in the code: metres, seconds, hertz and radians.

## 3. What is implemented

### 3.1 Simulated channel data

[`simulate.channel_data`](../../src/us_sim/simulate.py) adds up one echo per scatterer and element:

```text
arrival = (x sin(angle) + z cos(angle)) / c  +  r / c          way down  +  way back
echo(t) = a x gain x exp(-(t - arrival)^2 / (2 sigma^2)) x cos(2 pi f0 (t - arrival))
gain    = exp(-alpha (z / cos(angle) + r)) x (1 cm / r) x directivity
```

| Symbol | Meaning | Value in notebook 03 |
|---|---|---|
| x, z | Position of the scatterer | 24 mm x 22 mm area, 8,531 scatterers |
| a | Its strength, drawn from a normal distribution | Two bright points have 15 |
| r | Its distance to the element | 64 elements, 0.3 mm apart |
| angle | Steering angle of the plane wave | 7 angles from -9 to 9 degrees |
| f0, sigma | Centre frequency and pulse length | 5 MHz, 125 ns (60 % bandwidth) |
| alpha | Loss at the centre frequency | 0.5 dB/cm/MHz |
| directivity | Weaker response of a wide element to echoes from the side | Off |

Noise is added afterwards. [MODEL_AND_LIMITS.md](../MODEL_AND_LIMITS.md) lists what is not modelled.

### 3.2 Delay-and-sum and compounding

[`beamform.das`](../../src/us_sim/beamform.py) forms each pixel on its own:

```mermaid
flowchart LR
    RF["Channel data"] --> H["Analytic signal<br/>(Hilbert transform)"]
    H --> D["Take each element's value<br/>at the pixel's arrival time"]
    D --> W["Multiply by<br/>the window"]
    W --> S["Add up, divide by<br/>the sum of weights"]
    S --> C["Compounding: average<br/>over the angles"]
    C --> A["Absolute value<br/>= envelope"]
```

```text
w = cos^2(pi u / 2) for u < 1, else 0                    (Hann window)
u = sideways distance from pixel to element / (z / (2 f-number))
```

- The arrival time is the formula of section 3.1 with the pixel in place of the scatterer.
- Values between two samples are interpolated linearly.
- The active part of the array grows with depth, so the f-number and the lateral resolution stay constant.
- Compounding averages the complex values, not the envelopes: true echoes add in phase, clutter does not.

### 3.3 Scores of an image

[`image.py`](../../src/us_sim/image.py) compares the pixels inside a lesion with a ring around it
(`cyst_regions`: up to 0.8 radii, and 1.2 to 1.8 radii).

```mermaid
flowchart LR
    P["Pixels of lesion<br/>and background"] --> R["Rank of every pixel<br/>from 0 darkest<br/>to 1 brightest"]
    R --> H["One histogram<br/>per region,<br/>30 equal rank bins"]
    H --> O["Overlap: sum of the<br/>smaller share per bin"]
    O --> G["gCNR = 1 - overlap"]
    P --> K["Largest gap between the<br/>shares below a threshold<br/>= KS distance"]
```

**Why ranks?** A rank depends only on the order of the pixels. Gain, log compression and gamma keep the
order, so they cannot change the score. The first version used equal-width bins of the envelope, and the
same image got different scores (notebook 03, 1 angle):

| Image shown as | Envelope | Squared | 4th power | Log, clipped at 30 dB |
|---|---|---|---|---|
| gCNR with equal-width bins (old) | 0.95 | 0.70 | 0.14 | 0.59 |
| gCNR with ranks (now) | 0.95 | 0.95 | 0.95 | 0.60 |

Clipping is different: it makes different pixels equal and removes information, so any score drops.

**Exact value.** For ideal speckle with an r times weaker echo power inside the lesion, both scores should be

```text
r^(-1 / (r - 1)) x (1 - 1 / r)
```

| Contrast, 10 log10(r) | 0 dB | 3 dB | 6 dB | 10 dB | 20 dB |
|---|---|---|---|---|---|
| Exact score | 0 | 0.25 | 0.47 | 0.70 | 0.95 |

Two more measures: `contrast_db` compares the mean levels, and `width_at` gives the -6 dB width of a point.

### 3.4 Bias of the scores in small regions

Two small regions differ by chance, and both scores count that as contrast.
[`gcnr_bias.py`](../../src/us_sim/gcnr_bias.py) measures how much, and
[`gcnr_bias_analysis.py`](../../src/us_sim/gcnr_bias_analysis.py) makes the tables:

```mermaid
flowchart LR
    N["Complex noise"] --> B["Gaussian blur<br/>= speckle"]
    B --> D["Two discs with<br/>N speckle cells"]
    D --> L["Make one darker<br/>by a known ratio r"]
    L --> S["Score the pair"]
    S -->|2,000 pairs| M["Mean score<br/>minus exact value<br/>= bias"]
```

### 3.5 The network of notebook 06

This is the only machine learning in the repository so far. It marks drawn blobs in synthetic images. It
does not form images and is not part of the beamforming plan.

```mermaid
flowchart LR
    I["Image<br/>64 x 64"] --> A["2 convolutions<br/>8 features"]
    A --> B["Half size<br/>16 features"]
    B --> C["Quarter size<br/>32 features"]
    C --> D["Half size<br/>16 features"]
    D --> E["Full size<br/>8 features"]
    E --> O["Lesion probability<br/>of every pixel"]
    B -.->|skip| D
    A -.->|skip| E
```

| Item | Value |
|---|---|
| Type | U-Net with 29,617 parameters, [`deep.build_unet`](../../src/us_sim/deep.py) |
| Data | [`lesions.make_dataset`](../../src/us_sim/lesions.py): 1,200 training, 200 validation and 400 test images, with separate seeds |
| Training | Binary cross-entropy, Adam with step 0.003, batches of 16, 15 epochs |
| Threshold | Chosen on the validation images |
| Baseline | Smoothed difference from the median brightness of each depth row |
| Test Dice | U-Net 0.85, baseline 0.71 |
| On the device | TensorFlow Lite int8: 47 kB instead of 128 kB, same Dice |

## 4. What is planned

The [proposal](ML_BEAMFORMING_PROPOSAL.md) has the details and gates. Nothing in this section is built.

**The ceiling (U2a).** In a simulation the statistics of the channel data are known. That gives the best
possible fixed receive weights without any training. If tuned DAS is already close to them, no fixed set of
weights can help, learned or not.

```mermaid
flowchart LR
    A["Development scatterers"] --> R["Covariance of the delayed channel<br/>data, inside and outside the lesion"]
    R --> E["Eigenvalue problem:<br/>weights with the largest<br/>power ratio"]
    E --> S["Score on other<br/>scatterers"]
    W["Tuned and smoothed DAS,<br/>same aperture, directivity and filter"] --> C{"KS distance at least<br/>0.05 higher?"}
    S --> C
```

| Method | Stage | Idea |
|---|---|---|
| Coherence factor, minimum variance, window selection | U2b, only if U2a passes | Classical weights that adapt to every pixel |
| Mix of eight classical windows, chosen by a network with 344 parameters | U3, not approved | Learned weights that cannot make a pixel brighter than the brightest window does |
| Fixed-point DAS | U4 | How few bits delays, samples and weights need |

## 5. Roadmap and status

```mermaid
flowchart LR
    P1["PR 1<br/>gCNR fix, audit"] --> U1["U1<br/>DAS on PICMUS"]
    U1 --> U2a["U2a<br/>ceiling"]
    U2a --> U2b["U2b<br/>adaptive methods"]
    U2b --> U3["U3<br/>learned method"]
    U1 --> U4["U4<br/>fixed point"]
    classDef done fill:#d4edda,stroke:#2e7d32,color:#000
    class P1 done
```

| Stage | Question | Gate | Status |
|---|---|---|---|
| PR 1 | Is gCNR correct? | Within 0.02 of the exact value, unchanged by the display | Done (2026-12-30) |
| U1 | Does our DAS work on data we did not generate? | Published PICMUS values | In work (approved 2026-12-31) |
| U2a | Is there room for better fixed receive weights? | KS distance of the ceiling at least 0.05 above the best DAS, gCNR beside it | Waits for the U1 report |
| U2b | Do classical adaptive methods already use the room? | The same rule with these methods included | – |
| U4 | How many bits does DAS need? | gCNR within 0.01 | – |
| U3 | Can a small network do better? | At least 0.03 gCNR above the best classical method | Not approved |

**History**

| Date | Step | What changed |
|---|---|---|
| 2026-12-29 | Refactor (PR #1) | The `us_sim` package, six notebooks and tests replace one notebook |
| 2026-12-30 | PR 1 of the proposal (GitHub #2) | Rank-based gCNR, KS distance, bias measurement, audit with two fixes, comments in all modules |
| 2026-12-31 | Decisions | The KS distance decides the U2a gate; the noise level is defined as per-channel SNR |

This document is updated after each stage.

## 6. Results so far

| Result | Value |
|---|---|
| Notebook 03, 1 angle | Contrast -25.6 dB, gCNR 0.95, KS distance 0.95 |
| Notebook 03, 7 angles | Contrast -33.0 dB, gCNR 0.98, KS distance 0.98 |
| Cyst of 2 mm radius, noise 0.05 of the echo rms, 1 / 3 / 5 / 15 angles | gCNR 0.90 / 0.94 / 0.95 / 0.95 |
| The same with noise equal to the echo rms | gCNR 0.40 / 0.56 / 0.63 / 0.80 |
| Bias with 16 / 30 / 60 speckle cells and no contrast | gCNR +0.18 / +0.14 / +0.10, KS distance +0.14 / +0.11 / +0.08 |
| Bias with 6 dB contrast or more | At most 0.02 |

**What this means**

- With clean data there is almost nothing left to gain in contrast. With strong noise the gap between 1 and
  15 angles is large, and most of it is missing signal energy.
- Weak lesions need care: with 16 speckle cells, two identical regions already score 0.18.
- The KS distance is the safer score in small regions. [VALIDATION.md](../VALIDATION.md) has all tables.

## 7. Files

| Part | File |
|---|---|
| Channel data and phantoms | [`simulate.py`](../../src/us_sim/simulate.py), [`probe.py`](../../src/us_sim/probe.py), [`acoustics.py`](../../src/us_sim/acoustics.py) |
| Beamformer | [`beamform.py`](../../src/us_sim/beamform.py) |
| Scores | [`image.py`](../../src/us_sim/image.py) |
| Bias: measurement and analysis | [`gcnr_bias.py`](../../src/us_sim/gcnr_bias.py), [`gcnr_bias_analysis.py`](../../src/us_sim/gcnr_bias_analysis.py) |
| Lesion images and network | [`lesions.py`](../../src/us_sim/lesions.py), [`deep.py`](../../src/us_sim/deep.py) |
| Colour flow | [`flow.py`](../../src/us_sim/flow.py), [`doppler.py`](../../src/us_sim/doppler.py) |
| Checks against independent references | [`test_references.py`](../../tests/test_references.py) |

Documents: [proposal](ML_BEAMFORMING_PROPOSAL.md) (plan and gates), [commands](ML_BEAMFORMING_COMMANDS.md)
(every run command), [validation](../VALIDATION.md) (what is checked),
[model and limits](../MODEL_AND_LIMITS.md).

Saved results are under `data/ml_beamforming/` on the machine that ran the commands, never in git. The first
run is `gcnr-bias-v1`.
