# Plane-wave beamforming: algorithms and models

**Status, 2027-01-01.** The simulator, the beamformer and the image scores are implemented and checked. The
comparison with measured data (PICMUS, stage U1) was run, see its
[report](../VALIDATION.md#das-on-measured-data-picmus-stage-u1-2027-01-01). Fixed-point DAS
(U4) is in progress: the code is written, the study has not run yet. The comparison with better receive
weights (U2a, U2b) and the learned method (U3) are postponed, not cancelled. This is not a medical device.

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
| Receive filter | Lets only the frequencies of the pulse pass, before beamforming |
| Time-gain compensation (TGC) | A scanner amplifies late echoes more, because they are weaker. Their noise grows with them |
| PICMUS | A public challenge (2016) with plane-wave data of a commercial phantom and of simulations |
| Envelope | Brightness of a pixel before the display changes it |
| Speckle | The grainy texture that many small scatterers make |
| Speckle cell | One grain: the area over which speckle stays correlated |
| Speckle SNR | Mean of the envelope divided by its standard deviation. Ideal speckle has 1.91 |
| CNR | Contrast-to-noise ratio: difference of the mean brightness of two regions, divided by their scatter |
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

With many scatterers, `fast=True` is about 20 times faster. It puts every echo on a 32 times finer time grid,
shared between the two nearest steps, and multiplies the spectrum of this line once with that of the pulse.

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

Four options are off by default. Stage U1 uses them:

| Option of `das` | Effect |
|---|---|
| `window="tukey25"` | Equal weights; only the outer quarter of each half falls smoothly to 0 |
| `upsample=8` | Puts 8 samples in place of one before the linear interpolation. At 4 samples per period, as in PICMUS, a pixel loses up to 3 dB without it |
| `band=(low, high)` | Receive filter without delay. Its slopes are a fifth of the band wide |
| `normalise=False` | Leaves out the division by the sum of the weights, like the PICMUS code |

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

### 3.5 DAS on PICMUS

[`picmus_validation.py`](../../src/us_sim/picmus_validation.py) forms images from data that this project did
not generate, and [`picmus_analysis.py`](../../src/us_sim/picmus_analysis.py) compares them with published
values. [`picmus.py`](../../src/us_sim/picmus.py) holds the file list, the positions of the targets, the
published values and the scores.

```mermaid
flowchart LR
    F["4 files:<br/>phantom and simulation,<br/>cysts and points"] --> C["Check checksum,<br/>angles and time zero"]
    C --> P["Images like the<br/>published ones"]
    C --> O["Images with our<br/>receive filter"]
    P --> G["Gates: widths, CNR and<br/>positions against<br/>published values"]
    O --> R["gCNR and KS distance,<br/>reference for U2a"]
    C --> N["Noise of the phantom<br/>data (section 3.6)"]
```

| Item | Value |
|---|---|
| Array | 128 elements, 0.3 mm apart |
| Pulse | 5.2 MHz, 4 samples per period |
| Angles | 75 between -16 and 16 degrees. An image uses 1, 11 or all of them |
| Images | 387 x 609 pixels, a third of a wavelength wide and a quarter high |
| Both kinds of images | f/1.75, Tukey 25%, 8 times finer sampling |
| Like the published ones | No receive filter, sum not divided by the weights |
| With our receive filter | 3.5 to 7.0 MHz, sum divided by the weights |

The scores follow the evaluation code of the challenge:

- **Width:** at -6 dB, through the brightest pixel within 1.8 mm of the expected position.
- **CNR:** from the image in dB. Around the edge of the cyst, a margin of about one resolution cell is left
  out on both sides.

```text
CNR = 20 log10( |mean(inside) - mean(ring)| / sqrt((variance(inside) + variance(ring)) / 2) )
```

- Every score is the mean over all targets of an image.

### 3.6 Noise on single channels

**Why?** U2a compares beamformers at a certain noise level, and that level should be a real one. So U1
measures it on the phantom data: the per-channel SNR in background speckle, at the depth of each cyst. In a
simulation signal and noise are known separately. Measured data holds only their sum, so the noise is
estimated first. What remains of the total power is signal:

```text
SNR = 10 log10((total power - noise power) / noise power)
```

[`channel_noise.py`](../../src/us_sim/channel_noise.py) estimates the noise power with two methods that
share no assumption. Both use the elements beside the cysts, because the elements above a dark cyst receive
less echo.

**Method 1: neighbouring elements (main method).** Two neighbours would record the same speckle if the wave
came from a slightly different direction for the second one. With 75 angles, that direction was measured
too. What still differs is noise.

```mermaid
flowchart LR
    A["Element 1:<br/>sum of the waves<br/>around one angle"] --> C["Share that both<br/>sums have in common"]
    B["Element 2:<br/>the same, with sin(angle)<br/>larger by pitch / distance"] --> C
    C --> N["The rest is noise"]
    T["Total power,<br/>0 degree wave"] --> S["Per-channel SNR"]
    N --> S
```

```text
A, B   = sums of a group of waves, focused on a pixel midway between the two elements
common = |sum(A x conj(B))| / sqrt(sum|A|^2 x sum|B|^2)          sums over depths and groups
noise  = (1 - common) x mean(|A|^2, |B|^2) / (2 x sum of the squared wave weights)
```

- `pitch` is the distance between the elements, `distance` the way from the pixel to the element.
- The factor 2 is there because the analytic signal has twice the power of the real one.
- A different gain or a small delay between two elements is not counted as noise.
- **Weakness:** everything that does not match counts as noise, for example after a wrong sound speed. So a
  high SNR reads too low. Data without any noise reads about 36 dB at 15 mm and 43 dB at 42.5 mm (one
  phantom).

**Method 2: quiet band.** Below 108 mm the loss in the medium leaves no echo, so that part of the record is
pure noise. A frequency band far below the pulse (0.5 to 1.6 MHz) holds no echo at any depth. It shows how
much the noise changes from there to the cyst, which matters with time-gain compensation.

```text
noise at the cyst = noise in the deep part x (quiet band at the cyst / quiet band in the deep part)
```

- **Weakness:** it needs a record that is long enough, and noise with the same spectrum at every depth.
- **On PICMUS it does not work:** the phantom data were filtered before they were published, so the quiet band
  holds no noise.

**Can it be trusted?** [`noise_check.py`](../../src/us_sim/noise_check.py) runs both methods on simulated
phantoms with a known SNR, and [`noise_check_analysis.py`](../../src/us_sim/noise_check_analysis.py) finds
the range where the main method is right within 1 dB. The
[rule](ML_BEAMFORMING_PROPOSAL.md#u1-does-our-das-work-on-data-we-did-not-generate) is fixed before the run:
a value counts only inside that range, and only if both methods agree within 3 dB.

### 3.7 The network of notebook 06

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

### 3.8 Scoring another beamformer

[`beamformer_score.py`](../../src/us_sim/beamformer_score.py) runs any function that forms the image of one
plane wave, and our DAS, on the same data. It compares both at 1 and 11 angles:

```mermaid
flowchart LR
    D["11 recorded waves<br/>simulated, or PICMUS"] --> F["Your function:<br/>one complex value per<br/>pixel and wave"]
    D --> O["Our DAS<br/>f/1.75, Tukey 25 %"]
    F --> C["Add up the waves,<br/>take the magnitude"]
    O --> C
    C --> S["Widths, CNR, gCNR<br/>and KS distance"]
```

- **Simulated phantom (default):** two dark cysts of 2.5 mm radius in speckle with 110 scatterers per mm², and
  five single points. Array, angles and sampling rate are those of PICMUS. The noise lies 25 dB below the mean
  power of the echoes, which is a per-channel SNR of 28 dB at the upper cyst and 18 dB at the lower one.
- **Scores:** those of section 3.5, as the mean over the points or cysts. Only the pixels around the targets
  are formed.
- **Rule for users:** tune on simulated data, never on PICMUS.

### 3.9 Fixed-point DAS

An FPGA calculates with whole numbers of a few bits. [`fixed_point.py`](../../src/us_sim/fixed_point.py) is
DAS written in such numbers only, so that an FPGA can repeat it bit for bit. The question is how short the
numbers can be before the image changes.

```mermaid
flowchart LR
    G["Recording:<br/>depth gain, scale"] --> Q["Round to<br/>S bits"] --> F["Filter with T taps:<br/>I and Q at the delay"]
    D["Delay in steps<br/>of 1/2^F sample"] --> F
    F --> W["Times the window<br/>weight, W bits"] --> K["Keep A bits"] --> S["Add up over<br/>elements and waves"]
    classDef real fill:#eeeeee,stroke:#888888,color:#000
    class G real
```

| Step | How |
|---|---|
| Delay | Distances in units of 1/16 of the delay step. The square root is the largest whole number whose square is not above its argument |
| I and Q | I is the signal at the delay, Q the same signal shifted by 90 degrees. Both come from a short filter on the samples around the delay. Its coefficients depend on the fraction of a sample |
| Window | f/1.75, Tukey 25%, from a table with 256 entries. Elements outside the aperture are skipped before the square root |
| Rounding | To the nearest number. The middle goes up |
| Too large values | The samples and the filter output stop at the largest or smallest code. The sums are long enough for the worst case |

- **Depth gain and scale** come before the rounding. They stand for the amplifier and the converter of a
  scanner. The gain is 5.2 dB per cm of depth, the loss of the sound. The largest sample of the recording
  gets the largest code.
- **The search** ([`fixed_point_study.py`](../../src/us_sim/fixed_point_study.py)) varies F, S, T, W, A and
  the bits of the coefficients. First it varies one setting at a time. Then it starts with the coarsest
  values that passed alone, makes them finer until the combination passes, and coarser again wherever
  possible. It uses 70% of the limits and simulated phantoms only.
- **The test** ([`fixed_point_confirm.py`](../../src/us_sim/fixed_point_confirm.py)) uses the full limits:
  once on new simulated phantoms, and only if they pass, once on PICMUS.
- **Two models.** [`fixed_point_vectors.py`](../../src/us_sim/fixed_point_vectors.py) has the same arithmetic
  one number at a time, in plain Python. It writes small test vectors for a later SystemVerilog testbench,
  and only if both models agree.

The [plan](FIXED_POINT_DAS_PLAN.md) has the formulas, the word length of every number and the reasons.

## 4. What is planned

The [proposal](ML_BEAMFORMING_PROPOSAL.md) has the details and gates. Nothing in this section is built.
**U2a, U2b and U3 are postponed, not cancelled** (2027-01-01).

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
| Coherence factor, minimum variance, window selection | U2b, postponed; only if U2a passes | Classical weights that adapt to every pixel |
| Mix of eight classical windows, chosen by a network with 344 parameters | U3, postponed and not approved | Learned weights that cannot make a pixel brighter than the brightest window does |

## 5. Roadmap and status

```mermaid
flowchart LR
    P1["PR 1<br/>gCNR fix, audit"] --> U1["U1<br/>DAS on PICMUS"]
    U1 --> U2a["U2a<br/>ceiling"]
    U2a --> U2b["U2b<br/>adaptive methods"]
    U2b --> U3["U3<br/>learned method"]
    U1 --> U4["U4<br/>fixed point"]
    classDef done fill:#d4edda,stroke:#2e7d32,color:#000
    classDef now fill:#fff3cd,stroke:#b8860b,color:#000
    classDef later fill:#eeeeee,stroke:#888888,color:#555,stroke-dasharray:4
    class P1,U1 done
    class U4 now
    class U2a,U2b,U3 later
```

| Stage | Question | Gate | Status |
|---|---|---|---|
| PR 1 | Is gCNR correct? | Within 0.02 of the exact value, unchanged by the display | Done (2026-12-30) |
| U1 | Does our DAS work on data we did not generate? | Published PICMUS values | Done and accepted (2027-01-01): widths and contrast pass, wire positions fail, noise not reliable. [Report](../VALIDATION.md#das-on-measured-data-picmus-stage-u1-2027-01-01) |
| U2a | Is there room for better fixed receive weights? | KS distance of the ceiling at least 0.05 above the best DAS, gCNR beside it | Postponed, not cancelled |
| U2b | Do classical adaptive methods already use the room? | The same rule with these methods included | Postponed, not cancelled |
| U4 | How many bits does DAS need? | gCNR and KS distance within 0.01, widths within 2%, contrast within 0.5 dB of floating-point DAS | In progress: [plan](FIXED_POINT_DAS_PLAN.md) approved, code written, study not run yet |
| U3 | Can a small network do better? | At least 0.03 gCNR above the best classical method | Postponed, not cancelled; not approved |

**History**

| Date | Step | What changed |
|---|---|---|
| 2026-12-29 | Refactor (PR #1) | The `us_sim` package, six notebooks and tests replace one notebook |
| 2026-12-30 | PR 1 of the proposal (GitHub #2) | Rank-based gCNR, KS distance, bias measurement, audit with two fixes, comments in all modules |
| 2026-12-31 | Decisions | The KS distance decides the U2a gate; the noise level is defined as per-channel SNR |
| 2026-12-31 | U1, code | Options for `das`, PICMUS download and validation, measurement of the channel noise and its check, runs that can resume |
| 2027-01-01 | U1, runs | Report in VALIDATION.md |
| 2027-01-01 | Decisions | U1 accepted with the wire gate failed; wires are compared with the PICMUS list; U4 is next; U2a, U2b and U3 are postponed |
| 2027-01-01 | README | New README with the PICMUS figure, scoring of other beamformers, faster simulation, MIT licence |
| 2027-01-01 | U4, code | Plan approved. Whole-number DAS, search for the word lengths, test and confirmation, test vectors |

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
| PICMUS phantom, 1 / 11 / 75 angles | gCNR 0.85 / 0.93 / 0.96, published 0.87 / 0.94 / 0.95 |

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
| PICMUS: data set and download | [`picmus.py`](../../src/us_sim/picmus.py), [`fetch_picmus.py`](../../src/us_sim/fetch_picmus.py) |
| PICMUS: images and analysis | [`picmus_validation.py`](../../src/us_sim/picmus_validation.py), [`picmus_analysis.py`](../../src/us_sim/picmus_analysis.py) |
| Channel noise | [`channel_noise.py`](../../src/us_sim/channel_noise.py) |
| Noise check: measurement and analysis | [`noise_check.py`](../../src/us_sim/noise_check.py), [`noise_check_analysis.py`](../../src/us_sim/noise_check_analysis.py) |
| Result folders and resuming | [`runs.py`](../../src/us_sim/runs.py), [`checkpoint.py`](../../src/us_sim/checkpoint.py) |
| Scoring another beamformer | [`beamformer_score.py`](../../src/us_sim/beamformer_score.py), [`my_beamformer.py`](../../examples/my_beamformer.py) |
| Fixed-point DAS: model and test vectors | [`fixed_point.py`](../../src/us_sim/fixed_point.py), [`fixed_point_vectors.py`](../../src/us_sim/fixed_point_vectors.py) |
| Fixed-point DAS: search, test and analysis | [`fixed_point_study.py`](../../src/us_sim/fixed_point_study.py), [`fixed_point_confirm.py`](../../src/us_sim/fixed_point_confirm.py), [`fixed_point_analysis.py`](../../src/us_sim/fixed_point_analysis.py) |
| Lesion images and network | [`lesions.py`](../../src/us_sim/lesions.py), [`deep.py`](../../src/us_sim/deep.py) |
| Colour flow | [`flow.py`](../../src/us_sim/flow.py), [`doppler.py`](../../src/us_sim/doppler.py) |
| Checks against independent references | [`test_references.py`](../../tests/test_references.py) |

Documents: [proposal](ML_BEAMFORMING_PROPOSAL.md) (plan and gates), [plan of U4](FIXED_POINT_DAS_PLAN.md),
[commands](ML_BEAMFORMING_COMMANDS.md) (every run command), [validation](../VALIDATION.md) (what is checked),
[model and limits](../MODEL_AND_LIMITS.md).

Saved results are under `data/ml_beamforming/` on the machine that ran the commands, never in git. The first
run is `gcnr-bias-v1`.
