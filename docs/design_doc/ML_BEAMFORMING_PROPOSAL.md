# Proposal: machine learning for few-angle ultrasound beamforming

- **Status (2027-01-01):** PR 1 and U1 are done and accepted, see the
  [U1 report](../VALIDATION.md#das-on-measured-data-picmus-stage-u1-2027-01-01).
  **U4 (fixed-point DAS) is in progress**, see its [plan](FIXED_POINT_DAS_PLAN.md). **U2a, U2b and U3 are
  postponed, not cancelled.** U3 is not approved either.
  This document answers a brief by the owner, called "the brief" below.
- **See also:** [how the algorithms work](ML_BEAMFORMING_ALGORITHM_AND_MODEL.md) and
  [every run command](ML_BEAMFORMING_COMMANDS.md).
- **Evidence:** facts with a link were read at the source, unless marked otherwise. *Estimate* means
  closed-form arithmetic, not a simulation.
- **Terms:** gCNR says how well a lesion separates from its background, from 0 to 1. A speckle cell is one
  grain of the image texture; averaging cells smooths the image and costs resolution.

## 1. Verdict

**Do the groundwork (PR 1, U1, U2a). The learned beamformer (U3) is not approved.**

The groundwork is worth doing without any ML: it is this repository's first comparison with measured
data, and it shows whether better receive weights could help at all. I expect the U2a gate to fail. That
is a guess, and the reason to run U2a first. If time is left, do the fixed-point study (U4) before any ML.

*Order since 2027-01-01: U4 comes next. U2a, U2b and U3 are postponed.*

**Is a learned beamformer the best way to add ML here?** The brief's method is right, its target is
not. In the [SerDes project](https://github.com/akzare/serdes-simulator), ML only helps to choose a
setting. Conventional blocks process the signal, the best setting is known because all 1,715 are
tried, and a bad choice falls back to a search. The brief keeps the careful part: a strong classical
opponent, gates fixed in advance, and negative results that count. But it hands ML the core processing
step, and it has no known best answer to compare with.

| ML task for this repository | Fit | Why |
|---|---|---|
| ML estimates the sound speed, delay-and-sum (DAS) forms the image | Best | One physical setting, the right answer is known, and the network cannot draw anything. A simple search may already be good enough |
| Learned receive weights (the brief) | Partial | Replaces the core step; few measured test regions; mixed published results |
| ML picks the Doppler clutter filter | Later | Tissue in `flow.py` does not move, so there is nothing to choose yet |
| Larger network on the lesion images of notebook 06 | No | The lesions are drawn; real ones need clinical labels |

U2a measures the room for the first two. At most one of them can become U3. **Smallest useful version:**
PR 1, U1 and U2a, with one result: how far tuned DAS is from the best fixed receive weights.

### Where I disagree with the brief

| Brief | Problem | Change |
|---|---|---|
| The U2 gate: 0.05 gCNR below many-angle DAS | [Published phantom values](https://arxiv.org/abs/2310.20618) already meet the 0.05: DAS has 0.87 at 1 angle and 0.95 at 75. But a model-based method (RED) reaches 0.98 at 1 angle, so the gate fails if RED counts as classical. The gap shows the value of more measurements, not room for ML | Compare with a ceiling computed from the same few-angle data |
| gCNR decides U3 | Smoothing wins on gCNR. Averaging two speckle cells lifts the brief's 0.51 to 0.69, more than 3 angles do (0.67). It lifts the phantom's 0.87 to 0.97, more than 75 angles do (*estimate*) | Smoothed DAS becomes an opponent, and methods are compared at equal speckle size |
| Phantom data decides the gates | PICMUS has two anechoic cysts and at most four grey targets | Simulation decides, measured data can veto |
| The noisy gap is mostly missing energy | Part of it is probably a missing receive filter. With white noise at 40 MHz sampling, as in notebook 03, the noise reaches 20 MHz but the pulse fills only about 3 MHz. A filter is worth about 8 dB, 15 angles about 12 dB (*estimate*) | Same receive filter for every method |
| Points within half a wavelength of stated positions | PICMUS states none for its measured wires; it used its own DAS as the reference | Compare the wires with the PICMUS list, and only report their spacing ([decision 10](#10-decisions-for-the-owner)) |
| Quantile bins fix gCNR | They are biased: two identical regions with 500 independent samples score 0.24 with 100 bins (measured) | Ranks, 30 bins and a bin-free check (done in PR 1) |
| Bounded weights prevent invented structure | 64 free weights can still sum to zero and paint a dark hole | Tighter weights (section 6) and a false-dark test |
| U1 is one PR | The gCNR fix needs no data and corrects a wrong statement in notebook 03 | A separate first PR (done) |

## 2. What the repository has and lacks

| Need | Today | Gap |
|---|---|---|
| Channel data | [simulate.py](../../src/us_sim/simulate.py): tested, any plane-wave angle and sound speed | Infinite plane wave; flat 2-D phantoms, so cysts look cleaner than real ones; sparse speckle, 3 scatterers per cell in notebook 03 |
| Beamformer | [beamform.py](../../src/us_sim/beamform.py): DAS and compounding | No receive filter, no Tukey window, no access to the delayed channel data that adaptive methods need. Linear interpolation loses up to 3 dB at PICMUS's 4 samples per period, against 0.7 dB at the 8 used here (*estimate*) |
| Metrics | [image.py](../../src/us_sim/image.py): width, contrast, gCNR and KS distance (fixed and added in PR 1) | No speckle measures |
| Opponents | None | Coherence factor (CF), minimum variance (MV), window selection, smoothing |
| Measured data | None, as [VALIDATION.md](../VALIDATION.md) says | Loader, fetch script, `h5py` extra |
| Safety net | 73 tests and 33 planted bugs after PR 1 | – |

## 3. Prior work

| Work | What it shows | Use here |
|---|---|---|
| Liebgott et al. 2016, [PICMUS](https://backend.orbit.dtu.dk/ws/files/127276288/07728908.pdf) | 2 simulated and 2 phantom sets, 75 plane waves, 128 elements, 5.2 MHz | Test data |
| Goudarzi et al. 2020, [arXiv 2012.00151](https://arxiv.org/abs/2012.00151); Zhang et al. 2023, [arXiv 2310.20618](https://arxiv.org/abs/2310.20618) | DAS values on PICMUS that agree within 0.02 mm and 0.5 dB. Phantom gCNR at 1 angle in Zhang's table: DAS 0.87, the learned MNV2 0.83, and their generative method DRUS 0.96 from a single sample, more than DAS at 75 angles (0.95) | DAS is the reference for U1. DRUS stays out of scope (section 9) |
| Hyun et al. 2021, [CUBDL](https://pmc.ncbi.nlm.nih.gov/articles/PMC8818124/) | gCNR at 1 angle: DAS 0.67, network with 2.2 million parameters 0.81, network with 3,059 parameters 0.53 | Warning for very small networks, although its 256-bin gCNR may have the defect from brief 3.1 (*unverified*) |
| Luijten et al. 2020, [ABLE](https://arxiv.org/abs/1909.10342) | Learned receive weights, trained to imitate an MV-type method at about 1% of its operations. No hard limit on the weights | Closest learned method |
| Rindal et al. 2019, [smoothing](https://ewh.ieee.org/conf/ius/2019/media/files/0996.pdf) | Plain averaging of the DAS image beats every adaptive method tested on gCNR, at every noise level | Smoothing must be an opponent |
| Abbey et al. 2010, [ideal observer](https://doi.org/10.1109/TUFFC.2010.1616) | The best possible use of channel data can be computed. In its focused-beam tasks, DAS loses about half of the information | Basis for the U2a ceiling |
| Synnevåg et al. 2011, [window selection](https://doi.org/10.1109/TUFFC.2011.1805) (*abstract only*) | Picks one of 4 or 12 fixed windows per pixel by lowest output power | Classical twin of the learned method; part of U2b |
| Hyun et al. 2026, [contrast order](https://arxiv.org/abs/2602.01622) | gCNR is "strongly biased" with too many or too few bins; proposes a bin-free measure | gCNR fix (PR 1) |

**What is different here:** not a new beamformer. It is a small, reproducible test with a ceiling
computed from the same data, smoothing as an opponent, and a direct count of invented structures.

## 4. Data plan

| Data | Role | Size | Terms |
|---|---|---|---|
| `us_sim` scenes | Development, training and gate decisions | Generated into `data/ml_beamforming/` | This repository |
| PICMUS, 4 RF files (phantom and simulated) | Test only | 323 MB | Free to use with citation. The owner confirmed the terms on the [official site](https://creatis.insa-lyon.fr/Challenge/IEEE_IUS_2016/node/48) |
| Open-H-RF, two plane-wave files in [`jhu-pulselab/alpinion_phantom`](https://huggingface.co/datasets/nvidia/Open-H-RF) | Rehearsal on measured data, so that PICMUS stays unseen. Its `oslo` folder is never used: one file there is named after PICMUS | 82 MB | CC BY 4.0 on its own card; credit the PULSE Lab and cite the USTB paper |
| CUBDL | Deferred | – | Signed agreement |

- **Source:** the Hugging Face copy [`zeahub/picmus`](https://huggingface.co/datasets/zeahub/picmus),
  commit `0f44692`, a conversion of the original files. The download command pins the commit and the
  SHA-256 of each file, and it continues after an interruption. No data is committed; the tests use small
  synthetic files.
- **What PICMUS can support:** a 4 mm cyst holds about 16 independent speckle cells at 1 angle, so its
  gCNR has a standard error of about 0.04 (simulated speckle, PR 1). That is more than the 0.03 that U3
  looks for. Two wins out of two regions give p = 0.5, and six out of six give p = 0.03. PICMUS can show
  that something is wrong, but it cannot prove a small gain.

## 5. Stages

```mermaid
flowchart LR
    P1["PR 1, done<br/>fix gCNR"] --> U1["U1, done<br/>check DAS<br/>on PICMUS"] --> G1{"U2a gate, postponed<br/>room for better<br/>fixed weights?"}
    G1 -- no --> R1["Publish: no useful room<br/>for fixed receive weights<br/>in this simulator"]
    G1 -- yes --> G2{"U2b gate, postponed<br/>more than CF, MV and<br/>window selection use?"}
    G2 -- no --> R2["Publish: classical methods<br/>already use the room"]
    G2 -- yes --> U3["U3, postponed<br/>one small<br/>learned method"]
    U1 --> U4["U4, in progress<br/>fixed-point DAS"]
```

| Stage | Files | Agent time | To review |
|---|---|---|---|
| PR 1 | `image.py`, `gcnr_bias.py`, `gcnr_bias_analysis.py`, notebook 03, comments and audit fixes in all modules | Done | 1,200 lines |
| U1 | `picmus.py`, `fetch_picmus.py`, `picmus_validation.py`, `picmus_analysis.py`, `channel_noise.py`, `noise_check.py`, `noise_check_analysis.py`, `checkpoint.py`, `runs.py`, options in `beamform.py`, `data` extra | Done | 1,600 lines, plus 750 lines of tests |
| U2a | `ceiling.py`, `ceiling_study.py`, `ceiling_analysis.py` | Postponed. 1 h, plus 1 h of computing | 500 lines |
| U2b | `adaptive.py`, methods added to the study and its analysis | Postponed. 45 min, plus computing | 350 lines |
| U4 | `fixed_point.py`, `fixed_point_study.py`, `fixed_point_confirm.py`, `fixed_point_analysis.py`, `fixed_point_vectors.py` | In progress: code written, study not run yet | 1,500 lines, plus 900 lines of tests |
| U3 | `window_mixer.py`, its training and its evaluation | Postponed. 2 h, plus training | 600 lines |

Modules are in `src/us_sim/`. Times and sizes are planning estimates; most of the time is test runs.

**Rules for every stage**

- One branch and one PR, with the gate fixed before the first run. New options are off by default.
- All logic is in the package, with a short comment on nearly every step. Notebooks only call it and show
  the results.
- A data command writes raw scores and a manifest (commit, settings, seed, versions, checksum) into a new
  folder under `data/ml_beamforming/`. Data is never committed. `--quick` shows that the command works.
- The owner runs the data commands, listed in [ML_BEAMFORMING_COMMANDS.md](ML_BEAMFORMING_COMMANDS.md).
- **From U1 on:** a data run longer than 10 minutes keeps every finished task on disk and continues with
  `--resume` after a stop. A download continues after an interruption and verifies each file's checksum.
- A separate analysis tool makes the tables and the gate decision from that folder. It can be repeated
  without measuring again.
- Every new function gets an independent reference test and a planted bug.
- [ML_BEAMFORMING_ALGORITHM_AND_MODEL.md](ML_BEAMFORMING_ALGORITHM_AND_MODEL.md) is updated with each stage.

### Noise level: one definition for simulation and phantom

Fixed on 2026-12-31, before any run that uses it. U2a must use a level that U1 can also measure on real
data.

> **Per-channel SNR, in dB:** speckle signal power divided by noise power on a single channel, in background
> speckle at the lesion's depth, after the common receive filter and before beamforming.

- **Set once per phantom**, from the 0° transmission. The noise power is then the same for all angles and
  elements. The only exception is the energy test, which raises the noise rms by √N.
- **In simulation**, it is calculated from the separate signal and noise.
- **On PICMUS (U1)**, the noise power is estimated separately and subtracted. U1 reports the method and its
  uncertainty. The method is checked first on simulated data with a known SNR. With time-gain
  compensation the noise changes with depth, so it is measured at the lesion's depth.
- **If U1 cannot measure it reliably**, the report says so, and U2a uses the one free noise level of its
  reality check.
- **Comparison with PR 1:** U1 also reports the noise level that PR 1 used, the rms of the noise divided by
  the rms of the noise-free channel data over the whole record.

### PR 1: gCNR fix (done)

- **Change:** `gcnr` ranks the pixels of both regions, sorts the ranks into 30 equal bins and measures the
  overlap. Only the order of the pixels counts, so a display setting can change the score only by clipping.
  Both regions count equally in the ranks. Plain pooled ranks, as first proposed, gave only 0.98 to 0.99
  for fully separate regions of different size. `ks_distance` asks the same question without bins.
- **Audit:** two defects in the simulator and the beamformer were found and fixed, see
  [VALIDATION.md](../VALIDATION.md#code-audit-december-2026).
- **Results:** notebook 03 reads 0.95 at 1 angle (as before) and 0.98 at 7 angles (before: 0.97). Two
  identical regions with 16, 30 or 60 speckle cells score 0.18, 0.14 or 0.10 instead of 0. From 6 dB
  contrast on, the bias is at most 0.02. The KS distance is biased less. All tables are in
  [VALIDATION.md](../VALIDATION.md#gcnr-in-small-regions). The owner repeated the run with the same seed on
  another machine (Linux, Python 3.13), and every entry matches.

| DAS rows of the brief, 1 / 3 / 5 / 15 angles | Rerun | Brief |
|---|---|---|
| gCNR, noise 0.05 | 0.90 / 0.94 / 0.95 / 0.95 | 0.91 / 0.94 / 0.96 / 0.96 |
| gCNR, noise 1.0 | 0.40 / 0.56 / 0.63 / 0.80 | 0.51 / 0.67 / 0.71 / 0.85 |

The noisy rows differ because the brief does not say how it measured the noise level. With 0.75 times our
level, all four values agree within 0.01. U1 and U2a use the noise level defined above.

### U1: does our DAS work on data we did not generate?

- **Change:** a PICMUS download and loader, four `das` options (Tukey window, upsampling, receive filter,
  sum without division by the weights), and a measurement of the channel noise, which U2a needs.
- **Tests:** upsampling against an exactly delayed pulse; the window against SciPy; the filter against its
  design; old results unchanged with the options off; a wrong checksum is refused.
- **Gate, image quality:** widths within 10% and contrast-to-noise ratio (CNR) within 1 dB of the values
  below, at the same window and f-number. That is at least twice the spread between the two sources.
- **Gate, geometry:** simulated points within half a wavelength (0.15 mm) of their true positions, and the
  phantom's wires within one wavelength (0.30 mm) of the PICMUS list, the limit PICMUS used. Their spacing
  is only reported ([decision 10](#10-decisions-for-the-owner)), because the PICMUS list itself misses the
  10 mm of the data sheet by up to 0.69 mm.

| DAS, 1 / 11 / 75 angles (Goudarzi et al., f/1.75, Tukey 25%) | Lateral width, mm | Axial width, mm | CNR, dB |
|---|---|---|---|
| Simulated | 0.82 / 0.54 / 0.56 | 0.40 / 0.40 / 0.40 | 9.95 / 12.48 / 15.55 |
| Phantom | 0.88 / 0.54 / 0.56 | 0.57 / 0.56 / 0.56 | 8.15 / 11.25 / 12.0 |

**Settled before the run (2026-12-31).** The [2016 code](https://github.com/BaolinSun/picmus) and the
[later toolbox](https://github.com/sumner15/picmus) of the challenge answer most open questions:

| Question | Answer |
|---|---|
| How were the published images made? | f/1.75, Tukey 25%, no receive filter, and the sum is not divided by the weights. The gate uses images made the same way. A second set, with our receive filter and divided by the weights, is the reference for U2a |
| How were they scored? | CNR of the image in dB, with the regions of the code. Widths at -6 dB through the brightest pixel within 1.8 mm of each target. Every score is the mean over all targets |
| Where are the phantom's targets? | The later toolbox lists 7 wires and 2 cysts of 2 mm radius, at 15.05 and 42.55 mm depth. All nine positions are pixels of the published image, so they were read from it. They show whether our DAS agrees with the one of PICMUS, not where the wires really are |
| Where are the simulated targets? | Not published as numbers. Read off the published images and the evaluation code: 20 points on a 5 mm grid, and 9 cysts of 4 mm radius |
| How deep are simulated points in the image? | PICMUS expects them 0.2 mm deeper, because of the lens and the loss in the medium. We do the same, and also report the error without it |
| Are the wires at the data-sheet spacing? | No. In the PICMUS list they are 9.3 to 9.5 mm apart, but the [data sheet](https://www.sunnuclear.com/uploads/documents/datasheets/MKTG-3208-040GSE-DS_11272473.pdf) of the phantom (040GSE) says 10 mm for the vertical row. Even perfect images would miss the approved limit |
| Is a wrong sound speed the reason? | No. It would have to be 6% off. In a quick simulation, that makes the wires twice as wide at 75 angles, but the published widths of phantom and simulation are equal |

**Channel noise.** Two methods that share no assumption measure the noise of the phantom data at the depth
of both cysts ([how they work](ML_BEAMFORMING_ALGORITHM_AND_MODEL.md#36-noise-on-single-channels)):

1. **Neighbouring elements** (main method): two neighbours record the same echo if the wave comes from a
   slightly different direction for the second one. What still differs is noise.
2. **Quiet band** (second method): the noise in a deep, echo-free part of the record, carried to the cyst's
   depth by a frequency band that holds no echo.

The noise check comes first: both methods measure simulated phantoms with a known SNR from 0 to 35 dB. It
includes time-gain compensation, coloured noise, a sound speed that is 2% wrong and echoes that arrive
0.3 µs late. An error of 3% would already make the wires a fifth wider, which the published widths rule out.

> **Rule, fixed before the run:** the measured SNR is reliable if both methods agree within 3 dB, and if it
> lies in the range where the main method had a mean error of at most 1 dB in every case of the noise check.
> Otherwise the report says "not reliable" and why, and U2a uses its one free noise level.

**Result (2027-01-01), accepted by the owner.** Image quality and the simulated points pass. The phantom's
wires fail against the PICMUS list, and the gate stays failed. Most of their error is one common offset of
unknown cause, and the evidence points away from our beamformer. The noise is not reliable, so U2a would use
its one free noise level. Details are in the
[report](../VALIDATION.md#das-on-measured-data-picmus-stage-u1-2027-01-01).

### U2a: is there room for better fixed receive weights?

**Postponed on 2027-01-01, not cancelled.**

- **Compared:** DAS with a tuned window and f-number, smoothed DAS, and the ceiling, at 1, 3, 5 and 15
  angles and three noise levels around the per-channel SNR measured in U1.
- **Ceiling:** in simulation we know the statistics of the channel data inside and outside a lesion. The
  fixed receive weights that separate the two best follow from an eigenvalue problem, without training.
  They keep normal speckle, so the comparison is fair.
- **Same conditions:** the ceiling and the classical windows use the same aperture, element directivity and
  receive filter.
- **Separate scatterers:** weights, windows and f-numbers are chosen on development scatterers. Every score
  comes from scatterers that were not used to choose them. The ceiling counts only if doubling the
  development set changes its score by less than 0.01.
- **Scenes:** at least 40 phantoms with at least 25 scatterers per speckle cell. Methods are compared with
  the same number of speckle cells and the same pixel grid, because both change the score (PR 1).
- **Energy test:** repeat DAS at N angles with the noise rms raised by √N, so that all angles together use the
  energy of one. The advantage that remains is transmit focusing, which 1-angle data does not contain.
- **Sound-speed test:** assume a sound speed that is wrong by 0, 3 or 5%. Compare DAS at the true speed (the
  ceiling) with DAS after a search for the speed that gives the highest coherence.
- **Reality check:** set up like PICMUS, with one free noise level, the simulator must match the phantom
  gCNR of DAS from U1 at 1 and 75 angles within 0.05. If it cannot, it cannot decide this question.
- **Tests:** for an on-axis echo in equal, independent noise, the best weights are uniform; with a known
  covariance, the scored speckle matches the exact gCNR; on development data no window reaches a higher
  power ratio than the ceiling.
- **Gate:** at 1 or 3 angles and equal speckle size, the KS distance of the ceiling is at least 0.05 above
  the better of tuned and smoothed DAS, with a lower 95% limit above 0.03. gCNR is reported beside it. The
  sound-speed test uses the same rule.
- **If the gate fails, we publish:** "no useful room for fixed receive weights in this simulator", with the
  table. That is not "classical methods are enough": weights that change from pixel to pixel can pass this
  ceiling, and they were not tested.

### U2b: do classical adaptive methods already use the room? (only if U2a passes)

**Postponed on 2027-01-01, not cancelled.**

- **Methods:** CF, MV and window selection, under the U2a conditions and tuned on its development
  scatterers.
- **Tests:** MV against a directly solved small case; CF is 1 for identical channels and 1/M on average
  for noise on M channels; window selection finds the window with the lowest output power.
- **Gate:** the U2a rule again, now with these three among the classical methods. If it fails, we publish
  that classical methods already use the room. If it passes, the owner decides about U3.

### U4: fixed-point DAS (before U3)

**In progress since 2027-01-01.** The detailed [plan](FIXED_POINT_DAS_PLAN.md) is approved. It adds the delay
step 1/64, the filter for I and Q and a limit for the KS distance. Where it says more than this section, the
plan counts.

- **Study:** delay step from 1 to 1/32 sample, 8 to 16-bit samples, 4 to 12-bit weights, accumulator size.
- **Tests:** wide words reproduce floating-point DAS; the noise floor is within 1 dB of the textbook value.
- **Result:** the smallest formats that keep gCNR within 0.01, widths within 2% and contrast within
  0.5 dB, with operations and memory per pixel. No FPGA resource figures, because nothing is synthesised.

### U3: one small learned method (not approved)

**Postponed on 2027-01-01, not cancelled.** Kept here for the decision after U2b.

- **First check:** fit the model on the test scenes themselves. If even that gains less than 0.03, stop.
- **Tests:** weights are never negative and sum to one; the output never exceeds the brightest classical
  image; the training gradient matches finite differences.
- **Gate, in simulation:** on at least 40 unseen phantoms, a mean gain of at least 0.03 gCNR over the best
  classical method at equal speckle size, with a lower 95% limit above 0; widths at most 5% worse; speckle
  SNR within 10% of DAS; false detections at most 3 percentage points above the best classical method.
- **Veto, on measured data:** no region is worse than with the best classical method by more than two standard
  deviations of that difference between simulated phantoms. A fixed 0.03 would often fail by chance.

## 6. Learned method and fair comparison

| Approach | Can it create structure that was not measured? |
|---|---|
| Free correction added to the DAS image | Yes, anything, including a complete lesion |
| One free bounded weight per channel | Partly. Each pixel is a sum of real samples, but the weights can cancel an echo or keep a noise peak |
| **Mix of eight classical windows (proposed)** | Least. A pixel is never brighter than in the brightest of the eight images. It can still be too dark |

- **Physics:** delays and receive filter stay fixed. Eight windows (rectangular, Tukey and Hann, f/1 to
  f/2) with equal gain give eight values per pixel.
- **Input:** 12 numbers from that pixel's channel data: level differences between the windows, coherence,
  correlation between neighbouring channels, and local SNR. Neighbouring pixels and position are not
  inputs, so the network cannot learn shapes or places.
- **Network:** 12 → 16 → 8 with softmax, 344 parameters (limit 1,000), trained with SciPy.
- **Operations** per pixel and transmission at 64 elements (*estimate*): DAS 128, this method about 2,300
  (limit 2,500), MV about 100,000.
- **Training target:** noise-free many-angle DAS of the same simulated scatterers, on a log scale. It has no
  noise to copy, and choosing between windows cannot reproduce simulator texture. The network can still
  learn a wrong preference; the rehearsal data would show that. With MV as target it could hardly beat MV.
- **If the room is in the focus instead:** a network of similar size estimates the sound-speed error from
  the coherence at a few trial speeds, and DAS uses it. If coherence does not improve, keep 1540 m/s.

**Rules for every comparison**

- Same transmissions, channel data, aperture and receive filter.
- Results against the number of transmissions and against total transmitted energy.
- Classical methods are tuned on the same development scenes as the network, split by phantom and seed.
- Smoothed DAS gives a line of gCNR against speckle size. A method wins only above that line.
- In U1 and U4, only DAS touches the PICMUS phantom contrast set. All other methods see it once, at the
  end of the last stage that runs.

## 7. Metrics

| Metric | Purpose |
|---|---|
| gCNR and KS distance; contrast | Separation of lesion and background. Weak lesions are compared with two background regions of the same size. Contrast is never used alone |
| Axial and lateral -6 dB width | Resolution on points |
| Speckle size and speckle SNR (1.91 is ideal) | Catch smoothing and damaged speckle; the small CUBDL network had an SNR of 1.19, DAS 1.85 |
| Operations per pixel | Cost |

**Invented-structure test**

1. **Blank speckle, 400 scenes:** a fixed detector looks for the disc that differs most from its ring. Its
   threshold gives DAS 5% false detections on separate scenes. Count dark and bright ones separately.
2. **Untrained sizes and contrasts:** count missed lesions at the same threshold.
3. **Noise only:** no echoes at all. Any detection above the expected rate is invented.

Intervals are calculated over independent phantoms, never over pixels. PICMUS regions are listed one by
one, without an interval.

## 8. Risks and stopping points

| If this happens | We publish | Then |
|---|---|---|
| U1: DAS does not match the published values | The mismatch, in `VALIDATION.md` | Stop until it is explained. This happened for the wire positions only. The owner accepted U1 with that gate failed (2027-01-01) |
| U2a: the simulator cannot match the phantom values | That it cannot decide the question | No U2b, no U3 |
| U2a: the ceiling gate fails | "No useful room for fixed receive weights in this simulator", with the table | No U2b, no U3. This is the most likely end |
| U2b: the gate fails | "Classical methods already use the room", with the table | No U3 |
| U3: the gate fails, or the gain exists only in simulation | The comparison and the reason | The method stays off by default |
| The owner runs out of time | The last finished stage | Stop. Every stage stands on its own |

## 9. Out of scope

- **Generative methods** (GAN, diffusion, DRUS). They fill in what was not measured from the images they were
  trained on, and this project asks for images without invented structure. DRUS scores well at 1 angle (0.96,
  DAS 0.87), but gCNR cannot show which parts of its image were measured. It was fine-tuned on images of the
  phantom model that PICMUS also used, its result changes from run to run, and it needs 40 s to 4 minutes
  per image on a GPU.
- U-Net and end-to-end reconstruction, for the same reason: they can draw structure.
- In-vivo data and clinical claims; the full Open-H-RF or CUBDL data; local sound-speed maps; FPGA
  synthesis; a new licence.

## 10. Decisions for the owner

| # | Decision | Answer |
|---|---|---|
| 1 | Approve PR 1, U1 and U2 only? | PR 1 and U1, both done. U2a and U2b are postponed, not cancelled (2027-01-01) |
| 2 | Replace the many-angle gate with the ceiling gate? | Yes |
| 3 | Include the sound-speed test? | Yes, in U2a |
| 4 | Do U4 before U3? | Yes. U4 is next, and U3 is postponed, not cancelled (2027-01-01) |
| 5 | Use the Hugging Face copy of PICMUS? | Yes. The terms are confirmed at the original site |
| 6 | Open the PICMUS contrast set to other methods only once? | Yes |
| 7 | Which licence, and is the origin of the original material in [PROVENANCE.md](../PROVENANCE.md) confirmed? | Licence: MIT (2027-01-01), see [LICENSE](../../LICENSE). Origin: **still to be confirmed** |
| 8 | Let the KS distance decide the U2a gate, with gCNR beside it? | Yes (2026-12-31). The limits stay at 0.05, with the lower 95% limit above 0.03. The KS distance has no bins and a smaller bias in small regions |
| 9 | How is the noise level defined? | As per-channel SNR (2026-12-31), see [section 5](#noise-level-one-definition-for-simulation-and-phantom) |
| 10 | Compare the phantom's wires with the positions in the PICMUS toolbox (within one wavelength), and only report their spacing? | Yes (2027-01-01). Proposed on 2026-12-31, before any run, because the data-sheet spacing does not fit the PICMUS list, see [U1](#u1-does-our-das-work-on-data-we-did-not-generate). For the phantom, this shows agreement with PICMUS only. The simulated points check the true geometry. **Result: failed, and kept as failed** |
