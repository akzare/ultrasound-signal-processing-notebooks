# Plan: fixed-point delay-and-sum (U4)

**Status, 2027-01-01.** Approved with five changes, which are included here. The code and its tests are
written. The study has not run yet. One change came up while writing the code and
[waits for the owner](#12-changes-while-writing-the-code). The
[proposal](ML_BEAMFORMING_PROPOSAL.md#u4-fixed-point-das-before-u3) explains why U4 exists.

**Goal.** Find the shortest word lengths with which delay-and-sum (DAS) still gives the same image. Describe
the arithmetic so exactly that an FPGA can repeat it bit for bit.

**In short**

- **The gate looks reachable.** In a trial, one combination of formats changed the contrast by at most 0.20 dB
  (limit 0.5), the widths by 0.3% (limit 2%) and gCNR by less than 0.005 (limit 0.01).
- **The planned delay steps are not fine enough.** A step of 1/32 sample alone changed the contrast by 0.53
  dB in one of 14 simulated phantoms. This plan adds 1/64.
- **PICMUS is opened once, at the end,** after the formats are fixed.
- **Computing time:** about 30 minutes in two runs, both with `--resume`.

The owner's four decisions are in [section 11](#11-decisions-of-the-owner).

**Terms.** A *wave* is one plane-wave transmission, so one steering angle. *gCNR* says how well a cyst
separates from its background, from 0 to 1. *Speckle level* means the rms value of the speckle signal on a
single channel.

**About the trial.** To write this plan, I ran throwaway code outside the repository on simulated phantoms. It
only shows whether the ranges fit. It chooses nothing. No format was tried on PICMUS, only its signal levels
were read ([section 3](#3-how-the-samples-are-scaled)).

## 1. The integer model

```mermaid
flowchart LR
    R["Recording:<br/>gain, scale"] --> Q["Round and saturate<br/>to S bits"] --> M[("Samples of<br/>one wave")]
    P["Positions and<br/>angle"] --> D["Delay:<br/>integer square root"] --> N["Sample number<br/>and fraction"]
    N --> F["Short filter:<br/>I and Q"]
    M --> F
    P --> W["Window weight<br/>from a table"]
    F --> X["Multiply"]
    W --> X
    X --> A["Add up I and Q<br/>for each pixel"] --> S["Envelope<br/>and scores"]
    classDef real fill:#eeeeee,stroke:#888888,color:#000
    classDef whole fill:#d4edda,stroke:#2e7d32,color:#000
    class R,S real
    class Q,M,P,D,N,F,W,X,A whole
```

Green steps use integers only. The numbers in the last column are for a delay step of 1/64 sample and the
image grid of PICMUS, to 50 mm depth.

| Step | Integer operation | Word length, bits |
|---|---|---|
| Positions | Pixels and elements from tables, in units of 1/16 of the delay step | 20 |
| Sideways distance | `dx = X − element`, up to 527,758 units (38.1 mm) | 21 with sign |
| Way to the pixel, once per pixel and wave | `(Z * cos + X * sin + half) >> 20`, with cos and sin as integers | 41, then 21 |
| Aperture test and place in the window | `(abs(dx) * reciprocal of the aperture) >> 24`. From 256 on, the element is not used | 37, then 13 |
| Way back, once per pixel and used element | Largest integer whose square is not above `dx² + Z²` | 39, then 20 |
| Delay | `(way there + way back + 8) >> 4` | 18 with sign: 12 for the sample number n, 6 for the fraction |
| I and Q | T samples around n times T coefficients, chosen by the fraction. Round, saturate | S + 2 |
| Weight | From a table with 256 entries, at the place found by the aperture test | W |
| Product | `(I * weight + half) >> R`, the same for Q | A = S + 2 + W − R |
| Sum | Over all elements and waves | A + 7 for 1 wave, A + 11 for 11 waves, A + 13 for 75 |

Samples before the first and after the last one count as 0. No delay in the image is negative, so 17 bits
would be enough there. The sign is for the test vectors, which include times before the first sample.

**The aperture test comes before the square root.** Inside the aperture, `dx² + Z²` fits into 39 bits. For
elements outside, at the corners of the image, it would need 40. They are never calculated.

**Rounding.** Add half of the last kept place, then shift right with the sign (`>>>` in SystemVerilog). Values
exactly in the middle go up.

**Saturation.** At two places, the input samples and the filter output. A value that does not fit becomes the
largest or smallest code. The sums cannot overflow: their length covers the worst case.

**Where floating point remains**

- *Before the model:* the recording is a floating-point file. Gain, scale and rounding stand for the amplifier
  and the converter of a scanner.
- *Constants:* positions, cos and sin, reciprocals, weights and filter coefficients are calculated once,
  rounded and stored as integers. The FPGA loads the same integers, so this does not affect the bit-for-bit
  match.
- *After the model:* the envelope, the scores and the reference.

## 2. I and Q from a filter of fixed length

The image needs two values per echo: I, the signal at the delay, and Q, the same signal shifted by 90 degrees.
Today both come from an FFT, which needs the whole record before it gives the first value.

The model uses a short filter instead. Every delay step has T coefficients for I and T for Q. One filter does
both the interpolation and the 90 degree shift, and only the received samples are stored. The coefficients are
a least-squares fit over the receive band, 3.5 to 7.0 MHz.

| Taps T | Error, mean over the pulse | Worst frequency in the band |
|---|---|---|
| 4 | −31 dB | −20 dB |
| 6 | −45 dB | −30 dB |
| 8 | −57 dB | −43 dB |
| 10 | −60 dB | −47 dB |

With 6 taps, coefficients of 8, 9 and 10 bits give −39, −42 and −44 dB. For comparison, rounding the delay to
1/64 sample gives −43 dB. All values are errors of one channel, relative to its signal.

- **The error is included.** The filter is always part of the integer model, so every result contains it. The
  reference keeps the FFT. The report also shows the filter error alone.
- **Why so few taps are enough:** PICMUS samples at four times the centre frequency. At that frequency, a
  shift of 90 degrees is exactly one sample. Another sampling rate may need more taps.
- **Why not form Q after the sum?** The pixels are a quarter wavelength apart in depth, which is two
  samples. That is too coarse to form Q from the image.

## 3. How the samples are scaled

1. **Depth gain.** Echoes are amplified by 5.2 dB per cm of depth, as the amplifier of a scanner does before
   its converter. This is the loss on the way down and back at 5.2 MHz, for 0.5 dB per cm and MHz. The
   formula is the same for simulation and PICMUS, and nothing is fitted.
2. **One scale per recording,** for all channels and waves. The model uses the first 1,440 samples (53 mm).
   The largest of them from 5 mm depth on becomes the largest code. Earlier samples, with the ringing of
   the probe, saturate.
3. **Round** to S bits.

PICMUS records are longer than 1,440 samples. The gain stops growing there. Otherwise the noise at the end,
which the model never uses, would become very large and could reach the image through the FFT of the
reference.

Two conditions for a real device:

- **The gain saves bits only if it is applied before the converter.** After the converter, the weak echoes
  have already lost their small steps.
- **The scale must be set in advance.** Here it is taken from the whole recording, which a real device does
  not know yet.

In the PICMUS phantom, echoes at 15 mm are about 17 dB stronger than at 42.5 mm. The gain compensates 14 dB of
that and saves about 3 sample bits:

| Speckle at 42.5 mm, below the largest sample | Without gain | With gain |
|---|---|---|
| Simulated phantoms (four) | 44 to 45 dB | 25 to 26 dB |
| PICMUS, four files | 32 to 44 dB | 21 to 27 dB |

- With 12-bit samples and gain, the speckle at 42.5 mm has an rms value of about 120 steps. Without gain it
  has only 14.
- The reference gets the same gain. So the comparison shows only the effect of the integers.
- As a comparison, the sample bits are also studied without gain.
- The scale leaves no headroom. A real scanner needs some, and every 6 dB cost one more sample bit.

## 4. What is varied

The two columns on the right show the trial: the largest change when only this setting is coarse, for five
phantoms without noise at 1 and 11 angles. Values in dB are changes of the contrast (limit 0.5).

| Setting | Range in the study | Too coarse in the trial | Fine enough in the trial |
|---|---|---|---|
| Delay step | 1, 1/2, 1/4, 1/8, 1/16, 1/32 and **new: 1/64** sample | 1/16: 1.42 dB. 1/32: 0.43 dB, but 0.53 dB in another phantom | 1/64: 0.10 dB |
| Sample bits S | 8 to 16 | 9: 0.91 dB | 10: 0.30 dB, 11: 0.11 dB |
| Sample bits without depth gain | 10 to 16 | 12: 1.09 dB | 13: 0.24 dB |
| Filter taps T | 4, 6, 8, 10 | 4: widths 2.3% (limit 2%) | 6: 0.10 dB |
| Coefficient bits | 7 to 12 | 7: 0.86 dB | 8: 0.40 dB, 9: 0.16 dB |
| Weight bits W | 4 to 12 | none (3 bits: 0.87 dB, three phantoms) | 4: 0.44 dB, 5: 0.03 dB |
| Accumulator size, set by the bits A that are kept of every product | 8 to 20 | 10 of 18 bits: 0.28 dB more (one phantom) | 12 of 18 bits: 0.04 dB more |

Fixed in the study: 4 extra bits for delays, 2 extra bits after the filter and 256 window entries. Finer
values changed the contrast by at most 0.02 dB in the trial (one phantom).

**Together**, a step of 1/64, 12-bit samples, 6 taps with 10 bits, 6-bit weights and 13 kept bits stayed
within 0.20 dB in ten phantoms, four of them also at 75 angles. This is not a choice. The study starts
without it.

## 5. The gate

The limits are the existing ones. The reference is always floating-point DAS as in U1 (f/1.75, Tukey 25%) on
the same recording, after the gain and before the rounding. The gate applies at 1, 11 and 75 angles.

| Score | Limit | Applied to |
|---|---|---|
| Contrast | 0.5 dB | Every cyst on its own |
| Lateral and axial width at −6 dB | 2% | Every point on its own, through the same pixel in both images |
| gCNR | 0.01 | The mean over the cysts of an image, as in U1. Single cysts are reported too |
| KS distance | 0.01 | Every cyst on its own |

Why these details:

- **gCNR of a single cyst moves by chance.** A cyst has only about 800 pixels, and tiny changes move some of
  them into another bin. In the trial, single cysts changed by up to 0.010, the mean of an image by up to
  0.004.
- **The KS distance has no bins,** so it can be checked for every cyst. It changed by at most 0.005 in an
  independent check of the trial. So a bad cyst cannot hide in the mean.
- **The brightest pixel can jump** to an equally bright neighbour. Then the width changes by 4%, even with
  almost exact arithmetic. Through the same pixel, it changes by 0.1%.

## 6. Choose, test, confirm

| Data | Content | Used for |
|---|---|---|
| 8 phantoms, seeds 400 to 407 | Simulated, without noise | Choosing the formats |
| 8 new phantoms, seeds 500 to 507 | Simulated, without noise and with noise (SNR of 25 dB per channel at 42.5 mm) | One test |
| PICMUS | The four files of U1 | One confirmation |

All 16 phantoms are new. The trial used seeds from 0 to 315, and none of its phantoms is used again.

The simulated phantoms use the array, angles and sampling rate of PICMUS. Each has speckle (16 scatterers
per mm²), two dark cysts and two cysts of −9 dB at 15 and 42.5 mm depth, and five bright points. The choice
uses no noise because that is the hardest case: in the trial, noise lowered the largest change from 0.37 to
0.21 dB.

**The noise of the test lies in the receive band,** because PICMUS was filtered before it was published. With
white noise of the same density, even the finest words changed the contrast by 0.7 dB in one phantom of the
trial. That is not an effect of the word lengths: outside the band, the short filter passes noise differently
from the FFT of the reference. So the results only hold behind a receive filter.

1. **One setting at a time,** all others at their finest value. This shows what each word costs.
2. **All together.** Start with the coarsest value of every setting that passed alone. While the combination
   fails, make one setting finer: the one that lowers the largest change, compared with its limit, the most.
3. **Make it smaller.** Try every setting one step coarser, always in the same order: sample bits, taps,
   accumulator, coefficients, weights, delay step. What needs most memory and multiplications comes first.
   Stop when none of them can be coarser.
4. **Fix the formats.** Write them with all integer tables and a checksum into one file.
5. **Test once** on the 8 new phantoms.
6. **Confirm once** on PICMUS. The command reads the file of step 4 and has no option to change a format.

Steps 1 to 4 use only 70% of every limit, as a reserve. Steps 5 and 6 use the full limits. Steps 1 to 3 use
1 and 11 angles, and step 4 also checks 75.

**If something fails**

- *Step 4 fails at 75 angles:* back to step 2, now with 1, 11 and 75 angles, and still only on the 8 phantoms
  for choosing.
- *No combination passes:* we publish that, with the table of step 1.
- *The test fails:* we publish that. PICMUS stays closed, and the owner decides.
- *PICMUS fails:* the result stays "failed". No format is changed afterwards.

## 7. Test vectors for a later testbench

A command writes small cases with the chosen formats: text files with one hexadecimal number per line, which
SystemVerilog reads with `$readmemh`, and a JSON file with word lengths, sizes and the order of the values.

| Case | Checks |
|---|---|
| Point echoes, 8 elements, 12 pixels, 2 waves | The normal path |
| Largest and smallest codes | Saturation at the input and after the filter |
| Values exactly in the middle, positive and negative | Rounding |
| Echoes before the first and after the last sample, elements at the edge of the aperture | Limits |
| Random numbers | Everything else |

For every wave, pixel and element they hold the inputs, the sideways distance, the ways there and back, the
delay, the sample number, the fraction, the weight, I and Q before and after rounding, the products and the
running sums. All values of one element stand in one line, separated by underscores, which `$readmemh`
ignores. At the end come the I and Q sums of every pixel. The size is about 145 kB. They contain no PICMUS
data.

## 8. Operations and memory per pixel

M is the mean number of active elements, 45.9 on the PICMUS grid. K is the number of waves.

| Per pixel | Formula | K = 1 | K = 11 | K = 75 |
|---|---|---|---|---|
| Multiplications | M (K (2T + 2) + 2) + 2K | 737 | 7,185 | 48,452 |
| Additions, without rounding | M (K (2T + 1) + 2) + K | 690 | 6,669 | 44,934 |
| Square roots | M | 46 | 46 | 46 |
| Samples read | M K T | 275 | 3,030 | 20,662 |
| Memory for the two sums | 2 (A + growth of the sum) | 40 bits | 48 bits | 52 bits |

The numbers are for the combination at the end of section 4. Distances and weights are the same for all
waves and are counted once.

| Memory for the whole image | Size |
|---|---|
| Samples of one wave: 128 channels, 1,440 samples, 12 bits | 276 kB, or 9.4 bits per pixel |
| Filter coefficients: 64 steps, 2 × 6 taps, 10 bits | 7,680 bits |
| Window: 256 entries, 6 bits | 1,536 bits |
| Positions: 1,124 words of 20 bits. Reciprocals of the aperture: 609 words of 18 bits | 33,442 bits |

Calculating I and Q in advance for every sample and delay step would need about as many multiplications (601
instead of 551 per pixel and wave), but 149 times more sample memory.

These are counts of the algorithm. The report makes no claim about FPGA resources or speed, because nothing is
synthesised.

## 9. Checks of the code

- A second model in plain Python, one number at a time and without NumPy, gives the same integers at every
  step.
- With the finest formats, the contrast agrees with floating-point DAS within 0.05 dB and the widths within
  0.2% (trial: 0.03 dB and 0.1%).
- Every intermediate value fits its word, also for the largest possible inputs. A separate test uses the four
  corners of the image with the first and the last element, where the distances are largest.
- The noise of the delay step and of the sample rounding is within 1 dB of the textbook value on one channel
  (trial: within 0.5 dB up to 11 bits).
- Planted bugs must be found: wrong rounding, missing saturation, I and Q swapped, filter off by one sample,
  window off by one entry.
- All earlier results stay the same bit for bit.

## 10. Files, commands and run time

| File | Content |
|---|---|
| [`fixed_point.py`](../../src/us_sim/fixed_point.py) | The integer model, its tables and formats |
| [`fixed_point_study.py`](../../src/us_sim/fixed_point_study.py) | Steps 1 to 4 |
| [`fixed_point_confirm.py`](../../src/us_sim/fixed_point_confirm.py) | Steps 5 and 6 |
| [`fixed_point_analysis.py`](../../src/us_sim/fixed_point_analysis.py) | Tables and gate |
| [`fixed_point_vectors.py`](../../src/us_sim/fixed_point_vectors.py) | Test vectors, and the second model |
| [`test_fixed_point.py`](../../tests/test_fixed_point.py), [`test_fixed_point_study.py`](../../tests/test_fixed_point_study.py) | The checks of section 9, and tests of the search and the commands |

| Command | Run time with 5 processes |
|---|---|
| `python -m us_sim.fixed_point_study` | 15 to 25 minutes, estimate |
| `python -m us_sim.fixed_point_confirm` | 10 to 15 minutes, estimate |
| `python -m us_sim.fixed_point_analysis`, `python -m us_sim.fixed_point_vectors` | Seconds |

The [commands document](ML_BEAMFORMING_COMMANDS.md#8-fixed-point-das) has every command for both shells.

- **Basis:** a search on three phantoms of the trial took 5 to 6 minutes with 4 processes. Only the pixels
  around the targets are formed, 22,000 instead of 236,000.
- **Resume:** both runs keep every finished phantom and every round of the search on disk and continue with
  `--resume`. The study needs about 500 MB for its recordings while it runs.
- **Quick runs:** both have `--quick`, with one phantom (seed 900) that is used for nothing else. In
  `fixed_point_confirm` it never opens PICMUS.

**Order of work.** The owner runs the study. I analyse it and commit the file with the formats and the test
vectors. The owner runs the confirmation once, and I write the report. U4 ends there.

**What the result will not show.** It holds for one array, one sampling rate, f/1.75 and 50 mm of depth. The
PICMUS data was digitised before, so the result says nothing about a real converter.

## 11. Decisions of the owner

An independent model confirmed the trial: 1/64 alone changed the contrast by 0.10 dB, the combination of
section 4 by at most 0.26 dB, and the same combination with 1/32 by 0.51 dB. All answers are from 2027-01-01.

| # | Decision | Answer |
|---|---|---|
| 1 | Add the delay step 1/64? | Yes. 1/32 leaves no room for the other settings, and 1/64 only doubles a small table |
| 2 | Apply the limits as in section 5: contrast and widths to every target, gCNR to the mean of an image? | Yes, with the KS distance as an additional limit for every cyst |
| 3 | Use the depth gain as the main case, and one scale without gain only as a comparison? | Yes. It is what a scanner does, and it saves about 3 bits |
| 4 | Commit the test vectors (about 100 kB, simulated and random numbers only)? | Yes, under `tests/vectors/` |

## 12. Changes while writing the code

**Waits for the owner: the setting for the accumulator.** The approved plan varied the bits R that are
*dropped* from every product. The code varies the bits A that are *kept*, from 8 to 20. The model is the same,
because R = S + 2 + W − A. Only the search changes.

The reason is that R does not stand for a size of its own. With the same R, every sample bit more also makes
the accumulator longer. So a search with R keeps long samples only to keep a fine accumulator. A test on
three phantoms of the trial, with seeds that the study does not use, shows it:

| Search with | Sample bits | Coefficient bits | Weight bits | Kept bits | Largest change, of the limits |
|---|---|---|---|---|---|
| Dropped bits R | 13 | 9 | 6 | 11 | 69% |
| Kept bits A | 11 | 10 | 6 | 11 | 68% |

Both ended at a delay step of 1/64 and 6 taps, and both accumulators have the same size. The search with A
saves two bits of every sample. None of these numbers goes into the study.

**Smaller changes, all described above:** the gain stops growing at sample 1,440, the noise of the test lies
in the receive band, the delay word has a sign, and the test vectors take about 145 kB.
