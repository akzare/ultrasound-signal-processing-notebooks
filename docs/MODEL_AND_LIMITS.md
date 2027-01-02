# Model and limits

Educational code. Not a medical device and compared with measured data only for
delay-and-sum, on one phantom (see [VALIDATION.md](VALIDATION.md)).

## Channel-data simulator

Point scatterers, single scattering, one plane-wave transmit, Gaussian pulse centred on its arrival
time, receive spreading `1/r`, attenuation `exp(-alpha(f0) * path)`, optional element directivity
and additive white noise. The path is `depth / cos(angle)` on the way down plus the distance back to
the element. Time zero is when the wavefront passes the array centre.

Not modelled: element impulse response, diffraction of a finite transmit aperture, multiple
scattering, refraction, speed-of-sound variation, non-linear propagation, electronic noise floor.
The plane wave is infinite, so compounding gains are optimistic. Frequency-dependent attenuation
(centre-frequency downshift) is modelled only in `echo_frequency_domain`.

**Speckle needs many scatterers.** Their strengths follow a normal distribution, so a few strong ones
dominate a sparse phantom. The measure is speckle SNR, the mean of the envelope divided by its standard
deviation:

| Scatterers per speckle cell | 3 (notebook 03) | 11 | 25 | Ideal |
|---|---|---|---|---|
| Speckle SNR | 1.5 to 1.6 | 1.8 | 1.85 | 1.91 |

The colour-flow phantom has only 1 to 2 per cell. Use at least 25 to compare imaging methods.

**Interpolation.** `das` interpolates linearly between samples. At 5 MHz and 40 MHz sampling this lowers
echoes by 0.4 to 0.5 dB and leaves an error of about 2 % of the peak. Fewer samples per period make both
worse: at 4 per period the loss reaches 3 dB. The option `upsample=8` removes it. It is off by default.

**Fast simulation.** `channel_data(..., fast=True)` puts all echoes on a time grid that is 32 times finer and
applies the pulse once. It takes about a twentieth of the time. The result differs by about -70 dB, and the
pulse must lie below half the sampling rate. It is off by default.

**The phantom of `beamformer_score`** is ideal in many ways: the speed of sound is known exactly, all elements
are equal, and the single points have no speckle around them. A beamformer can look better there than on real
data, see [VALIDATION.md](VALIDATION.md#scores-of-another-beamformer).

## Noise of measured channel data

`channel_noise` estimates the noise when only the sum of signal and noise is known. Its limits:

- **Comparing neighbouring elements** needs many closely spaced steering angles, and it counts everything
  that does not match as noise. Above a certain SNR its value is only a lower bound.
- **The quiet band** needs a record that is long enough to have a part without echoes, and noise with the
  same spectrum at every depth. It fails on data that were filtered before, like the PICMUS phantom data.
- Only random noise counts as noise. Reverberation and other unwanted echoes count mostly as signal.

## Delay-and-sum in whole numbers

`fixed_point` shows which word lengths keep the image the same. In progress: the study has not run yet. What
any result will be limited to:

- One array, one image grid and one sampling rate. PICMUS samples at four times the centre frequency. A
  shift of 90 degrees is then exactly one sample, so few filter taps are enough.
- The depth gain is applied before the rounding. A device saves the same bits only if it amplifies before its
  converter.
- The scale comes from the whole recording, and there is no headroom. A device must set its scale in advance,
  and every 6 dB of headroom cost one more bit.
- The samples must have passed a receive filter, as those of PICMUS have. The short filter for I and Q passes
  noise outside the receive band differently from the reference. With white noise, even very long words
  changed the contrast by 0.7 dB in one simulated phantom.
- PICMUS was digitised before, so nothing here tests a real converter.
- Operations and memory are counts of the algorithm. Nothing is synthesised, so they say nothing about the
  resources or the speed of an FPGA.

## Doppler

Blood scatterers move rigidly along a straight vessel with a parabolic profile; tissue is still.
The estimate is the axial component for a 0-degree transmit and a small receive aperture, so expect
a few percent bias. Real wall motion and clutter are much harder.

## Lesion data and network

Speckle is filtered complex noise, not simulator output. Lesions are perturbed ellipses with 5 to
12 dB contrast. Scores describe this generator only. Host-CPU timing says nothing about a target
device.
