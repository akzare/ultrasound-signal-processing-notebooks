# Migration guide

Cell numbers count from 0 in the original notebook.

## Defects found and fixed

| Cell | Original behaviour | Effect | Now |
|---|---|---|---|
| 3 | Spectrum axis built with `fs = 40 MHz` for data sampled at about 499 MHz | 5 MHz tone shown at 0.4 MHz | `amplitude_spectrum` with the true rate (01) |
| 5 | 26 µs delay in a 25.6 µs record | Echo wraps to 0.4 µs | Raises an error (01) |
| 7 | Receive delay applied with the wrong sign | Beamformed peak about 0.14 against 1.0 for one element | Sign demonstrated and tested (02) |
| 6-7 | DAS "SNR gain" `20 log10 N` | 30 dB claimed for 32 elements; SNR gain is 15 dB | Measured (02) |
| 9 | Attenuation used frequency in Hz | 1.7e6 Np/m instead of 29; losses over 100,000 dB; empty plots | Tested units (01) |
| 13, 20 | Transmit pulse centred at 25.6 µs / 20.5 µs | All echoes about 20 mm / 16 mm too deep | Pulse centred at zero (01, 03) |
| 13 | RF-synthesis attenuation in Np/cm used as Np/m | Attenuation 100 times too small | Single helper (01) |
| 13 | "Beamforming" shifts each channel by one constant | No focusing | Dynamic receive focusing (02, 03) |
| 20 | Envelope taken as `abs()` of the RF sum | Carrier stripes in the B-mode | Analytic signal (03) |
| 18, 20 | Colour overlay opaque black where there is no flow | B-mode darkened | Transparent outside a power mask (04) |
| 16-20 | Doppler from synthetic sinusoids, unrelated to the image | No test of the imaging chain | Moving scatterers through the full chain (04) |
| 20 | "3-D" made by repeating a 2-D image | No elevational information | 2-D matrix array (05) |
| 22 | Class labels drawn at random, independent of the image | Classifier cannot beat chance | Labels follow from content (06) |
| 22 | Validation IoU about 0, empty masks, tested on pure noise | No working model shown | Baseline, held-out test set, Dice and AUC (06) |
| 22 | Int8 calibrated on uniform noise; outputs identified by position | Ranges unrelated to data; output order not guaranteed | Real calibration images, one output (06) |

## Where the content went

| Original sections | New notebook |
|---|---|
| 1, 2, 4 (waves, frequency domain, attenuation) | 01 |
| 3 (beamforming) | 02 |
| 5, 6, B-mode reconstruction | 03 |
| Doppler | 04 |
| M-mode, 3-D/4-D | 05 |
| AI inference engine | 06 |

## Not carried over

Rayleigh scattering formulae, the wave-equation derivation, the clinical Doppler overview and the
AI design blueprint (segmentation heads, distillation, pruning, dataset planning) are descriptive
text. They remain in the legacy notebook. None of the blueprint's latency or memory targets has been
measured.
