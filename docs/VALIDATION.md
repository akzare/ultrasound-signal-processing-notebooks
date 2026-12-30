# Validation

## Checks in the test suite

| Area | Check |
|---|---|
| Attenuation | dB and Np/m values worked by hand; echo amplitude matches the path loss |
| Pulse and echo | Requested bandwidth; frequency-domain echo equals the analytic delayed pulse; no wrap-around |
| Simulator | Arrival time equals the geometric round trip |
| Beamforming | Point targets appear at their true position, including steered transmits |
| SNR | Measured delay-and-sum gain matches `10 log10 N` |
| Doppler | Velocity round trip, aliasing, wall filter, and the full chain for both flow directions |
| Network | float32 and int8 TFLite outputs against Keras on a small model |
| Notebooks | All six execute from a clean kernel |

`scripts/mutation_check.py` plants 26 bugs; all are caught. It does not cover `deep.py`.

## Not validated

No comparison with measured data or with an established simulator such as Field II or k-Wave. No
hardware target. The network is evaluated only on the synthetic generator.
