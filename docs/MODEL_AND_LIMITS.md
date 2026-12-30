# Model and limits

Educational code. Not a medical device and not validated on any measured data.

## Channel-data simulator

Point scatterers, single scattering, one plane-wave transmit, Gaussian pulse centred on its arrival
time, receive spreading `1/r`, attenuation `exp(-alpha(f0) * path)`, optional element directivity
and additive white noise. Time zero is when the wavefront passes the array centre.

Not modelled: element impulse response, diffraction of a finite transmit aperture, multiple
scattering, refraction, speed-of-sound variation, non-linear propagation, electronic noise floor.
The plane wave is infinite, so compounding gains are optimistic. Frequency-dependent attenuation
(centre-frequency downshift) is modelled only in `echo_frequency_domain`.

## Doppler

Blood scatterers move rigidly along a straight vessel with a parabolic profile; tissue is still.
The estimate is the axial component for a 0-degree transmit and a small receive aperture, so expect
a few percent bias. Real wall motion and clutter are much harder.

## Lesion data and network

Speckle is filtered complex noise, not simulator output. Lesions are perturbed ellipses with 5 to
12 dB contrast. Scores describe this generator only. Host-CPU timing says nothing about a target
device.
