"""Regenerate docs/figures/overview.png."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from us_sim import beamform as bf, doppler as dp, flow, image, probe, simulate

FS, F0, PRF = 40e6, 5e6, 5000.0
el = probe.linear_array(64, 0.3e-3)

pos, amp = simulate.cyst_phantom(9000, (-0.012, 0.012), (0.010, 0.032), (0, 0.020), 0.003, seed=1)
n = simulate.n_samples_for(0.034, FS)
angles = np.radians(np.linspace(-9, 9, 7))
data = [simulate.channel_data(el, pos, amp, FS, n, F0, angle=a) for a in angles]
x, z = np.linspace(-0.008, 0.008, 161), np.linspace(0.012, 0.028, 321)
bmode = image.log_compress(bf.compound(data, el, bf.pixel_grid(x, z), FS, angles, f_number=1.5), 50)

vessel = flow.Vessel()
fx, fz = np.linspace(-6e-3, 6e-3, 97), np.linspace(0.015, 0.025, 121)
ens = flow.ensemble(vessel, el, bf.pixel_grid(fx, fz), FS, F0, PRF, 32, noise_rms=0.02)
filtered = dp.wall_filter(ens, 1)
v = dp.velocity(dp.mean_frequency(filtered, PRF), F0)
p = dp.power(filtered)
first = np.abs(ens[..., 0])

fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
ax[0].imshow(bmode, cmap="gray", extent=[x[0] * 1e3, x[-1] * 1e3, z[-1] * 1e3, z[0] * 1e3])
ax[0].set_title("Plane-wave compounded B-mode (cyst)")
extent = [fx[0] * 1e3, fx[-1] * 1e3, fz[-1] * 1e3, fz[0] * 1e3]
ax[1].imshow(image.log_compress(first, 45, np.percentile(first, 99.5)), cmap="gray", extent=extent)
ax[1].imshow(dp.color_overlay(v, p > p.max() * 10**-1.2, 0.2), extent=extent)
ax[1].set_title("Colour flow from moving scatterers")
for a in ax:
    a.set(xlabel="lateral (mm)", ylabel="depth (mm)")
plt.tight_layout()
plt.savefig(Path(__file__).resolve().parents[1] / "docs" / "figures" / "overview.png", dpi=130)
