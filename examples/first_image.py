"""Simulate ultrasound data, turn it into images and measure them. Nothing is downloaded.

    python examples/first_image.py

It sends 11 plane waves into a simulated phantom with two dark cysts and five single points, and
forms the image twice: from one wave and from all 11. The picture goes to first_image.png.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw into a file, without a window
import matplotlib.pyplot as plt
import numpy as np

from us_sim import beamformer_score as scoring
from us_sim import picmus
from us_sim.image import log_compress


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Simulate, form an image and measure it")
    parser.add_argument("--output", type=Path, default=Path("first_image.png"),
                        help="picture to write (default: first_image.png)")
    args = parser.parse_args(argv)
    start = time.perf_counter()
    print("Simulating 11 plane waves, received by 128 elements ...", flush=True)
    scene = scoring.simulated_scene()

    print("Forming the images with 1 and 11 steering angles ...", flush=True)
    # The pixels of PICMUS, only as far as the phantom reaches
    x, z = picmus.image_axes()
    x, z = x[np.abs(x) < 12e-3], z[(z > 7e-3) & (z < 36.5e-3)]
    everything = np.ones((z.size, x.size), dtype=bool)
    images = scoring.form_images(scoring.our_das, scene, x, z, everything)
    scores = {count: scoring.average(scoring.score_image(image, scene, x, z))
              for count, image in images.items()}

    # Both images side by side, with their scores below
    figure, axes = plt.subplots(1, 2, figsize=(7.5, 5.4), layout="constrained", sharey=True)
    for axis, (count, image) in zip(axes, images.items()):
        axis.imshow(log_compress(image, 60.0), cmap="gray", vmin=-60.0, vmax=0.0,
                    extent=(1e3 * x[0], 1e3 * x[-1], 1e3 * z[-1], 1e3 * z[0]))
        axis.set_title(f"{count} angle{'s' * (count > 1)}")
        axis.set_xlabel(f"Lateral position, mm\n\nLateral width {scores[count]['lateral_mm']:.2f} "
                        f"mm, gCNR {scores[count]['gcnr']:.2f}")
    axes[0].set_ylabel("Depth, mm")
    figure.savefig(args.output, dpi=150)

    print()
    print(f"{'':<20}{'1 angle':>10}{'11 angles':>12}")
    for name, title in (("lateral_mm", "Lateral width, mm"), ("gcnr", "gCNR")):
        print(f"{title:<20}{scores[1][name]:>10.2f}{scores[11][name]:>12.2f}")
    print(f"\nWrote {args.output}. Done in {time.perf_counter() - start:.0f} s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
