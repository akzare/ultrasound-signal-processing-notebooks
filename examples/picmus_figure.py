"""Draw the README figure: our images of the real PICMUS phantom at 1, 11 and 75 steering angles.

    python examples/picmus_figure.py data/ml_beamforming/picmus-v1

It only reads the finished run of us_sim.picmus_validation in that folder. Nothing is measured
again: the numbers under the images are calculated from the recorded images.

The phantom data is from PICMUS: H. Liebgott, A. Rodriguez-Molares, F. Cervenansky, J. A. Jensen and
O. Bernard, "Plane-Wave Imaging Challenge in Medical Ultrasound", IEEE IUS 2016.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw into a file, without a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patheffects import withStroke
from PIL import Image

from us_sim import picmus
from us_sim.image import log_compress
from us_sim.picmus_analysis import score_images
from us_sim.picmus_validation import RUN_VERSION
from us_sim.runs import read_run

FIGURE = Path(__file__).resolve().parents[1] / "docs/figures/picmus_angles.png"
RANGE_DB = 60.0  # brightness range of every picture, below its brightest pixel
INK, GREY = "#0b0b0b", "#52514e"  # colors of the text
# Part of each recording to show, in mm: left, right, top, bottom; then the length of its scale bar
WIRES = (-14.0, 14.0, 34.6, 40.9, 5)  # three of the seven wires
CYSTS = (-19.0, 19.0, 5.0, 49.9, 10)  # the whole image, with both dark cysts


def draw_panel(axis, envelope: np.ndarray, part: tuple, label: str):
    """One picture in grey, with a scale bar inside and its score below."""
    left, right, top, bottom, bar = part
    x, z = (1e3 * values for values in picmus.image_axes())
    shown = axis.imshow(
        log_compress(envelope, RANGE_DB), cmap="gray", vmin=-RANGE_DB, vmax=0.0, aspect="equal",
        extent=(x[0], x[-1], z[-1], z[0]), interpolation="bilinear")
    axis.set(xlim=(left, right), ylim=(bottom, top), xticks=[], yticks=[])
    # White bar of a known length in the lower left corner, with a black edge to stand out
    start, height = left + 0.03 * (right - left), bottom - 0.035 * (right - left)
    axis.plot([start, start + bar], [height, height], color="white", linewidth=2.5,
              solid_capstyle="butt", path_effects=[withStroke(linewidth=4, foreground="black")])
    axis.text(start + bar + 0.02 * (right - left), height, f"{bar} mm", color="white",
              fontsize=8.5, va="center", path_effects=[withStroke(linewidth=2, foreground="black")])
    axis.set_xlabel(label, fontsize=11, color=INK, labelpad=5)
    return shown


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Draw the README figure from a finished run")
    parser.add_argument("run", type=Path, help="folder that us_sim.picmus_validation wrote")
    parser.add_argument("--output", type=Path, default=FIGURE, help="picture to write")
    args = parser.parse_args(argv)
    manifest, _, images = read_run(args.run, RUN_VERSION)
    counts = manifest["angles"]
    # The scores of the images as they are compared with the published ones
    scores = {r["angles"]: r for r in score_images(images, counts, manifest["pixel_step"])
              if (r["source"], r["kind"]) == ("phantom", "published")}

    figure, axes = plt.subplots(
        2, len(counts), figsize=(8.4, 4.5), layout="constrained",
        height_ratios=[(part[3] - part[2]) / (part[1] - part[0]) for part in (WIRES, CYSTS)])
    for column, count in zip(axes.T, counts):
        score = scores[count]
        column[0].set_title(f"{count} angle{'s' * (count > 1)}", fontsize=13, color=INK,
                            fontweight="bold", pad=7)
        draw_panel(column[0], images[f"phantom-wires.published.{count}"], WIRES,
                   f"Lateral width {score['lateral_mm']:.2f} mm")
        shown = draw_panel(column[1], images[f"phantom-cysts.published.{count}"], CYSTS,
                           f"gCNR {score['gcnr']:.2f}")
    # What each row shows
    for axis, label in zip(axes[:, 0], ("Wires", "Dark cysts")):
        axis.set_ylabel(label, fontsize=11, color=INK)
    # One scale for all pictures
    bar = figure.colorbar(shown, ax=axes[:, -1], shrink=0.5, aspect=22, ticks=[0, -20, -40, -60])
    bar.set_label("Brightness, dB", fontsize=9, color=GREY)
    bar.ax.tick_params(labelsize=8, labelcolor=GREY, color=GREY)
    bar.outline.set_visible(False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=200, facecolor="white")
    # Everything is grey: one channel instead of four makes the file much smaller
    Image.open(args.output).convert("L").save(args.output, optimize=True)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
