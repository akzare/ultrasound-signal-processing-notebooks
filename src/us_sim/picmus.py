"""The PICMUS data set: files, positions of the targets, published values and scores.

PICMUS (Liebgott et al., IEEE IUS 2016) holds 75 plane-wave transmissions of a commercial phantom
and of simulated phantoms, recorded with a 128-element array at 5.2 MHz. The files used here are
a copy on Hugging Face in the zea format. ``us_sim.fetch_picmus`` downloads them.

The scores follow the evaluation code of the challenge, so they can be compared with published
values. Sources: https://github.com/BaolinSun/picmus (2016 code) and
https://github.com/sumner15/picmus (later toolbox, with the target positions of the phantom).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .image import gcnr, ks_distance, width_at

DATA_FOLDER = Path("data/picmus")  # default place of the files, from the repository root
COMMIT = "0f44692426dafc9178e099a528f9b5b0602bcc81"  # version of the copy
SOURCE = f"https://huggingface.co/datasets/zeahub/picmus/resolve/{COMMIT}/database"


@dataclass(frozen=True)
class DataFile:
    """One file of the copy."""

    path: str  # below SOURCE
    size: int  # bytes
    sha256: str

    @property
    def name(self) -> str:
        """File name without folders."""
        return self.path.rsplit("/", 1)[-1]


# The four files with unprocessed (RF) channel data
FILES = {
    "phantom-cysts": DataFile(
        "experiments/contrast_speckle/contrast_speckle_expe_dataset_rf/"
        "contrast_speckle_expe_dataset_rf.hdf5",
        111345664, "ef5f50b3ddb6bdeea7d213d1c2efbb268119dc6ef10f76301b8bf29d7eb76dfb"),
    "phantom-wires": DataFile(
        "experiments/resolution_distorsion/resolution_distorsion_expe_dataset_rf/"
        "resolution_distorsion_expe_dataset_rf.hdf5",
        111345664, "a9176a8e7f5c4375dfcef52f8ab3dc1ce114ba111ba72a672cd78dfe4133ab4f"),
    "simulated-cysts": DataFile(
        "simulation/contrast_speckle/contrast_speckle_simu_dataset_rf/"
        "contrast_speckle_simu_dataset_rf.hdf5",
        60424192, "b8513919e2fecb11197e90840d47fea5dcec68074dd6fb2cd44cdf42b84280fb"),
    "simulated-points": DataFile(
        "simulation/resolution_distorsion/resolution_distorsion_simu_dataset_rf/"
        "resolution_distorsion_simu_dataset_rf.hdf5",
        39976960, "401cc064b79dd92f18b6527ee150f34046426db37540ff5bb13804e6c456a0d6"),
}

F0 = 5.208e6  # centre frequency, Hz
FS = 20.832e6  # sampling rate, Hz
C = 1540.0  # speed of sound, m/s
WAVELENGTH = C / F0  # m
F_NUMBER = 1.75  # of the published images
PITCH, ELEMENT_WIDTH = 0.3e-3, 0.27e-3  # of the 128 elements, m
ANGLES = np.radians(np.linspace(-16.0, 16.0, 75))  # steering angles, rad
# Transmissions that form the images with 1, 11 and 75 angles
ANGLE_SETS = {1: (37,), 11: (0, 7, 15, 22, 30, 37, 44, 52, 59, 67, 74), 75: tuple(range(75))}

# Targets as (lateral, depth) in metres. The phantom positions are those of the later toolbox. All
# of them are pixels of the published image, so they show where PICMUS sees the targets, not where
# they really are. The simulated positions are not published as numbers: they were read off the
# published image and the arrangement in the 2016 evaluation code.
CYSTS = {
    "phantom-cysts": ((-0.0267e-3, 15.05e-3), (0.07186e-3, 42.55e-3)),
    "simulated-cysts": tuple(
        (x * 1e-3, z * 1e-3) for x in (0.0, -12.0, 12.0) for z in (18.0, 30.0, 42.0)),
}
CYST_RADIUS = {"phantom-cysts": 2e-3, "simulated-cysts": 4e-3}  # m
POINTS = {
    "phantom-wires": (
        (-0.2238e-3, 9.66e-3), (-0.2238e-3, 18.97e-3), (-0.1253e-3, 28.29e-3),
        (-0.2238e-3, 37.82e-3), (-0.1253e-3, 47.28e-3), (-10.08e-3, 37.9e-3), (10.03e-3, 37.67e-3)),
    "simulated-points": tuple(
        [(0.0, z * 1e-3) for z in range(10, 50, 5)]
        + [(x * 1e-3, z * 1e-3) for z in (20, 40) for x in (-15, -10, -5, 5, 10, 15)]),
}
# PICMUS adds 0.2 mm to the depth of simulated points, for the lens and the loss in the medium
DEPTH_SHIFT = {"phantom-wires": 0.0, "simulated-points": 0.2e-3}
WIRE_SPACING = 10e-3  # distance in the vertical row of wires according to the data sheet, m

# Published DAS values at 1, 11 and 75 angles: Goudarzi et al. 2020, arXiv 2012.00151
PUBLISHED = {
    "phantom": {"lateral_mm": (0.88, 0.54, 0.56), "axial_mm": (0.57, 0.56, 0.56),
                "cnr_db": (8.15, 11.25, 12.0)},
    "simulated": {"lateral_mm": (0.82, 0.54, 0.56), "axial_mm": (0.40, 0.40, 0.40),
                  "cnr_db": (9.95, 12.48, 15.55)},
}
# Published gCNR of DAS: Zhang et al. 2023, arXiv 2310.20618
PUBLISHED_GCNR = {"phantom": (0.87, 0.94, 0.95), "simulated": (0.91, 0.97, 1.00)}


@dataclass(frozen=True)
class Recording:
    """Channel data of one file, with sample 0 when the wave passes the centre of the array."""

    rf: np.ndarray  # (transmissions, elements, samples)
    elements: np.ndarray  # element centres (elements, 3), m
    angles: np.ndarray  # steering angle of each transmission, rad
    fs: float  # sampling rate, Hz
    f0: float  # centre frequency, Hz
    c: float  # speed of sound, m/s


def load(path: Path) -> Recording:
    """Read one file in the zea format."""
    import h5py  # only needed here: it comes with the optional "data" packages

    with contextlib.suppress(ImportError):
        import hdf5plugin  # noqa: F401  (teaches h5py the compression of the files, Blosc)
    with h5py.File(path, "r") as file:
        # Newer files keep the data of every track in a group of its own
        root = file["tracks/track_0"] if "tracks" in file else file
        try:
            raw = root["data/raw_data"][...]  # (frames, transmissions, samples, elements, 1)
        except OSError as error:
            raise OSError(f"{path}: cannot read the data. Its compression needs the package "
                          "hdf5plugin: python -m pip install hdf5plugin") from error
        scan = {name: np.asarray(root[f"scan/{name}"][...], dtype=float) for name in (
            "polar_angles", "initial_times", "sampling_frequency", "center_frequency",
            "sound_speed")}
        elements = np.asarray(file["probe/probe_geometry"][...], dtype=float)
    if raw.ndim != 5 or raw.shape[0] != 1 or raw.shape[-1] != 1:
        raise ValueError(f"{path}: expected one frame of RF data, found the shape {raw.shape}")
    rf = np.ascontiguousarray(np.moveaxis(raw[0, ..., 0], -1, 1))  # elements before samples
    if rf.shape[:2] != (scan["polar_angles"].size, len(elements)):
        raise ValueError(f"{path}: the data does not fit its angles and elements")
    if not np.allclose(scan["polar_angles"], ANGLES, atol=1e-3):
        raise ValueError(f"{path}: these are not the 75 PICMUS angles from -16 to 16 degrees")
    # Each scalar is stored with or without an extra axis
    fs, f0, c = (float(scan[name].ravel()[0]) for name in (
        "sampling_frequency", "center_frequency", "sound_speed"))
    # The file counts time from the first element that fires. The wave passes the array centre
    # later, by the largest lead that the steering gives any element. Sample 0 must be there.
    lead = -np.min(elements[:, 0] * np.sin(scan["polar_angles"])[:, None], axis=1) / c
    if np.abs(scan["initial_times"] - lead).max() > 0.1 / fs:
        raise ValueError(f"{path}: sample 0 is not when the wave passes the array centre")
    return Recording(rf, elements, scan["polar_angles"].ravel(), fs, f0, c)


def image_axes() -> tuple[np.ndarray, np.ndarray]:
    """Lateral and depth positions of the published images, m: 387 by 609 pixels."""
    x = -19.05e-3 + np.arange(387) * WAVELENGTH / 3.0
    z = 5e-3 + np.arange(609) * WAVELENGTH / 4.0
    return x, z


def cyst_masks(
    x: np.ndarray, z: np.ndarray, center: tuple[float, float], radius: float
) -> tuple[np.ndarray, np.ndarray]:
    """Pixels inside a cyst and in the ring around it, as in the evaluation code of PICMUS."""
    margin = 1.206 * WAVELENGTH * F_NUMBER  # lateral resolution, left out on both sides of the edge
    inner, start = radius - margin, radius + margin
    end = 1.2 * np.hypot(inner, start)  # outer radius of the ring
    distance = np.hypot(x - center[0], z[:, None] - center[1])  # of every pixel from the centre
    return distance <= inner, (distance >= start) & (distance <= end)


def cyst_scores(
    envelope: np.ndarray, x: np.ndarray, z: np.ndarray, center: tuple[float, float], radius: float
) -> dict[str, float]:
    """CNR in dB as PICMUS defines it, gCNR and KS distance of one cyst."""
    inside, ring = (envelope[mask] for mask in cyst_masks(x, z, center, radius))
    # The CNR is taken from the image in dB, without clipping it
    a, b = 20.0 * np.log10(inside), 20.0 * np.log10(ring)
    spread = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0)
    return {
        "cnr_db": float(20.0 * np.log10(abs(a.mean() - b.mean()) / spread)),
        "gcnr": gcnr(inside, ring),
        "ks_distance": ks_distance(inside, ring),
    }


def point_mask(x: np.ndarray, z: np.ndarray, position: tuple[float, float]) -> np.ndarray:
    """Pixels of the square in which PICMUS searches a point: 1.8 mm to every side."""
    return (np.abs(x - position[0]) < 1.8e-3) & (np.abs(z - position[1]) < 1.8e-3)[:, None]


def _width_mm(profile: np.ndarray, axis: np.ndarray) -> float:
    """-6 dB width in mm of a profile over ``axis`` (m); NaN if its main lobe is cut off."""
    try:
        return 1e3 * width_at(profile, axis)
    except ValueError:
        return float("nan")  # no clear point here: NaN fails every comparison


def point_scores(
    envelope: np.ndarray, x: np.ndarray, z: np.ndarray, position: tuple[float, float]
) -> dict[str, float]:
    """-6 dB widths and place (mm) of the brightest pixel within 1.8 mm of ``position`` (m)."""
    # Rows and columns of the search area around the expected position
    area = point_mask(x, z, position)
    rows, columns = np.flatnonzero(area.any(axis=1)), np.flatnonzero(area.any(axis=0))
    patch = envelope[np.ix_(rows, columns)]
    row, column = np.unravel_index(np.argmax(patch), patch.shape)  # its brightest pixel
    return {
        "lateral_mm": _width_mm(patch[row], x[columns]),
        "axial_mm": _width_mm(patch[:, column], z[rows]),
        "x_mm": 1e3 * float(x[columns[column]]),
        "z_mm": 1e3 * float(z[rows[row]]),
    }
