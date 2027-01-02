# Changelog

## Unreleased

- Added delay-and-sum in whole numbers only (`us_sim.fixed_point`), which an FPGA could repeat bit for bit. In
  progress: `us_sim.fixed_point_study` searches for the shortest word lengths on simulated phantoms,
  `us_sim.fixed_point_confirm` tests them on new ones and once on PICMUS, `us_sim.fixed_point_analysis` makes
  the tables, and `us_sim.fixed_point_vectors` writes test vectors. No study has run yet.
- New README: the question, the main figure from the real PICMUS phantom, three results, and two commands
  that need no download. The package layout, the quick start and the notebook results moved to
  `docs/PACKAGE_GUIDE.md`. Added `CITATION.cff`.
- Added `us_sim.beamformer_score`: it scores any plane-wave beamformer beside our delay-and-sum, on simulated
  data or on PICMUS. `examples/my_beamformer.py` shows how.
- Added `examples/first_image.py`, which simulates, forms and measures an image in about 20 seconds, and
  `examples/picmus_figure.py`, which draws the README figure from the recorded run.
- Added `fast=True` to `simulate.channel_data`, for phantoms with many scatterers. It is off by default, and
  without it every result is the same bit for bit.
- `docs/VALIDATION.md` now lists the widths and the CNR of the phantom beside the published ones.
- Changed the licence from an educational, non-commercial one (`LICENSE.md`) to MIT (`LICENSE`).
- Fixed `image.gcnr`: it compared equal-width bins of the raw envelope, so the score changed with the
  display scale. It now compares pixel ranks in 30 equally filled bins (before: 100 equal-width bins).
- Added `image.ks_distance`, the same comparison without bins.
- Notebook 03: gCNR at 7 angles is 0.98 (was 0.97); at 1 angle it is still 0.95. Corrected the
  statement about display settings.
- Measured how much both scores overstate small regions: `us_sim.gcnr_bias` collects the data under
  `data/`, `us_sim.gcnr_bias_analysis` makes the tables, and `docs/VALIDATION.md` holds the result.
- Added `image.cyst_regions`, which notebook 03 now uses for its two regions.
- Fixed the attenuation of steered plane waves in `simulate.channel_data`: it was up to 0.5 dB off at 9
  degrees. No printed notebook number changes.
- Fixed `beamform.das` without an f-number: it ignored the corners of a matrix array.
- Added `tests/test_references.py`: comparisons with references that share no code with the package.
- Added documents in `docs/design_doc/`: how the algorithms work, every run command, and the proposal for
  machine learning in beamforming.
- Added four options to `beamform.das`, all off by default: a Tukey window, finer sampling before the
  interpolation, a receive filter, and a sum that is not divided by the weights. Without them every result
  is the same bit for bit. `das` with an f-number is about twice as fast.
- Added the comparison with measured data (PICMUS): `us_sim.fetch_picmus` downloads it,
  `us_sim.picmus_validation` forms the images, and `us_sim.picmus_analysis` compares them with published
  values. Widths and contrast pass. The wire positions of the phantom fail, and its noise could not be
  measured reliably. `docs/VALIDATION.md` has the report.
- Added `us_sim.channel_noise`, which measures the noise on single channels in two ways, and
  `us_sim.noise_check`, which tests it on simulated phantoms with known noise.
- The two new measurements keep every finished task on disk and continue with `--resume` after a stop.
- Added the optional packages `data` (h5py, hdf5plugin), needed only to read the PICMUS files.

## 0.1.0

- Refactored one notebook into the `us_sim` package, six notebooks, tests, documents and CI.
- Fixed the physics, beamforming, display and machine-learning defects listed in
  `docs/MIGRATION_GUIDE.md`.
- Replaced hand-painted Doppler and pseudo-3-D demonstrations with simulated ones.
- Original notebook kept under `legacy/`.
- The README now states the licence in `LICENSE.md`; the old README said MIT, which contradicted it.
