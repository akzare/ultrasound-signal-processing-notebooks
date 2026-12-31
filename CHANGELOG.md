# Changelog

## Unreleased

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

## 0.1.0

- Refactored one notebook into the `us_sim` package, six notebooks, tests, documents and CI.
- Fixed the physics, beamforming, display and machine-learning defects listed in
  `docs/MIGRATION_GUIDE.md`.
- Replaced hand-painted Doppler and pseudo-3-D demonstrations with simulated ones.
- Original notebook kept under `legacy/`.
- The README now states the licence in `LICENSE.md`; the old README said MIT, which contradicted it.
