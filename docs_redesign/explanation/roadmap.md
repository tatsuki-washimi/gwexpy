# Roadmap

This page provides the public roadmap entry point for GWexpy documentation and feature planning.
It is intended as a lightweight overview rather than a release contract.

*Last updated: 2026-12-13.*

## How to Read This Page

- **Released baseline**: the published v0.2.10 maintenance baseline and the v0.2.0 semantic contract
- **Directional themes**: areas we may improve in upcoming iterations
- **Mid-term**: work we want to expose more broadly after the current docs and API cleanup
- **Long-term**: exploratory directions that are useful but not yet scheduled

The roadmap is public, but priorities can change based on research needs, maintenance cost, and upstream dependencies.

## Current Release Baseline

- [v0.2.10](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.10) is the current released maintenance baseline. It consolidates scientific-data integrity fixes across HDF5 and collection I/O, axes and timestamps, units and metadata, analysis outputs, and diagnostics while retaining existing public APIs and supported persistence schemas.
- v0.2.0 establishes the container-arithmetic baseline: predictable units,
  metadata propagation, and explicit failures instead of silent type downgrades
- Exact timing, interoperable persistence, deterministic provenance, and public
  GWpy compatibility were established in v0.2.0 and are retained by v0.2.10

v0.2.10 was published on 2026-11-14 UTC to [PyPI](https://pypi.org/project/gwexpy/0.2.10/) and [GitHub Releases](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.10). The [Zenodo version record](https://zenodo.org/records/24224264) lists DOI [10.5281/zenodo.24224264](https://doi.org/10.5281/zenodo.24224264), archive `tatsuki-washimi/gwexpy-v0.2.10.zip`, and metadata `publication_date` 2026-11-14. The Release Owner accepted Zenodo's `publication_date` of 2026-11-14 at 2026-11-15T09:21:33Z. The conda-forge feedstock [PR #20](https://github.com/conda-forge/gwexpy-feedstock/pull/20) merged at 2026-11-15T09:21:58Z. As of 2026-11-14T16:51:37Z, no v0.2.10 conda-forge feedstock PR or package was observed; the latest package was v0.2.9. At the separate 2026-11-15T10:35:15Z service observation, the noarch repodata still did not list the package. Verified on 2026-12-13 from the Anaconda release API and the current noarch repodata, the exact artifact `gwexpy-0.2.10-pyhc364b38_0.conda` (SHA-256 `7f754791dc56e3c3e51469193df9ff70b2796575e03fa548b51d5774400d6bc7`) is now indexed. Version 0.2.10 is available on conda-forge. Check each installation source for its available versions.

v0.2.9 was published on 2026-11-07 UTC to [PyPI](https://pypi.org/project/gwexpy/0.2.9/) and [GitHub Releases](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.9). The [Zenodo record](https://zenodo.org/records/24025939) lists version DOI [10.5281/zenodo.24025939](https://doi.org/10.5281/zenodo.24025939), archive `tatsuki-washimi/gwexpy-v0.2.9.zip`, and metadata `publication_date` 2026-11-07. The Release Owner accepted Zenodo's `publication_date` of 2026-11-07 at 2026-11-07T05:45:00Z. The conda-forge feedstock [PR #19](https://github.com/conda-forge/gwexpy-feedstock/pull/19) merged at 2026-11-07T05:45:59Z and its build succeeded. Version 0.2.9 is available on conda-forge. No next-minor release theme is committed; future work remains directional.

## Directional Themes

No next minor theme is committed. The following are directional themes, not a
release promise or a reserved version number.

- Documentation quality improvements across navigation, accessibility, and search
- Clearer migration guidance for GWpy users
- Better notebook and tutorial reliability in CI
- More explicit references between tutorials, guides, and API pages

## Longer-Term Directions

- Direct file reading and writing for field containers (regular-grid scalar, vector,
  and tensor fields), including terrain/elevation and GeoTIFF sources, with units,
  axes, and metadata preserved end to end
- A complete segment-based analysis workflow: load segments, select, process with
  explicit error and missing-data handling, persist, and resume
- Aggregating and summarizing many experiment segments together, without
  hand-written loops
- Consistent handling of physical coordinate systems for field and terrain data
- Broader CLI coverage beyond the current prototype-stage interface
- More analysis workflows for noise characterization and time-frequency studies
- Expanded interoperability guides for external scientific Python libraries, including reading
  HDF5 products written by data-preparation tools and importing outputs from interferometer
  design and simulation packages
- More public validation notes for numerical and physics-facing algorithms

For how these bridges relate to the surrounding ecosystem, and which projects are deliberately
left out of scope, see [Where GWexpy Sits in the GW Python Ecosystem](ecosystem).

- Spatial geometry for field data: coordinate frames, detector-aligned rotations, and
  layered map visualization combining terrain, physical fields, and site markers
- Mesh-aware field models and interoperability with numerical solver outputs
- Forecasting and inference utilities built on the matrix containers, such as Fisher
  analysis
- A stable, documented public API surface that downstream applications and GUIs can
  build on
- Consistent time interpretation (time zones, numeric time scales and epochs) and
  uniform reader behaviour across supported experiment data formats
- Richer visual discovery paths across examples and reference content
- More automation around documentation verification and sample-code validation
- Potential improvements to theme, search quality, and interactive visual components

## Public Tracking Sources

- [Feedback form for lightweight bug reports and feature requests](https://forms.gle/c8jJaf9UCs5tb5cC8)
- [GitHub Issues](https://github.com/tatsuki-washimi/gwexpy/issues)
- [Security policy](https://github.com/tatsuki-washimi/gwexpy/blob/main/SECURITY.md) for vulnerability reports; do not include vulnerability details in the form or public issues.
- [GitHub Releases](https://github.com/tatsuki-washimi/gwexpy/releases)
- [Changelog](../about/changelog.md)
- [Developer roadmap (`ROADMAP.md`)](https://github.com/tatsuki-washimi/gwexpy/blob/main/ROADMAP.md) for release themes and policy details

## Scope Note

This roadmap is a planning aid, not a guarantee of delivery order or release timing.
GWexpy is research-oriented software and some priorities may shift as the package evolves.
