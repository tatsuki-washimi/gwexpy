# Roadmap

This page provides the public roadmap entry point for GWexpy documentation and feature planning.
It is intended as a lightweight overview rather than a release contract.

*Last updated: 2026-12-30.*

## How to Read This Page

- **Released baseline**: the published v0.2.12 maintenance baseline and the v0.2.0 semantic contract
- **Directional themes**: areas we may improve in upcoming iterations
- **Mid-term**: work we want to expose more broadly after the current docs and API cleanup
- **Long-term**: exploratory directions that are useful but not yet scheduled

The roadmap is public, but priorities can change based on research needs, maintenance cost, and upstream dependencies.

## Current Release Baseline

- [v0.2.12](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.12) is the current released maintenance baseline. It corrects silent errors in earlier releases: wrong values in GWF files written with FrameL, missing or misplaced samples in `to_matrix()` at GPS times, and HDF5 files replaced despite `append=True`. See the [changelog](../about/changelog.md) for the results and files to check.
- v0.2.0 establishes the container-arithmetic baseline: predictable units,
  metadata propagation, and explicit failures instead of silent type downgrades
- Exact timing, interoperable persistence, deterministic provenance, and public
  GWpy compatibility were established in v0.2.0 and are retained by v0.2.12

v0.2.12 was published on 2026-12-30 UTC to [PyPI](https://pypi.org/project/gwexpy/0.2.12/) and [GitHub Releases](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.12). The [Zenodo DOI 10.5281/zenodo.25791889](https://zenodo.org/records/25791889) record was created on 2026-12-30 UTC with archive `tatsuki-washimi/gwexpy-v0.2.12.zip`. As of 2026-12-30T12:10:31Z it listed publication date 2026-12-29; this was corrected to 2026-12-30, the actual publication date, at 2026-12-30T14:14:18Z. As of 2026-12-30T12:10:31Z, no v0.2.12 conda-forge feedstock PR or package was observed, and the latest conda-forge package was v0.2.10. Check each installation source for its available versions.

v0.2.11 was published on 2026-12-15 UTC to [PyPI](https://pypi.org/project/gwexpy/0.2.11/) and [GitHub Releases](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.11). The [Zenodo DOI 10.5281/zenodo.25260250](https://zenodo.org/records/25260250) record was created on 2026-12-15 UTC with archive `tatsuki-washimi/gwexpy-v0.2.11.zip`. It first listed publication date 2026-12-13; this was corrected to 2026-12-15, the actual publication date, at 2026-12-30T16:24:42Z. The conda-forge feedstock [PR #21](https://github.com/conda-forge/gwexpy-feedstock/pull/21) for v0.2.11 was open at 2026-12-16T02:31:09Z; as of 2026-12-30T12:45:01Z, the latest conda-forge package was v0.2.10. The [changelog](../about/changelog.md) records earlier releases. No next-minor release theme is committed; future work remains directional.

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
