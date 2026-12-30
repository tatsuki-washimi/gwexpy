# Changelog

Published on 2026-12-30 UTC: [PyPI 0.2.12](https://pypi.org/project/gwexpy/0.2.12/) and [GitHub Release](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.12). The [Zenodo DOI 10.5281/zenodo.25791889](https://zenodo.org/records/25791889) record was created on 2026-12-30 UTC with archive `tatsuki-washimi/gwexpy-v0.2.12.zip`. As of 2026-12-30T12:10:31Z it listed publication date 2026-12-29; this was corrected to 2026-12-30, the actual publication date, at 2026-12-30T14:14:18Z. As of 2026-12-30T12:10:31Z, no v0.2.12 conda-forge feedstock PR or package was observed, and the latest conda-forge package was v0.2.10.

The v0.2.12 heading below keeps the date in the release source, 2026-12-29; the services show the actual publication date as 2026-12-30 UTC.

## [0.2.12] - 2026-12-29

This maintenance release corrects silent errors in earlier releases: wrong values in files and results, and data lost from HDF5 files. Check the following results and files. The [release notes](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.12) list the known problems.

- **GWF files written with FrameL**, the default when frameCPP is not installed: files written from strided, reversed or non-native-endian arrays can hold wrong values. Write files from reversed arrays, such as filter outputs, again from the source data, and do not share the old ones: they can contain unrelated memory of the process that wrote them.
- **`to_matrix()` and the statistics of `TimeSeriesDict` and `TimeSeriesList`** at GPS times with sample intervals that are not exact in binary, such as 10, 100 or 1000 Hz: samples could become NaN or take the value of another sample without a warning. Recompute affected results.
- **HDF5 files written with `append=True`**: seven collection classes and `Histogram` ignored the argument and replaced the whole file. Check that these files still hold the data you need.

:::{include} ../../CHANGELOG.md
:start-after: "## [0.2.12] - 2026-12-29"
:end-before: "## [0.2.11] - 2026-12-13"
:::

## v0.2.12 weekly development activity

:::{figure} /_static/images/development-activity-v0.2.12.svg
:alt: Weekly GWexpy development activity through v0.2.12, showing non-merge commits and edited source lines by category.
:width: 100%

Weekly activity through the immutable v0.2.12 release tag. The stacked bars group non-merge commits and edited source lines by category; release markers identify reachable stable tags, including v0.2.12.
:::

[Download the weekly CSV data](/_static/downloads/development-activity-v0.2.12-weekly.csv)

The snapshot ends at commit `99f8a51ce4228454a0e6ef4ff507b978372ed1e2`. It includes 2,393 non-merge commits. Both language versions use the same weekly data; its SHA-256 is `2ac612f4c4b7f608fbf6e1c453adbf6307949bf25cf82cb55bdb7ed0c767f6e3`. Bar heights show the logarithm of each weekly total, while the coloured segments show category proportions; edited lines are additions plus deletions, excluding generated files and binary changes.

Published on 2026-12-15 UTC: [PyPI 0.2.11](https://pypi.org/project/gwexpy/0.2.11/) and [GitHub Release](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.11). The [Zenodo DOI 10.5281/zenodo.25260250](https://zenodo.org/records/25260250) record was created on 2026-12-15 UTC with archive `tatsuki-washimi/gwexpy-v0.2.11.zip`. It first listed publication date 2026-12-13; this was corrected to 2026-12-15, the actual publication date, at 2026-12-30T16:24:42Z. The conda-forge feedstock [PR #21](https://github.com/conda-forge/gwexpy-feedstock/pull/21) for v0.2.11 was open at 2026-12-16T02:31:09Z; as of 2026-12-30T12:45:01Z, the latest conda-forge package was v0.2.10.

The v0.2.11 heading below keeps the date in the release source, 2026-12-13; the services show the actual publication date as 2026-12-15 UTC.

## [0.2.11] - 2026-12-13

This maintenance release restores the Nyquist amplitude of even-length transient IFFTs and preserves physical coordinates when data are saved, converted between libraries, or plotted against GPS time.

:::{include} ../../CHANGELOG.md
:start-after: "## [0.2.11] - 2026-12-13"
:end-before: "## [0.2.10] - 2026-11-14"
:::

## v0.2.11 weekly development activity

:::{figure} /_static/images/development-activity-v0.2.11.svg
:alt: Weekly GWexpy development activity through v0.2.11, showing non-merge commits and edited source lines by category.
:width: 100%

Weekly activity through the immutable v0.2.11 release tag. The stacked bars group non-merge commits and edited source lines by category; release markers identify reachable stable tags, including v0.2.11.
:::

[Download the weekly CSV data](/_static/downloads/development-activity-v0.2.11-weekly.csv)

The snapshot ends at commit `e681f6ff1ebd4b0fd2bea94b88ce56240c74c599`. It includes 2,363 non-merge commits. Both language versions use the same weekly data; its SHA-256 is `72f71b7f837efe71b0f18b7706b05ca067a6d98045ecbb4fd35a32931f76592c`. Bar heights show the logarithm of each weekly total, while the coloured segments show category proportions; edited lines are additions plus deletions, excluding generated files and binary changes.

Published on 2026-11-14 UTC: [PyPI 0.2.10](https://pypi.org/project/gwexpy/0.2.10/) and [GitHub Release](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.10). The [Zenodo DOI 10.5281/zenodo.24224264](https://zenodo.org/records/24224264) lists publication date 2026-11-14 and archive `tatsuki-washimi/gwexpy-v0.2.10.zip`. The Release Owner accepted Zenodo's `publication_date` of 2026-11-14 at 2026-11-15T09:21:33Z. The conda-forge feedstock [PR #20](https://github.com/conda-forge/gwexpy-feedstock/pull/20) merged at 2026-11-15T09:21:58Z. As of 2026-11-14T16:51:37Z, no v0.2.10 conda-forge feedstock PR or package was observed, and the latest package was v0.2.9; at the separate 2026-11-15T10:35:15Z service observation, the noarch repodata still did not list the package. Verified on 2026-12-13 from the Anaconda release API and the current noarch repodata, the exact artifact `gwexpy-0.2.10-pyhc364b38_0.conda` (SHA-256 `7f754791dc56e3c3e51469193df9ff70b2796575e03fa548b51d5774400d6bc7`) is now indexed. Version 0.2.10 is available on conda-forge.

## [0.2.10] - 2026-11-14

This patch release consolidates scientific-data integrity fixes across numerical statistics, physical units, metadata, time and frequency coordinates, HDF5 and collection I/O, and diagnostic visibility. It retains existing public APIs and supported persistence schemas. The full before-and-after behavior is included from the canonical `CHANGELOG.md` below.

:::{include} ../../CHANGELOG.md
:start-after: "## [0.2.10] - 2026-11-14"
:end-before: "## [0.2.9] - 2026-11-07"
:::

## v0.2.10 weekly development activity

:::{figure} /_static/images/development-activity-v0.2.10.svg
:alt: Weekly GWexpy development activity through v0.2.10, showing non-merge commits and edited source lines by category.
:width: 100%

Weekly activity through the immutable v0.2.10 release tag. The stacked bars group non-merge commits and edited source lines by category; release markers identify reachable stable tags, including v0.2.10.
:::

[Download the weekly CSV data](/_static/downloads/development-activity-v0.2.10-weekly.csv)

The snapshot ends at commit `d92c8e4e442fe3d187d160a757e6bcbae2af5288`. It includes 2,353 non-merge commits. Both language versions use the same weekly data; its SHA-256 is `47080227fb261910f88e77b282743979738e010933ef0a25978cd5d7a9ff26b9`. Bar heights show the logarithm of each weekly total, while the coloured segments show category proportions; edited lines are additions plus deletions, excluding generated files and binary changes.

Published on 2026-11-07 UTC: [PyPI 0.2.9](https://pypi.org/project/gwexpy/0.2.9/) and [GitHub Release](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.9). The [Zenodo DOI 10.5281/zenodo.24025939](https://zenodo.org/records/24025939) lists publication date 2026-11-07 and archive `tatsuki-washimi/gwexpy-v0.2.9.zip`. The Release Owner accepted Zenodo's `publication_date` of 2026-11-07 at 2026-11-07T05:45:00Z. The conda-forge feedstock [PR #19](https://github.com/conda-forge/gwexpy-feedstock/pull/19) merged at 2026-11-07T05:45:59Z and its build succeeded. Version 0.2.9 is available on conda-forge.

## v0.2.9 weekly development activity

:::{figure} /_static/images/development-activity-v0.2.9.svg
:alt: Weekly GWexpy development activity through v0.2.9, showing non-merge commits and edited source lines by category.
:width: 100%

Weekly activity through the immutable v0.2.9 release tag. The stacked bars group non-merge commits and edited source lines by category; release markers identify reachable stable tags, including v0.2.9.
:::

[Download the weekly CSV data](/_static/downloads/development-activity-v0.2.9-weekly.csv)

The snapshot ends at commit `4af825bed6f37f38a0c2bd1776bbb2f4ee279a0e`. It includes 2,326 non-merge commits. Both language versions use the same weekly data; its SHA-256 is `2d793952c4aa6004257e280b76a757e8ef4532fdd586525be4d631d8afddcf3b`. Bar heights show the logarithm of each weekly total, while the coloured segments show category proportions; edited lines are additions plus deletions, excluding generated files and binary changes.

## [0.2.9] - 2026-11-07

:::{include} ../../CHANGELOG.md
:start-after: "## [0.2.9] - 2026-11-07"
:end-before: "## [0.2.8] - 2026-11-04"
:::

Published on 2026-11-04 UTC: [PyPI 0.2.8](https://pypi.org/project/gwexpy/0.2.8/) and [GitHub Release](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.8). The [Zenodo DOI 10.5281/zenodo.23934903](https://zenodo.org/records/23934903) lists publication date 2026-11-04 and archive `tatsuki-washimi/gwexpy-v0.2.8.zip`. The Release Owner accepted Zenodo's `publication_date` of 2026-11-04 at 2026-11-04T07:17:17Z. The conda-forge feedstock [PR #18](https://github.com/conda-forge/gwexpy-feedstock/pull/18) merged at 2026-11-04T11:29:14Z and its build succeeded. Anaconda's package API listed the uploaded v0.2.8 artifact at 2026-11-04T11:30:53Z; as of 2026-11-04T11:38:24Z, both `current_repodata.json` and `repodata.json` lacked that artifact, so solver availability remained pending.

## v0.2.8 weekly development activity

:::{figure} /_static/images/development-activity-v0.2.8.svg
:alt: Weekly GWexpy development activity through v0.2.8, showing non-merge commits and edited source lines by category.
:width: 100%

Weekly activity through the immutable v0.2.8 release tag. The stacked bars group non-merge commits and edited source lines by category; release markers identify reachable stable tags, including v0.2.8.
:::

[Download the weekly CSV data](/_static/downloads/development-activity-v0.2.8-weekly.csv)

The snapshot ends at commit `82c177d5dab221f15c9c7c81ad86bbd91e2c5e7f`. It includes 2,310 non-merge commits. Both language versions use the same weekly data; its SHA-256 is `196509a4cfb78a624ac2db62104d7718307abd6aa0769ca9e3e70e0b8db77fba`. Bar heights show the logarithm of each weekly total, while the coloured segments show category proportions; edited lines are additions plus deletions, excluding generated files and binary changes.

Published on 2026-10-31 UTC: [PyPI 0.2.7](https://pypi.org/project/gwexpy/0.2.7/) and [GitHub Release](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.7). The [Zenodo DOI 10.5281/zenodo.23828442](https://zenodo.org/records/23828442) record was created on 2026-10-31 UTC and lists metadata `publication_date` 2026-11-03; the Release Owner's date disposition remains pending. As of 2026-10-31 UTC, no v0.2.7 conda-forge feedstock PR or package was observed, and the latest conda-forge package is v0.2.6.

The detailed v0.2.7 release-notes heading below retains the release source's planned date of 2026-11-03; service readbacks show the actual publication date as 2026-10-31 UTC.

## v0.2.7 weekly development activity

:::{figure} /_static/images/development-activity-v0.2.7.svg
:alt: Weekly GWexpy development activity through v0.2.7, showing non-merge commits and edited source lines by category.
:width: 100%

Weekly activity through the immutable v0.2.7 release tag. The stacked bars group non-merge commits and edited source lines by category; release markers identify reachable stable tags, including v0.2.7.
:::

[Download the weekly CSV data](/_static/downloads/development-activity-v0.2.7-weekly.csv)

The snapshot ends at commit `bcf6e0c98b01249b742124676330d8f98a3adab2`. Both language versions use the same weekly data. Bar heights show the logarithm of each weekly total, while the coloured segments show category proportions; edited lines are additions plus deletions, excluding generated files and binary changes.

Published on 2026-10-27 UTC: [PyPI 0.2.6](https://pypi.org/project/gwexpy/0.2.6/), [GitHub Release](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.6), and [Zenodo DOI 10.5281/zenodo.23680359](https://zenodo.org/records/23680359). The conda-forge feedstock [PR #16](https://github.com/conda-forge/gwexpy-feedstock/pull/16) merged on 2026-10-28 UTC, and version 0.2.6 is available on conda-forge.

## v0.2.6 weekly development activity

:::{figure} /_static/images/development-activity-v0.2.6.svg
:alt: Weekly GWexpy development activity through v0.2.6, showing non-merge commits and edited source lines by category.
:width: 100%

Weekly activity through the immutable v0.2.6 release tag. The stacked bars group non-merge commits and edited source lines by category; release markers identify reachable stable tags, including v0.2.6.
:::

[Download the weekly CSV data](/_static/downloads/development-activity-v0.2.6-weekly.csv)

The snapshot ends at commit `a1ff8e2f18ef4e599727d6df6fdff61fce7019bd`. Both language versions use the same weekly data. Bar heights show the logarithm of each weekly total, while the coloured segments show category proportions; edited lines are additions plus deletions, excluding generated files and binary changes.

## [0.2.8] - 2026-11-04

:::{include} ../../CHANGELOG.md
:start-after: "## [0.2.8] - 2026-11-04"
:end-before: "## [0.2.7] - 2026-11-03"
:::

## [0.2.7] - 2026-11-03

:::{include} ../../CHANGELOG.md
:start-after: "## [0.2.7] - 2026-11-03"
:end-before: "## [0.2.6] - 2026-10-24"
:::

## [0.2.6] - 2026-10-24

:::{include} ../../CHANGELOG.md
:start-after: "## [0.2.6] - 2026-10-24"
:end-before: "## [0.2.5] - 2026-10-04"
:::

Published on 2026-10-04 UTC: [PyPI 0.2.5](https://pypi.org/project/gwexpy/0.2.5/) and [GitHub Release](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.5).
Published on 2026-09-26 UTC: [PyPI 0.2.4](https://pypi.org/project/gwexpy/0.2.4/), [conda-forge](https://anaconda.org/conda-forge/gwexpy), [GitHub Release](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.4), and [Zenodo DOI 10.5281/zenodo.22978439](https://zenodo.org/records/22978439).

## v0.2.4 weekly development activity

:::{figure} /_static/images/development-activity-v0.2.4.svg
:alt: Weekly GWexpy development activity through v0.2.4, showing non-merge commits and edited source lines by category.
:width: 100%

Weekly activity through the immutable v0.2.4 release tag. The stacked bars group non-merge commits and edited source lines by category; release markers identify reachable stable tags, including v0.2.4.
:::

[Download the weekly CSV data](/_static/downloads/development-activity-v0.2.4-weekly.csv)

The snapshot ends at commit `522e52a082925da4dd37966d82a7616bdd2a5248`. Both language versions use the same weekly data. Bar heights show the logarithm of each weekly total, while the coloured segments show category proportions; edited lines are additions plus deletions, excluding generated files and binary changes.

The earlier v0.2.3 release snapshot at `75d3d1a89ebc8942af1f3228152fea99d2d3420e` remains available as an [SVG](/_static/images/development-activity-v0.2.3.svg) and [weekly CSV](/_static/downloads/development-activity-v0.2.3-weekly.csv).

The pre-publication candidate snapshot at `3ade51de26c9adf21c4a7ad076837967e61c8038` remains available as an [SVG](/_static/images/development-activity-v0.2.3-candidate.svg) and [weekly CSV](/_static/downloads/development-activity-v0.2.3-candidate-weekly.csv).

The earlier v0.2.2 snapshot remains available as an [SVG](/_static/images/development-activity-v0.2.2.svg) and [weekly CSV](/_static/downloads/development-activity-v0.2.2-weekly.csv).

The v0.2.2 release is available from [GitHub Releases](https://github.com/tatsuki-washimi/gwexpy/releases/tag/v0.2.2) and archived under [Zenodo DOI 10.5281/zenodo.22228340](https://doi.org/10.5281/zenodo.22228340).

:::{include} ../../CHANGELOG.md
:start-after: "[#778](https://github.com/tatsuki-washimi/gwexpy/issues/778): `WhitenTransform.inverse_transform` was reproduced returning dimensionless data instead of restoring the original physical unit (`strain`), and the dictionary keys changed from `A`/`B` to `row0`/`row1`. This is a known limitation of v0.2.6; no fix or verified workaround is claimed."
:::
