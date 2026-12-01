# Reusable Beta/RC Release Mechanism

## Objectives & Goals

Add a reusable PEP 440 pre-release path for Beta and RC releases while keeping
the existing stable-release contracts and publication path intact. Beta can
continue feature and bug-fix development. RC records the frozen stable scope
and permits fixes by release-management policy; no CI feature-freeze mechanism
is introduced. This work ends with an implementation PR and does not publish
`0.3.0b1`.

The user-approved publication scope is GitHub Pre-release and PyPI. Stable
conda-forge publication remains unchanged; Zenodo is deferred until stable.
Keep distribution hash verification, install checks, and smoke tests. Beta
omits formal release qualification; RC runs the exact-source `pr-fast` gate.

## Detailed Roadmap

1. Map the existing release contract parser, candidate workflow, stable tag
   handler, PyPI Trusted Publisher path, and release tests. Confirm stable
   contracts remain byte-for-byte unchanged.
2. Design one reusable Beta/RC contract/profile selected by a PEP 440 version
   and channel, separate from the 12 historical stable contracts.
3. Implement the pre-release candidate and publication path using the existing
   trusted PyPI workflow/environment. Ensure stable tag handling safely
   excludes PEP 440 pre-release tags.
4. Add tests for version/channel validation, workflow routing, hash-bound
   payload verification, PyPI/GitHub targets, and stable-path non-regression.
5. Document Beta/RC behavior, RC scope freeze, deferred conda-forge/Zenodo,
   and the non-publication boundary for this PR. Open a PR; do not publish or
   create a release tag.

## Testing & Verification Plan

- Focused tests for the new pre-release contract and release workflow.
- Existing release contract, workflow, evidence, and release validation tests.
- Ruff and YAML/JSON structured-data checks for modified files.
- PR CI, including existing stable-release regression gates.
- No tag creation, GitHub release creation, TestPyPI/PyPI upload, or Zenodo
  operation.

## Models, Recommended Skills, and Effort Estimates

- Model: current GPT-6 Codex session; no subagents requested or required.
- Skills: `setup_plan`, `collaborative_design`, `prep_release`,
  `gwexpy_conda_jobs`, `estimate_effort`, `suggest_next`.
- Estimate: 90–150 minutes, high quota; the largest uncertainty is safely
  routing the existing tag-triggered stable workflow without altering its
  version-specific contracts or Trusted Publisher binding.

## Status

- [x] User-approved Beta/RC policy recorded.
- [ ] Release architecture mapped and implementation complete.
- [ ] Focused tests, stable-path regression checks, and PR CI complete.
- [ ] Implementation PR opened; publication remains deferred.
