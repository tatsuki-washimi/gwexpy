# Issue #956: Transient FFT/IFFT Nyquist Round-Trip

## Objectives & Goals

Fix the even-length transient FFT/IFFT amplitude loss without changing the
forward spectrum convention or GWpy-compatible defaults. Use the effective FFT
length, including zero padding, when identifying the Nyquist bin.

## Detailed Roadmap

1. Inspect #956, #953, PR #954, #705, implementation, tests, and spectral
   conventions documentation. Reproduce the reported failure on latest `main`.
2. Add failing tests for even/odd spectra, boundary and interior components,
   padding, crop behavior, units, axes, epoch, and auto/explicit inverse modes.
3. Correct only the transient inverse normalization and update focused tests,
   bilingual spectral-conventions text, and the Unreleased changelog.
4. Run focused regression tests, documentation example checks, style checks,
   and the bilingual published-docs build; review the complete diff and open a
   PR for CI and human review.

## Testing & Verification Plan

- Reproduce an alternating sequence at `N=16`; verify the pre-fix amplitude
  loss and post-fix sample-level round trip.
- Run transient IFFT, time-reference, and spectral-conventions example tests.
- Run Ruff check and format checks on modified Python files.
- Build the published bilingual documentation with notebook execution disabled.
- Run `git diff --check`, inspect the complete diff, and record required CI
  results in the PR audit manifest.

## Models, Recommended Skills, and Effort Estimates

- Model: current GPT-6 Codex session; no subagents required for this bounded
  correction.
- Skills: `setup_plan`, `gwexpy_conda_jobs`, `verify_physics`, `manage_docs`.
- Estimate: 25–40 minutes, medium quota; the acceptance criteria are explicit,
  with the main uncertainty being the bilingual docs build environment.
- The user authorized implementation, validation, commit, push, and PR creation;
  proceed without a plan-selection pause.

## Status

- [x] Reproduced the half-amplitude Nyquist defect on latest `main`.
- [x] Added regression tests and corrected transient inverse scaling.
- [x] Updated English/Japanese spectral conventions and Unreleased changelog.
- [ ] Complete validation, audit manifest, commit, push, and PR/CI follow-up.
