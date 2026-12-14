# Changelog

All notable user-facing changes to PySIPS are recorded here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions
follow [Semantic Versioning](https://semver.org/). Breaking changes are marked
**BREAKING**.

Add entries under `[Unreleased]` as changes land. See `docs/releasing.md` for
how the section is finalized at release time.

## [Unreleased]

## [0.4.0] - 2026-12-14

### Added

- Sampling Diagnostics: `pysips.SamplingDiagnostics` records, for each SMC
  step, the phi value, the Mutation Ratio, and the Acceptance Rate of every
  MCMC Iteration. They are recorded with or without checkpointing. They are
  also saved in each checkpointed step, so a resumed fit reports the full
  history. Steps restored from checkpoints written before this change have
  `NaN` Acceptance Rates.

### Changed

- **BREAKING:** `pysips.sampler.sample()` now returns
  `(models, log_likes, diagnostics)`, where `diagnostics` is a
  `SamplingDiagnostics`. It previously returned `(models, log_likes, phis)`.
  The phi sequence is now `diagnostics.phis` and no longer includes the
  initial `phi=0` of the starting population.

### Removed

- **BREAKING:** `PysipsRegressor.phis_` is replaced by
  `PysipsRegressor.diagnostics_`. Use `diagnostics_.phis` instead. Note that
  it no longer has a leading `0`, so `len(regressor.diagnostics_.phis)` is the
  number of SMC steps.

## Earlier versions

Changes in 0.3.0 and earlier are described in the
[GitHub Releases](https://github.com/nasa/pysips/releases).
