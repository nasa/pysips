"""
Sampling Diagnostics for PySIPS fits.

This module defines :class:`SamplingDiagnostics`, the per-SMC-Step record of
the tempering parameter (phi), Mutation Ratio, and Acceptance Rates produced
by a fit. It is returned by :func:`pysips.sampler.sample` and stored on a
fitted :class:`pysips.PysipsRegressor` as ``diagnostics_``.

Every array is indexed by SMC Step, and the initial population (which has no
mutation phase) is excluded, so index ``i`` refers to the same SMC Step in
every field.

Example
-------
>>> regressor.fit(X, y)
>>> diag = regressor.diagnostics_
>>> diag.phis[-1]
1.0
>>> diag.acceptance_rates.mean(axis=1)  # mean Acceptance Rate per SMC Step
"""

from dataclasses import dataclass

import numpy as np

ACCEPTANCE_RATES_KEY = "acceptance_rates"


@dataclass(frozen=True, eq=False)
class SamplingDiagnostics:
    """Per-SMC-Step diagnostics of a PySIPS sampling run.

    Attributes
    ----------
    phis : numpy.ndarray of shape (n_smc_steps,)
        Tempering parameter (phi) reached at each SMC Step.
    mutation_ratios : numpy.ndarray of shape (n_smc_steps,)
        Fraction of particles that changed at least once during each SMC
        Step's mutation phase.
    acceptance_rates : numpy.ndarray of shape (n_smc_steps, num_mcmc_samples)
        Fraction of particles whose proposal was accepted in each MCMC
        Iteration of each SMC Step. Rows are ``NaN`` for SMC Steps whose
        Acceptance Rates were not recorded (e.g., steps restored from a
        checkpoint written by an older version of PySIPS).

    Notes
    -----
    Arrays are read-only.
    """

    phis: np.ndarray
    mutation_ratios: np.ndarray
    acceptance_rates: np.ndarray

    def __post_init__(self):
        for array in (self.phis, self.mutation_ratios, self.acceptance_rates):
            array.setflags(write=False)

    @classmethod
    def from_step_attrs(cls, step_attrs, num_mcmc_samples):
        """Build diagnostics from the ``attrs`` of each saved SMC Step.

        Parameters
        ----------
        step_attrs : list of dict
            The ``attrs`` dictionary of every saved step, in order, starting
            with the initial population (which is excluded from the result).
        num_mcmc_samples : int
            Number of MCMC Iterations per SMC Step, used to size rows for
            steps without recorded Acceptance Rates.

        Returns
        -------
        SamplingDiagnostics
        """
        smc_steps = step_attrs[1:]
        rows = [attrs.get(ACCEPTANCE_RATES_KEY) for attrs in smc_steps]
        width = max([num_mcmc_samples] + [len(r) for r in rows if r is not None])
        acceptance_rates = np.full((len(rows), width), np.nan)
        for i, row in enumerate(rows):
            if row is not None:
                acceptance_rates[i, : len(row)] = row

        return cls(
            phis=np.array([attrs["phi"] for attrs in smc_steps], dtype=float),
            mutation_ratios=np.array(
                [attrs["mutation_ratio"] for attrs in smc_steps], dtype=float
            ),
            acceptance_rates=acceptance_rates,
        )
