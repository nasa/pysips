import pickle

import numpy as np
import pytest

from pysips import PysipsRegressor, SamplingDiagnostics

NUM_MCMC_SAMPLES = 3
NUM_PARTICLES = 20
MAX_SMC_STEPS = 5


@pytest.fixture
def data():
    X = np.c_[np.linspace(0, 2 * np.pi, 21)]
    y = (np.sin(X) * 2 + 4).flatten() + np.random.default_rng(34).normal(0, 0.5, 21)
    return X, y


def _regressor(checkpoint_file=None):
    return PysipsRegressor(
        operators=["+", "*", "sin"],
        max_complexity=12,
        num_particles=NUM_PARTICLES,
        num_mcmc_samples=NUM_MCMC_SAMPLES,
        max_equation_evals=MAX_SMC_STEPS * NUM_PARTICLES * NUM_MCMC_SAMPLES,
        random_state=7,
        checkpoint_file=checkpoint_file,
        show_progress_bar=False,
    )


def _read_steps(path):
    steps = []
    with open(path, "rb") as file:
        while True:
            try:
                steps.append(pickle.load(file))
            except EOFError:
                return steps


def _write_steps(path, steps):
    with open(path, "wb") as file:
        for step in steps:
            pickle.dump(step, file, pickle.HIGHEST_PROTOCOL)


def _assert_well_formed(diag):
    n_steps = len(diag.phis)
    assert isinstance(diag, SamplingDiagnostics)
    assert n_steps > 0
    assert diag.mutation_ratios.shape == (n_steps,)
    assert diag.acceptance_rates.shape == (n_steps, NUM_MCMC_SAMPLES)
    assert diag.phis[0] > 0
    assert diag.phis[-1] == 1.0
    assert np.all(np.diff(diag.phis) > 0)


def test_fit_without_checkpoint_records_diagnostics(data):
    regressor = _regressor().fit(*data)

    diag = regressor.diagnostics_
    _assert_well_formed(diag)
    assert np.all((diag.mutation_ratios >= 0) & (diag.mutation_ratios <= 1))
    assert np.all((diag.acceptance_rates >= 0) & (diag.acceptance_rates <= 1))


def test_checkpointed_fit_stores_diagnostics_in_each_step(data, tmp_path):
    checkpoint = tmp_path / "run.pkl"
    diag = _regressor(checkpoint).fit(*data).diagnostics_

    _assert_well_formed(diag)
    smc_steps = _read_steps(checkpoint)[1:]
    assert len(smc_steps) == len(diag.phis)
    for i, step in enumerate(smc_steps):
        assert step.attrs["phi"] == diag.phis[i]
        assert step.attrs["mutation_ratio"] == diag.mutation_ratios[i]
        np.testing.assert_array_equal(
            step.attrs["acceptance_rates"], diag.acceptance_rates[i]
        )
    assert not np.any(np.isnan(diag.acceptance_rates))


def test_resumed_fit_reports_full_history(data, tmp_path):
    checkpoint = tmp_path / "run.pkl"
    full = _regressor(checkpoint).fit(*data).diagnostics_
    steps = _read_steps(checkpoint)
    assert len(steps) > 2, "need at least two SMC steps to simulate a restart"

    num_kept = 2  # initial population and first SMC step
    _write_steps(checkpoint, steps[:num_kept])
    resumed = _regressor(checkpoint).fit(*data).diagnostics_

    _assert_well_formed(resumed)
    assert resumed.phis[0] == full.phis[0]
    assert resumed.mutation_ratios[0] == full.mutation_ratios[0]
    np.testing.assert_array_equal(
        resumed.acceptance_rates[0], full.acceptance_rates[0]
    )
    assert len(_read_steps(checkpoint)) == len(resumed.phis) + 1


def test_resume_from_checkpoint_without_acceptance_rates(data, tmp_path):
    checkpoint = tmp_path / "run.pkl"
    _regressor(checkpoint).fit(*data)
    steps = _read_steps(checkpoint)

    num_kept = 2
    old_style = steps[:num_kept]
    for step in old_style:
        step.attrs.pop("acceptance_rates", None)
    _write_steps(checkpoint, old_style)

    resumed = _regressor(checkpoint).fit(*data).diagnostics_

    _assert_well_formed(resumed)
    assert np.all(np.isnan(resumed.acceptance_rates[0]))
    assert not np.any(np.isnan(resumed.acceptance_rates[1:]))
