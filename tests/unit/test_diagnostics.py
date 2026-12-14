import numpy as np
import pytest

from pysips import SamplingDiagnostics

INITIAL_ATTRS = {"phi": 0, "mutation_ratio": 0, "total_unnorm_log_weight": 0.0}


def _smc_step_attrs(phi, mutation_ratio, acceptance_rates=None):
    attrs = {"phi": phi, "mutation_ratio": mutation_ratio}
    if acceptance_rates is not None:
        attrs["acceptance_rates"] = acceptance_rates
    return attrs


def test_excludes_initial_population_and_aligns_fields():
    step_attrs = [
        INITIAL_ATTRS,
        _smc_step_attrs(0.2, 0.9, [0.8, 0.6, 0.4]),
        _smc_step_attrs(1.0, 0.5, [0.3, 0.2, 0.1]),
    ]

    diag = SamplingDiagnostics.from_step_attrs(step_attrs, num_mcmc_samples=3)

    np.testing.assert_array_equal(diag.phis, [0.2, 1.0])
    np.testing.assert_array_equal(diag.mutation_ratios, [0.9, 0.5])
    np.testing.assert_array_equal(
        diag.acceptance_rates, [[0.8, 0.6, 0.4], [0.3, 0.2, 0.1]]
    )


def test_missing_acceptance_rates_are_nan_rows():
    step_attrs = [
        INITIAL_ATTRS,
        _smc_step_attrs(0.2, 0.9),
        _smc_step_attrs(1.0, 0.5, [0.3, 0.2]),
    ]

    diag = SamplingDiagnostics.from_step_attrs(step_attrs, num_mcmc_samples=2)

    assert diag.acceptance_rates.shape == (2, 2)
    assert np.all(np.isnan(diag.acceptance_rates[0]))
    np.testing.assert_array_equal(diag.acceptance_rates[1], [0.3, 0.2])


def test_rows_of_different_lengths_are_nan_padded():
    step_attrs = [
        INITIAL_ATTRS,
        _smc_step_attrs(0.2, 0.9, [0.5, 0.4, 0.3]),
        _smc_step_attrs(1.0, 0.5, [0.3]),
    ]

    diag = SamplingDiagnostics.from_step_attrs(step_attrs, num_mcmc_samples=1)

    np.testing.assert_array_equal(
        diag.acceptance_rates, [[0.5, 0.4, 0.3], [0.3, np.nan, np.nan]]
    )


@pytest.mark.parametrize("step_attrs", [[], [INITIAL_ATTRS]])
def test_no_smc_steps_gives_empty_arrays(step_attrs):
    diag = SamplingDiagnostics.from_step_attrs(step_attrs, num_mcmc_samples=4)

    assert diag.phis.shape == (0,)
    assert diag.mutation_ratios.shape == (0,)
    assert diag.acceptance_rates.shape == (0, 4)


def test_is_immutable():
    diag = SamplingDiagnostics.from_step_attrs(
        [INITIAL_ATTRS, _smc_step_attrs(1.0, 0.5, [0.3])], num_mcmc_samples=1
    )

    with pytest.raises(AttributeError):
        diag.phis = np.array([0.5])
    with pytest.raises(ValueError):
        diag.acceptance_rates[0, 0] = 0.0
