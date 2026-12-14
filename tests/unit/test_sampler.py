import pickle

import numpy as np
import pytest

from pysips.diagnostics import SamplingDiagnostics
from pysips.sampler import (
    _DiagnosticMutator,
    _read_checkpoint_step_attrs,
    _SingleStepStorage,
    sample,
    run_smc,
)

IMPORTMODULE = sample.__module__
PRIORMODULE = "pysips.priors.improper_uniform_prior"


@pytest.fixture
def sampler_mocks(mocker):
    """Fixture that sets up common mocks for the samplers tests."""
    # Mock all the dependencies - patch at source to avoid lazy import issues
    mocker.patch("pysips.priors.improper_uniform_prior.ImproperUniformPrior")
    mocker.patch(f"{IMPORTMODULE}.Metropolis")
    mock_kernel = mocker.patch(f"{IMPORTMODULE}.VectorMCMCKernel")

    # Mock the samplers
    mock_fixed_time_sampler = mocker.patch(f"{IMPORTMODULE}.FixedTimeSampler")
    mock_max_step_sampler = mocker.patch(f"{IMPORTMODULE}.MaxStepSampler")
    mock_adaptive_sampler = mocker.patch(f"{IMPORTMODULE}.AdaptiveSampler")

    # Configure mock samplers with common behavior
    for sampler_mock in [
        mock_fixed_time_sampler,
        mock_max_step_sampler,
        mock_adaptive_sampler,
    ]:
        mock_instance = mocker.Mock()
        mock_step = mocker.Mock(
            params=np.array([[1]]),
            log_likes=np.array([[0.5]]),
        )
        mock_instance.sample.return_value = (mocker.Mock(), None)
        mock_instance.step = mock_step
        mock_instance.phi_sequence = [1.0]
        mock_instance._mutator = mocker.Mock()
        sampler_mock.return_value = mock_instance

    # Mock likelihood
    mock_likelihood = mocker.Mock(return_value=1.0)

    return {
        "kernel": mock_kernel,
        "fixed_time_sampler": mock_fixed_time_sampler,
        "max_step_sampler": mock_max_step_sampler,
        "adaptive_sampler": mock_adaptive_sampler,
        "likelihood": mock_likelihood,
    }


class TestSampleFunction:
    def test_default_kwargs(self, mocker):
        mock_run_smc = mocker.patch(
            f"{IMPORTMODULE}.run_smc",
            return_value=("mock_models", "mock_likelihoods"),
        )

        likelihood = lambda x: x
        proposal = object()
        prior = object()
        seed = 42

        result = sample(likelihood, proposal, prior, seed=seed)

        assert result == ("mock_models", "mock_likelihoods")

        mock_run_smc.assert_called_once()
        args, _ = mock_run_smc.call_args

        assert args[0] == likelihood
        assert args[1] == proposal
        assert args[2] == prior
        assert args[3] is None  # max_time
        assert args[4] is None  # max_equation_evals
        assert args[5] is False  # multiprocess

        kwargs_passed = args[6]
        rng_passed = args[7]
        checkpoint_file_passed = args[8]
        show_progress_bar_passed = args[9]

        assert kwargs_passed == {"num_particles": 5000, "num_mcmc_samples": 10}
        assert isinstance(rng_passed, np.random.Generator)
        assert checkpoint_file_passed is None
        assert show_progress_bar_passed is True

    def test_custom_kwargs(self, mocker):
        mock_run_smc = mocker.patch(
            f"{IMPORTMODULE}.run_smc", return_value=("mock_models", "mock_likelihoods")
        )

        likelihood = lambda x: x
        proposal = object()
        custom_kwargs = {"num_particles": 100, "num_mcmc_samples": 3}
        prior = object()

        result = sample(likelihood, proposal, prior, kwargs=custom_kwargs, seed=24)

        assert result == ("mock_models", "mock_likelihoods")
        mock_run_smc.assert_called_once()

        args, _ = mock_run_smc.call_args
        assert args[0] == likelihood
        assert args[1] == proposal
        assert args[2] == prior
        assert args[3] is None  # max_time
        assert args[4] is None  # max_equation_evals
        assert args[5] is False  # multiprocess
        assert args[6] == custom_kwargs
        # args[7] is rng
        assert args[8] is None  # checkpoint_file
        assert args[9] is True  # show_progress_bar (default)

    def test_show_progress_bar_false(self, mocker):
        """Test that show_progress_bar=False gets passed through correctly."""
        mock_run_smc = mocker.patch(
            f"{IMPORTMODULE}.run_smc", return_value=("mock_models", "mock_likelihoods")
        )

        likelihood = lambda x: x
        proposal = object()
        prior = object()

        result = sample(likelihood, proposal, prior, show_progress_bar=False, seed=42)

        assert result == ("mock_models", "mock_likelihoods")
        mock_run_smc.assert_called_once()

        args, _ = mock_run_smc.call_args
        assert args[0] == likelihood
        assert args[1] == proposal
        assert args[2] == prior
        assert args[3] is None  # max_time
        assert args[4] is None  # max_equation_evals
        assert args[5] is False  # multiprocess
        # args[6] is kwargs
        # args[7] is rng
        assert args[8] is None  # checkpoint_file
        assert args[9] is False  # show_progress_bar (explicitly set to False)


class TestRunSMC:
    @pytest.mark.parametrize("multiproc", [True, False])
    def test_functionality(self, mocker, multiproc):
        mock_rng_instance = mocker.Mock(name="rngInstance")
        mock_rng = mocker.patch(
            f"{IMPORTMODULE}.np.random.default_rng", return_value=mock_rng_instance
        )

        mock_mcmc_instance = mocker.Mock(name="MetropolisInstance")
        mock_metropolis = mocker.patch(
            f"{IMPORTMODULE}.Metropolis", return_value=mock_mcmc_instance
        )

        mock_kernel_instance = mocker.Mock(name="VectorMCMCKernelInstance")
        mock_vector_kernel = mocker.patch(
            f"{IMPORTMODULE}.VectorMCMCKernel", return_value=mock_kernel_instance
        )

        mock_sampler_instance = mocker.Mock(name="AdaptiveSamplerInstance")
        mock_adaptive_sampler = mocker.patch(
            f"{IMPORTMODULE}.AdaptiveSampler", return_value=mock_sampler_instance
        )

        dummy_params = np.array([[1], [2], [3]])
        dummy_log_likes = np.array([[10], [20], [30]])
        dummy_step = mocker.Mock(params=dummy_params, log_likes=dummy_log_likes)
        mock_sampler_instance.sample.return_value = (mocker.Mock(), None)
        mock_sampler_instance.step = dummy_step
        inner_mutator = mock_sampler_instance._mutator

        likelihood = mocker.Mock(side_effect=lambda x: x * 10)

        proposal = "proposal"
        prior = "prior"
        kwargs = {"num_particles": 3, "num_mcmc_samples": 4}

        models, likelihoods, diagnostics = sample(
            likelihood,
            proposal,
            prior,
            multiprocess=multiproc,
            kwargs=kwargs,
            seed=0,
        )

        mock_metropolis.assert_called_once_with(
            likelihood=likelihood,
            proposal=proposal,
            prior=prior,
            multiprocess=multiproc,
        )

        mock_vector_kernel.assert_called_once_with(
            mock_mcmc_instance, param_order=["f"], rng=mock_rng_instance
        )

        mock_adaptive_sampler.assert_called_once_with(
            mock_kernel_instance, show_progress_bar=True
        )

        mock_sampler_instance.sample.assert_called_once_with(**kwargs)

        assert inner_mutator._compute_cov is False
        assert isinstance(mock_sampler_instance._mutator, _DiagnosticMutator)

        expected_models = dummy_params[:, 0].tolist()
        assert models == expected_models

        expected_likelihoods = dummy_log_likes.ravel().tolist()
        assert likelihoods == expected_likelihoods

        # the mocked sampler saves no steps, so diagnostics are empty
        assert isinstance(diagnostics, SamplingDiagnostics)
        assert diagnostics.phis.shape == (0,)
        assert diagnostics.mutation_ratios.shape == (0,)
        assert diagnostics.acceptance_rates.shape == (0, 4)


class TestDiagnosticsRecording:
    def test_diagnostic_mutator_adds_acceptance_rates_to_attrs(self, mocker):
        new_particles = mocker.Mock(attrs={"phi": 0.5, "mutation_ratio": 0.2})
        inner = mocker.Mock()
        inner.mutate.return_value = new_particles
        mcmc = mocker.Mock(last_acceptance_rates=[0.1, 0.3])

        result = _DiagnosticMutator(inner, mcmc).mutate("particles", 2)

        inner.mutate.assert_called_once_with("particles", 2)
        assert result is new_particles
        assert result.attrs == {
            "phi": 0.5,
            "mutation_ratio": 0.2,
            "acceptance_rates": [0.1, 0.3],
        }

    def test_single_step_storage_keeps_attrs_of_every_step(self, mocker):
        storage = _SingleStepStorage()
        steps = [
            mocker.Mock(attrs={"phi": 0, "mutation_ratio": 0}),
            mocker.Mock(
                attrs={"phi": 1, "mutation_ratio": 0.5, "acceptance_rates": [0.4]}
            ),
        ]
        for step in steps:
            storage.save_step(step)

        assert len(storage) == 1
        assert storage[-1] is steps[-1]
        assert storage.step_attrs == [step.attrs for step in steps]

    def test_read_checkpoint_step_attrs_streams_all_steps(self, tmp_path):
        checkpoint = tmp_path / "run.pkl"
        attrs = [
            {"phi": 0, "mutation_ratio": 0},
            {"phi": 0.3, "mutation_ratio": 0.6, "acceptance_rates": [0.5, 0.25]},
            {"phi": 1.0, "mutation_ratio": 0.4, "acceptance_rates": [0.2, 0.1]},
        ]
        with open(checkpoint, "wb") as file:
            for step_attrs in attrs:
                pickle.dump(_PickleableStep(step_attrs), file)

        assert _read_checkpoint_step_attrs(checkpoint) == attrs


class _PickleableStep:
    def __init__(self, attrs):
        self.attrs = attrs


class TestSampleLimits:
    def test_both_sample_limits_passed_through(self, mocker):
        """Test that both max_time and max_equation_evals are passed through."""
        mock_run_smc = mocker.patch(
            f"{IMPORTMODULE}.run_smc",
            return_value=("mock_models", "mock_likelihoods", "mock_phis"),
        )

        likelihood = lambda x: x
        proposal = object()
        prior = object()
        max_time = 30.0
        max_equation_evals = 5000

        sample(
            likelihood,
            proposal,
            prior,
            max_time=max_time,
            max_equation_evals=max_equation_evals,
        )

        mock_run_smc.assert_called_once()
        args, _ = mock_run_smc.call_args
        assert args[3] == max_time
        assert args[4] == max_equation_evals

    def test_fixed_time_sampler_when_max_time_specified(self, mocker, sampler_mocks):
        """Test that FixedTimeSampler is used when max_time is specified."""
        max_time = 60.0

        run_smc(
            likelihood=sampler_mocks["likelihood"],
            proposal="proposal",
            prior=None,
            max_time=max_time,
            max_equation_evals=None,
            multiprocess=False,
            kwargs={"num_particles": 10, "num_mcmc_samples": 5},
            rng=mocker.Mock(),
            checkpoint_file=None,
            show_progress_bar=True,
        )

        # Verify FixedTimeSampler was used
        sampler_mocks["fixed_time_sampler"].assert_called_once_with(
            sampler_mocks["kernel"].return_value, max_time, show_progress_bar=True
        )
        sampler_mocks["max_step_sampler"].assert_not_called()
        sampler_mocks["adaptive_sampler"].assert_not_called()

    def test_max_step_sampler_when_max_equation_evals_specified(
        self, mocker, sampler_mocks
    ):
        """Test that MaxStepSampler is used when max_equation_evals is specified (and max_time is None)."""
        max_equation_evals = 10000
        num_particles = 100
        num_mcmc_samples = 10
        expected_max_steps = 10

        run_smc(
            likelihood=sampler_mocks["likelihood"],
            proposal="proposal",
            prior=None,
            max_time=None,
            max_equation_evals=max_equation_evals,
            multiprocess=False,
            kwargs={
                "num_particles": num_particles,
                "num_mcmc_samples": num_mcmc_samples,
            },
            rng=mocker.Mock(),
            checkpoint_file=None,
            show_progress_bar=True,
        )

        sampler_mocks["max_step_sampler"].assert_called_once_with(
            sampler_mocks["kernel"].return_value,
            max_steps=expected_max_steps,
            show_progress_bar=True,
        )
        sampler_mocks["fixed_time_sampler"].assert_not_called()
        sampler_mocks["adaptive_sampler"].assert_not_called()

    def test_adaptive_sampler_when_no_limits_specified(self, mocker, sampler_mocks):
        """Test that AdaptiveSampler is used when neither max_time nor max_equation_evals is specified."""
        run_smc(
            likelihood=sampler_mocks["likelihood"],
            proposal="proposal",
            prior=None,
            max_time=None,
            max_equation_evals=None,
            multiprocess=False,
            kwargs={"num_particles": 10, "num_mcmc_samples": 5},
            rng=mocker.Mock(),
            checkpoint_file=None,
            show_progress_bar=True,
        )

        sampler_mocks["adaptive_sampler"].assert_called_once_with(
            sampler_mocks["kernel"].return_value, show_progress_bar=True
        )
        sampler_mocks["fixed_time_sampler"].assert_not_called()
        sampler_mocks["max_step_sampler"].assert_not_called()

    def test_max_time_takes_precedence_over_max_equation_evals(
        self, mocker, sampler_mocks
    ):
        """Test that max_time takes precedence when both max_time and max_equation_evals are specified."""
        max_time = 30.0
        max_equation_evals = 5000

        run_smc(
            likelihood=sampler_mocks["likelihood"],
            proposal="proposal",
            prior=None,
            max_time=max_time,
            max_equation_evals=max_equation_evals,
            multiprocess=False,
            kwargs={"num_particles": 10, "num_mcmc_samples": 5},
            rng=mocker.Mock(),
            checkpoint_file=None,
            show_progress_bar=True,
        )

        sampler_mocks["fixed_time_sampler"].assert_called_once_with(
            sampler_mocks["kernel"].return_value, max_time, show_progress_bar=True
        )
        sampler_mocks["max_step_sampler"].assert_not_called()
        sampler_mocks["adaptive_sampler"].assert_not_called()

    @pytest.mark.parametrize(
        "max_equation_evals,num_particles,num_mcmc_samples,expected_max_steps",
        [
            (10000, 100, 10, 10),
            (5000, 50, 5, 20),
            (1000, 25, 4, 10),
        ],
    )
    def test_max_steps_calculation_correct(
        self,
        mocker,
        sampler_mocks,
        max_equation_evals,
        num_particles,
        num_mcmc_samples,
        expected_max_steps,
    ):
        """Test that max_steps is calculated correctly for MaxStepSampler."""
        run_smc(
            likelihood=sampler_mocks["likelihood"],
            proposal="proposal",
            prior=None,
            max_time=None,
            max_equation_evals=max_equation_evals,
            multiprocess=False,
            kwargs={
                "num_particles": num_particles,
                "num_mcmc_samples": num_mcmc_samples,
            },
            rng=mocker.Mock(),
            checkpoint_file=None,
            show_progress_bar=True,
        )

        sampler_mocks["max_step_sampler"].assert_called_once_with(
            sampler_mocks["kernel"].return_value,
            max_steps=expected_max_steps,
            show_progress_bar=True,
        )

    @pytest.mark.parametrize(
        "max_time,max_equation_evals,expected_sampler",
        [
            # AdaptiveSampler case
            (None, None, "adaptive_sampler"),
            # FixedTimeSampler case
            (30.0, None, "fixed_time_sampler"),
            # MaxStepSampler case
            (None, 1000, "max_step_sampler"),
        ],
    )
    def test_show_progress_bar_false_passed_to_samplers(
        self, mocker, sampler_mocks, max_time, max_equation_evals, expected_sampler
    ):
        """Test that show_progress_bar=False gets passed to the samplers correctly."""
        # For MaxStepSampler case, we need specific particle/mcmc values to get expected_max_steps=10
        if max_equation_evals is not None:
            num_particles = 25
            num_mcmc_samples = 4
            expected_max_steps = 10
        else:
            num_particles = 10
            num_mcmc_samples = 5

        run_smc(
            likelihood=sampler_mocks["likelihood"],
            proposal="proposal",
            prior=None,
            max_time=max_time,
            max_equation_evals=max_equation_evals,
            multiprocess=False,
            kwargs={
                "num_particles": num_particles,
                "num_mcmc_samples": num_mcmc_samples,
            },
            rng=mocker.Mock(),
            checkpoint_file=None,
            show_progress_bar=False,
        )

        # Check the expected sampler was called correctly
        if expected_sampler == "adaptive_sampler":
            sampler_mocks[expected_sampler].assert_called_once_with(
                sampler_mocks["kernel"].return_value, show_progress_bar=False
            )
        elif expected_sampler == "fixed_time_sampler":
            sampler_mocks[expected_sampler].assert_called_once_with(
                sampler_mocks["kernel"].return_value, max_time, show_progress_bar=False
            )
        elif expected_sampler == "max_step_sampler":
            sampler_mocks[expected_sampler].assert_called_once_with(
                sampler_mocks["kernel"].return_value,
                max_steps=expected_max_steps,
                show_progress_bar=False,
            )

        # Verify other samplers were not called
        for sampler_name in [
            "adaptive_sampler",
            "fixed_time_sampler",
            "max_step_sampler",
        ]:
            if sampler_name != expected_sampler:
                sampler_mocks[sampler_name].assert_not_called()
