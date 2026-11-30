"""Regression tests for production update, sampling, and stopping semantics."""

from collections import Counter
import math
from unittest.mock import Mock

import numpy as np
import pytest

from pysips.priors import iterative_fitting as fitting


def test_pooled_head_tail_update_compensates_the_anchor(monkeypatch):
    corpus = {1: 0.50, 2: 0.30, 3: 0.19, 4: 0.009, 5: 0.001}
    monkeypatch.setattr(
        fitting, "sample_sizes", lambda *args: Counter({1: 50, 2: 30, 3: 10, 4: 10})
    )
    zeta, history = fitting.fit_iterations(
        corpus,
        fitting.FitConfig(
            sample_size=100, n_iters=1, eta=1, tail_eta=0.25,
            cold_start_slope=-2, count_floor=0,
        ),
        fitting.SamplingConfig((15,), 1),
    )
    anchor_delta = math.log((10.5 / 102) / corpus[3])
    slope = -2 + 0.25 * math.log((10.5 / 102) / 0.01) - anchor_delta
    assert history["tail_cutoff"] == 3
    assert zeta[3] == pytest.approx(-6 + anchor_delta)
    assert zeta[4] - zeta[3] == pytest.approx(slope)
    assert zeta[5] - zeta[3] == pytest.approx(2 * slope)
    entry = history["iterations"][0]
    assert entry["smoothed_tail_mass"] == pytest.approx(10.5 / 102)
    assert entry["size_counts"] == {1: 50, 2: 30, 3: 10, 4: 10}
    assert history["stopping_reason"] == "iteration_budget"


def test_empty_tail_uses_target_distance_and_respects_count_floor(monkeypatch):
    corpus = {1: 0.8, 2: 0.19, 3: 0.009, 4: 0.001}
    monkeypatch.setattr(fitting, "sample_sizes", lambda *args: Counter({1: 100}))
    zeta, history = fitting.fit_iterations(
        corpus,
        fitting.FitConfig(
            sample_size=100, n_iters=1, eta=0.5, count_floor=10, cold_start_slope=-1,
        ),
        fitting.SamplingConfig((15,), 1),
    )
    assert zeta[2] == -2
    distance = (0.009 + 2 * 0.001) / 0.01
    slope = -1 + 0.5 * math.log((0.5 / 101.5) / 0.01) / distance
    assert zeta[3] - zeta[2] == pytest.approx(slope)
    assert history["iterations"][0]["sampled_tail_mass"] == 0


def test_schedule_cap_delayed_tail_and_plateau_stopping(monkeypatch):
    def sample(_zeta, _histogram, _sampling, _config, budget, _rng):
        return Counter({1: budget})

    monkeypatch.setattr(fitting, "sample_sizes", sample)
    _, history = fitting.fit_iterations(
        {1: 0.995, 2: 0.005},
        fitting.FitConfig(
            sample_size=5, sample_splits=2, n_iters=10, sample_size_mult=2,
            max_sample_size=13, eta=0.5, eta_mult=0.5, min_eta=0.1,
            tail_eta=0.25, tail_start_iteration=2, tol_kl=1e-8,
            cold_start_slope=-1,
        ),
        fitting.SamplingConfig((15,), 1),
    )
    entries = history["iterations"]
    assert [entry["sample_size"] for entry in entries] == [5, 10, 13, 13]
    assert [entry["split_sample_sizes"] for entry in entries] == [
        [3, 2], [5, 5], [7, 6], [7, 6],
    ]
    assert [entry["eta"] for entry in entries] == [0.5, 0.25, 0.125, 0.1]
    assert [entry["tail_eta"] for entry in entries] == [0.25, 0.25, 0.25, 0.125]
    assert [entry["tail_fit_active"] for entry in entries] == [False, False, True, True]
    assert entries[0]["tail_slope"] == entries[1]["tail_slope"] == -1
    assert history["stopping_reason"] == "kl_plateau"


def test_warm_start_uses_fixed_head_window_slope(monkeypatch):
    sampled = {}

    def sample(zeta, *_args):
        sampled.update(zeta)
        return Counter({1: 50, 2: 30, 3: 10, 4: 9, 5: 1})

    monkeypatch.setattr(fitting, "sample_sizes", sample)
    fitting.fit_iterations(
        {1: 0.5, 2: 0.3, 3: 0.1, 4: 0.09, 5: 0.01},
        fitting.FitConfig(sample_size=100, n_iters=1, tail_fit_window=3),
        fitting.SamplingConfig((15,), 1),
        warm_start={1: 11, 2: 10, 3: 8, 4: 7, 5: 100},
    )
    assert sampled[5] == pytest.approx(5.5)


@pytest.mark.parametrize("settings,expected", [
    ({}, {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}),
    ({"cold_start_slope": -1.5, "initial_tail_slope": -0.5},
     {1: -1.5, 2: -3, 3: -4.5, 4: -5, 5: -5.5}),
])
def test_initial_draw_uses_flat_default_or_explicit_slopes(monkeypatch, settings, expected):
    observed = {}

    def sample(zeta, *_args):
        observed.update(zeta)
        return Counter({1: 50, 2: 30, 3: 19, 4: 1})

    monkeypatch.setattr(fitting, "sample_sizes", sample)
    fitting.fit_iterations(
        {1: 0.5, 2: 0.3, 3: 0.19, 4: 0.009, 5: 0.001},
        fitting.FitConfig(sample_size=100, n_iters=1, **settings),
        fitting.SamplingConfig((15,), 1),
    )
    assert observed == expected


def test_parallel_counts_are_pooled_and_seeded_independently(monkeypatch):
    pool = Mock()
    pool.__enter__ = Mock(return_value=pool)
    pool.__exit__ = Mock(return_value=False)
    pool.starmap.return_value = [Counter({1: 3}), Counter({2: 2})]
    context = Mock()
    context.Pool.return_value = pool
    get_context = Mock(return_value=context)
    monkeypatch.setattr(fitting.multiprocessing, "get_context", get_context)
    arguments = ({1: 0, 2: 0}, {1: -1, 2: -1}, fitting.SamplingConfig((15,), 1),
                 fitting.FitConfig(sample_size=5, sample_splits=2), 5)
    result = fitting.sample_sizes(*arguments, np.random.default_rng(7))
    assert result == Counter({1: 3, 2: 2})
    get_context.assert_called_once_with("spawn")
    context.Pool.assert_called_once_with(processes=2, maxtasksperchild=1)
    tasks = pool.starmap.call_args.args[1]
    assert [task[-2] for task in tasks] == [3, 2]
    first_seeds = [task[-1].generate_state(4).tolist() for task in tasks]
    assert first_seeds[0] != first_seeds[1]
    fitting.sample_sizes(*arguments, np.random.default_rng(7))
    repeated_tasks = pool.starmap.call_args.args[1]
    assert [task[-1].generate_state(4).tolist() for task in repeated_tasks] == first_seeds
    pool.starmap.return_value = [Counter({1: 2}), Counter({2: 2})]
    with pytest.raises(RuntimeError, match="expected 3"):
        fitting.sample_sizes(*arguments, np.random.default_rng(7))


@pytest.mark.parametrize("counts", [Counter(), Counter({1: 4, 9: 1})])
def test_invalid_draw_is_rejected(monkeypatch, counts):
    monkeypatch.setattr(fitting, "sample_sizes", lambda *args: counts)
    with pytest.raises(ValueError, match="zero samples|outside target support"):
        fitting.fit_iterations(
            {1: 1.0}, fitting.FitConfig(sample_size=5, n_iters=1),
            fitting.SamplingConfig((15,), 1),
        )
