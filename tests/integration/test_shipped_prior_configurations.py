"""Resolve every supported built-in Prior configuration from shipped artifacts.

This module is the inventory of built-in configurations the distribution
supports. It only uses public package entry points, so it can also run
against an installed wheel outside the checkout.
"""

import numpy as np
import pytest
from bingo.expressions.agraph import AGraphExpression
from sympy import sympify

from pysips.bingo_construction import BingoConstructionConfig
from pysips.priors.factory import build_prior

BENCHMARK_OPERATORS = ["+", "-", "*", "/", "sqrt", "exp", "log", "sin", "cos", "tanh"]
AM_WEIGHTED_ALL_OPERATORS = ["+", "-", "*", "/", "pow", "sqrt", "|", "exp", "log"]
BINGO_CONFIG = BingoConstructionConfig()

SUPPORTED_CONFIGURATIONS = [
    # Plain priors (no operator or x_dim restriction).
    ("uniform", {}, BENCHMARK_OPERATORS, 3),
    ("bms", {"corpus": "benchmark"}, BENCHMARK_OPERATORS, 3),
    ("bms", {"corpus": "wikipedia"}, BENCHMARK_OPERATORS, 3),
    *[
        ("katz", {"corpus": corpus, "n": n}, BENCHMARK_OPERATORS, 3)
        for corpus, n in [
            ("benchmark", 2),
            ("benchmark", 3),
            ("wikipedia", 1),
            ("wikipedia", 2),
            ("wikipedia", 3),
            ("all_unique", 2),
            ("all_unique", 3),
        ]
    ],
    ("katz", {"corpus": "am_weighted_all", "n": 2}, AM_WEIGHTED_ALL_OPERATORS, 4),
    # Size-calibrated priors (exact corpus, operators, and x_dim).
    *[
        (prior, {"corpus": "benchmark"}, BENCHMARK_OPERATORS, x_dim)
        for prior in ["size_calibrated_uniform", "size_calibrated_katz"]
        for x_dim in [3, 4, 5]
    ],
    (
        "size_calibrated_katz",
        {"corpus": "am_weighted_all"},
        AM_WEIGHTED_ALL_OPERATORS,
        4,
    ),
]

UNSUPPORTED_CONFIGURATIONS = [
    ("size_calibrated_bms", {}, BENCHMARK_OPERATORS, 3, FileNotFoundError),
    ("size_calibrated_uniform", {}, ["+", "*"], 3, FileNotFoundError),
    ("size_calibrated_katz", {}, BENCHMARK_OPERATORS, 2, FileNotFoundError),
    ("size_calibrated_katz", {"n": 3}, BENCHMARK_OPERATORS, 3, ValueError),
    ("size_calibrated_katz", {"normalize": True}, BENCHMARK_OPERATORS, 3, ValueError),
    (
        "size_calibrated_uniform",
        {"corpus": "am_weighted_all"},
        AM_WEIGHTED_ALL_OPERATORS,
        4,
        FileNotFoundError,
    ),
    ("bms", {"corpus": "am_weighted_all"}, BENCHMARK_OPERATORS, 3, FileNotFoundError),
    ("katz", {"corpus": "feynman"}, BENCHMARK_OPERATORS, 3, FileNotFoundError),
]


def _config_id(config):
    prior, params, _, x_dim = config[:4]
    details = ",".join(f"{k}={v}" for k, v in sorted(params.items()))
    return f"{prior}[{details}]-x{x_dim}"


@pytest.mark.parametrize(
    "prior, prior_params, operators, x_dim",
    SUPPORTED_CONFIGURATIONS,
    ids=[_config_id(c) for c in SUPPORTED_CONFIGURATIONS],
)
def test_supported_configuration_resolves_and_scores(
    prior, prior_params, operators, x_dim
):
    resolved = build_prior(
        prior,
        prior_params,
        operators=operators,
        x_dim=x_dim,
        bingo_config=BINGO_CONFIG,
        random_state=0,
    )
    expression = AGraphExpression(equation=sympify("X_0 * X_1 + sqrt(X_2)"))
    log_prob = np.asarray(resolved.logpdf(np.array([expression]))).ravel()
    assert log_prob.shape == (1,)
    assert np.isfinite(log_prob[0])


@pytest.mark.parametrize(
    "prior, prior_params, operators, x_dim, error",
    UNSUPPORTED_CONFIGURATIONS,
    ids=[_config_id(c) for c in UNSUPPORTED_CONFIGURATIONS],
)
def test_unsupported_configuration_fails_explicitly(
    prior, prior_params, operators, x_dim, error
):
    with pytest.raises(error, match="pre-built|pre-fit|mismatch"):
        build_prior(
            prior,
            prior_params,
            operators=operators,
            x_dim=x_dim,
            bingo_config=BINGO_CONFIG,
            random_state=0,
        )
