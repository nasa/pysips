"""Internal Corpus histogram preparation for the Z_k fitting CLI.

Fits candidate distributions and selects by BIC, using the same tree-node
size measure as runtime Prior scoring.
"""

from collections import Counter
import logging
import math

import numpy as np
from scipy import stats
from scipy.special import logsumexp

from bingo.expressions.agraph.evolvable import EvolvableExpression

from .data.load_corpus import load_corpus
from .size_calibrated_prior import _default_size_fn

LOGGER = logging.getLogger(__name__)
_DISTRIBUTIONS = {
    "lognormal": stats.lognorm,
    "gamma": stats.gamma,
    "exponential": stats.expon,
    "weibull": stats.weibull_min,
}


def _fit_parametric(counts: Counter) -> dict:
    observations = np.repeat(
        sorted(counts), [counts[size] for size in sorted(counts)]
    ).astype(float)
    evaluation_sizes = np.arange(1, max(counts) + 1, dtype=float)
    fits = {}
    for name, distribution in _DISTRIBUTIONS.items():
        params = distribution.fit(observations, floc=0)
        log_likelihood = float(np.sum(distribution.logpdf(observations, *params)))
        log_densities = distribution.logpdf(evaluation_sizes, *params)
        if not math.isfinite(log_likelihood) or not np.isfinite(log_densities).all():
            raise ValueError(f"Corpus histogram fit {name!r} produced non-finite values")
        log_pmf = log_densities - logsumexp(log_densities)
        if not np.isfinite(log_pmf).all():
            raise ValueError(f"Corpus histogram fit {name!r} produced invalid probabilities")
        shapes = distribution.shapes.split(", ") if distribution.shapes else []
        parameter_names = {
            shape: float(params[index]) for index, shape in enumerate(shapes)
        }
        parameter_names.update(loc=float(params[len(shapes)]),
                               scale=float(params[len(shapes) + 1]))
        parameter_count = len(params)
        fits[name] = {
            "params": parameter_names,
            "evaluated": {
                str(int(size)): float(log_probability)
                for size, log_probability in zip(evaluation_sizes, log_pmf)
            },
            "n_params": parameter_count, "log_likelihood": log_likelihood,
            "aic": 2 * parameter_count - 2 * log_likelihood,
            "bic": parameter_count * math.log(len(observations)) - 2 * log_likelihood,
        }
    best_name = min(fits, key=lambda name: (fits[name]["bic"], fits[name]["aic"]))
    best = fits[best_name]
    LOGGER.info("Fitted Corpus histogram: %s (BIC=%g)", best_name, best["bic"])
    return {
        "distribution": best_name, "params": best["params"],
        "evaluated": best["evaluated"], "aic": best["aic"], "bic": best["bic"],
        "fits": fits,
    }


def fit_corpus_histogram(corpus: str, source: str) -> dict:
    """Measure a named Corpus, fitting parametric candidates only when requested."""
    expressions = load_corpus(corpus)
    counts = Counter()
    for expression in expressions:
        if isinstance(expression, EvolvableExpression):
            expression = expression.expression
        size = _default_size_fn(expression)
        if not isinstance(size, int) or size < 1:
            raise ValueError(f"Corpus {corpus!r} contains an invalid tree node count: {size}")
        counts[size] += 1
    if not counts:
        raise ValueError(f"Corpus {corpus!r} contains no expressions")
    total = sum(counts.values())
    LOGGER.info("Preparing Corpus %r histogram from %d expressions", corpus, total)
    histogram = {
        "metadata": {
            "corpus": corpus, "size_measure": "tree_complexity", "n_expressions": total,
        },
        "counts": {str(size): counts[size] for size in sorted(counts)},
        "empirical": {
            str(size): math.log(counts[size] / total) for size in sorted(counts)
        },
    }
    if source == "parametric":
        histogram["parametric"] = _fit_parametric(counts)
    elif source != "empirical":
        raise ValueError("Histogram source must be 'empirical' or 'parametric'")
    return histogram
