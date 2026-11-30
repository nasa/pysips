"""Internal calibration of the realized PySIPS size marginal.

Uses per-class log-Z updates and a fixed 99%-mass anchored linear tail.
The supported fitting interface is the ``pysips-fit-zk`` CLI.
"""

# pylint: disable=too-many-instance-attributes,too-many-locals
from collections import Counter
from dataclasses import dataclass
import logging
import math
import multiprocessing
import time
from typing import Callable

import numpy as np

from .samplable_prior import SamplablePrior
from .size_calibrated_prior import SizeCalibratedPrior

LOGGER = logging.getLogger(__name__)
TAIL_HEAD_MASS = 0.99


@dataclass(frozen=True)
class FitConfig:
    """Numerical controls retained from the production fitting loop."""

    sample_size: int = 1000
    sample_splits: int = 1
    n_iters: int = 30
    eta: float = 0.5
    tail_eta: float | None = None
    tail_start_iteration: int = 0
    cold_start_slope: float = 0.0
    initial_tail_slope: float | None = None
    tail_fit_window: int = 12
    floor_log_prob: float = -500.0
    count_floor: int = 1
    tol_kl: float = 1e-4
    smoothing: float = 0.5
    random_state: int = 0
    sample_size_mult: float = 1.0
    eta_mult: float = 1.0
    max_sample_size: int | None = None
    min_eta: float | None = None

    def __post_init__(self):
        for name in ("sample_size", "sample_splits", "n_iters", "tail_fit_window"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.tail_fit_window < 2:
            raise ValueError("tail_fit_window must be at least 2")
        split_sample_budget(self.sample_size, self.sample_splits)
        for name in ("tail_start_iteration", "count_floor", "random_state"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("eta", "tail_eta", "tol_kl", "smoothing", "min_eta"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("cold_start_slope", "initial_tail_slope", "floor_log_prob"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not math.isfinite(self.sample_size_mult) or self.sample_size_mult < 1:
            raise ValueError("sample_size_mult must be finite and at least 1")
        if not math.isfinite(self.eta_mult) or not 0 < self.eta_mult <= 1:
            raise ValueError("eta_mult must be between 0 (exclusive) and 1")
        if self.max_sample_size is not None and (
            isinstance(self.max_sample_size, bool)
            or not isinstance(self.max_sample_size, int)
            or self.max_sample_size < self.sample_size
        ):
            raise ValueError("max_sample_size must be an integer >= sample_size")


@dataclass(frozen=True)
class SamplingConfig:
    """Shared runtime construction settings; workers never nest multiprocessing."""

    operators: tuple[int, ...]
    x_dim: int
    base_prior: SamplablePrior | None = None
    max_complexity: int = 48
    num_mcmc_samples: int = 10
    target_ess: float = 0.95


def split_sample_budget(sample_size: int, sample_splits: int) -> list[int]:
    """Divide the total budget exactly, assigning the remainder to early splits."""
    if sample_splits < 1 or sample_size < sample_splits:
        raise ValueError("Require sample_size >= sample_splits >= 1")
    quotient, remainder = divmod(sample_size, sample_splits)
    return [quotient + (index < remainder) for index in range(sample_splits)]


# pylint: disable=too-many-arguments,too-many-positional-arguments
def _sample_split(log_z_k, corpus_log_hist, sampling, floor_log_prob, budget, seed):
    rng = np.random.default_rng(seed)
    prior = SizeCalibratedPrior(
        base_prior=sampling.base_prior,
        log_z_k=log_z_k,
        corpus_log_hist=corpus_log_hist,
        floor_log_prob=floor_log_prob,
        operators=list(sampling.operators),
        x_dim=sampling.x_dim,
        max_complexity=sampling.max_complexity,
        num_mcmc_samples=sampling.num_mcmc_samples,
        target_ess=sampling.target_ess,
    )
    expressions = prior.rvs(
        budget, random_state=int(rng.integers(0, 2**32))
    ).flatten()
    return Counter(expression.tree_complexity for expression in expressions)


def sample_sizes(log_z_k, corpus_log_hist, sampling, config, budget, rng):
    """Pool raw counts from independent spawned SMC runs before any statistics."""
    budgets = split_sample_budget(budget, config.sample_splits)
    seeds = np.random.SeedSequence(
        rng.integers(0, 2**32, size=4).tolist()
    ).spawn(config.sample_splits)
    tasks = [
        (log_z_k, corpus_log_hist, sampling, config.floor_log_prob, size, seed)
        for size, seed in zip(budgets, seeds)
    ]
    if config.sample_splits == 1:
        results = [_sample_split(*tasks[0])]
    else:
        with multiprocessing.get_context("spawn").Pool(
            processes=config.sample_splits, maxtasksperchild=1
        ) as pool:
            results = pool.starmap(_sample_split, tasks, chunksize=1)
    counts = Counter()
    for size, result in zip(budgets, results):
        if sum(result.values()) != size:
            raise RuntimeError(
                f"Sample split returned {sum(result.values())} expressions; "
                f"expected {size}"
            )
        counts.update(result)
    return counts


def select_tail_cutoff(corpus: dict[int, float]) -> int:
    """Choose the smallest size reaching 99% of target probability mass."""
    threshold = TAIL_HEAD_MASS * sum(corpus.values())
    cumulative = 0.0
    for size in sorted(corpus):
        cumulative += corpus[size]
        if cumulative >= threshold:
            return size
    return max(corpus)


def pooled_realized_marginal(counts, sizes, cutoff, smoothing):
    """Smooth head classes individually and the whole tail as one category."""
    unsupported = sorted(k for k, count in counts.items() if count and k not in sizes)
    if unsupported:
        raise ValueError(f"Sampled sizes outside target support: {unsupported}")
    sample_count = sum(counts.values())
    if sample_count <= 0:
        raise ValueError("Cannot estimate a marginal from zero samples")
    head_sizes = [k for k in sizes if k <= cutoff]
    tail_sizes = [k for k in sizes if k > cutoff]
    tail_count = sum(counts.get(k, 0) for k in tail_sizes)
    total = sample_count + smoothing * (len(head_sizes) + bool(tail_sizes))
    head = {k: (counts.get(k, 0) + smoothing) / total for k in head_sizes}
    tail = (tail_count + smoothing) / total if tail_sizes else 0.0
    return head, tail, tail_count


def _initial_zeta(corpus, cutoff, config, warm_start):
    sizes = sorted(corpus)
    if warm_start is None:
        zeta = {k: config.cold_start_slope * k for k in sizes}
        slope = config.cold_start_slope
    else:
        zeta = {k: warm_start[k] for k in sizes if k in warm_start}
        known = sorted(zeta)
        if len(known) < 2:
            for k in sizes:
                zeta.setdefault(k, math.log(2.0) * k)
        else:
            slope = (zeta[known[-1]] - zeta[known[-2]]) / (known[-1] - known[-2])
            for k in sizes:
                if k not in zeta:
                    anchor = known[0] if k < known[0] else known[-1]
                    zeta[k] = zeta[anchor] + slope * (k - anchor)
        if config.initial_tail_slope is None:
            head = [k for k in sizes if k <= cutoff][-config.tail_fit_window:]
            if len(head) < config.tail_fit_window:
                raise ValueError("Warm-start tail fit has too few head size classes")
            mean_k = sum(head) / len(head)
            mean_z = sum(zeta[k] for k in head) / len(head)
            slope = sum((k - mean_k) * (zeta[k] - mean_z) for k in head) / sum(
                (k - mean_k) ** 2 for k in head
            )
        else:
            slope = config.initial_tail_slope
    if config.initial_tail_slope is not None:
        slope = config.initial_tail_slope
    return zeta, slope


# pylint: disable=too-many-branches,too-many-statements
def fit_iterations(
    corpus: dict[int, float],
    config: FitConfig,
    sampling: SamplingConfig,
    warm_start: dict[int, float] | None = None,
    on_iteration: Callable[[dict], None] | None = None,
) -> tuple[dict[int, float], dict]:
    """Run production head/tail updates, stopping at a KL plateau or the budget."""
    if not corpus or any(
        not isinstance(k, int) or k < 1 or not math.isfinite(p) or p <= 0
        for k, p in corpus.items()
    ):
        raise ValueError("Target sizes must be positive integers with positive finite mass")
    if not math.isclose(sum(corpus.values()), 1.0):
        raise ValueError("Target probability mass must sum to one")
    sizes = sorted(corpus)
    cutoff = select_tail_cutoff(corpus)
    zeta, slope = _initial_zeta(corpus, cutoff, config, warm_start)
    rng = np.random.default_rng(config.random_state)
    corpus_log_hist = {k: math.log(p) for k, p in corpus.items()}
    target_tail = sum(p for k, p in corpus.items() if k > cutoff)
    sample_budget = float(config.sample_size)
    eta = config.eta
    tail_eta = config.eta if config.tail_eta is None else config.tail_eta
    previous_kl = math.inf
    history = {
        "target": corpus, "tail_cutoff": cutoff, "iterations": [],
        "stopping_reason": "running",
    }
    for iteration in range(config.n_iters):
        budget = int(round(sample_budget))
        for k in sizes:
            if k > cutoff:
                zeta[k] = zeta[cutoff] + slope * (k - cutoff)
        started = time.perf_counter()
        counts = sample_sizes(zeta, corpus_log_hist, sampling, config, budget, rng)
        elapsed = time.perf_counter() - started
        head, tail, tail_count = pooled_realized_marginal(
            counts, sizes, cutoff, config.smoothing
        )
        if sum(counts.values()) != budget:
            raise RuntimeError("Pooled sampling counts do not match the iteration budget")
        kl = sum(
            count / budget * math.log(count / budget / corpus[k])
            for k, count in counts.items() if count
        )
        updated = dict(zeta)
        for k in sizes:
            if k <= cutoff and counts.get(k, 0) >= config.count_floor:
                if head[k] <= 0:
                    raise ValueError("Head smoothing must be positive for empty size classes")
                updated[k] += eta * (math.log(head[k]) - corpus_log_hist[k])
        slope_before = slope
        tail_active = iteration >= config.tail_start_iteration
        if target_tail > 0 and tail_active and tail_eta != 0:
            if tail <= 0:
                raise ValueError("Tail smoothing must be positive with no tail samples")
            if tail_count:
                distance = sum(
                    (k - cutoff) * counts.get(k, 0) for k in sizes if k > cutoff
                ) / tail_count
            else:
                distance = sum(
                    (k - cutoff) * p for k, p in corpus.items() if k > cutoff
                ) / target_tail
            anchor_delta = updated[cutoff] - zeta[cutoff]
            slope += (tail_eta * math.log(tail / target_tail) - anchor_delta) / distance
        for k in sizes:
            if k > cutoff:
                updated[k] = updated[cutoff] + slope * (k - cutoff)
        if not math.isfinite(kl) or any(not math.isfinite(v) for v in updated.values()):
            raise RuntimeError("Fitting produced non-finite diagnostics or log-Z values")
        if slope > 0:
            LOGGER.warning("Positive tail slope %g at cutoff %d; review the fit", slope, cutoff)
        history["iterations"].append({
            "iteration": iteration, "sample_size": budget,
            "split_sample_sizes": split_sample_budget(budget, config.sample_splits),
            "eta": eta, "tail_eta": tail_eta, "tail_fit_active": tail_active,
            "kl": kl, "sampled_tail_mass": tail_count / budget,
            "target_tail_mass": target_tail, "smoothed_tail_mass": tail,
            "tail_slope": slope, "tail_slope_step": slope - slope_before,
            "max_log_z_change": max(abs(updated[k] - zeta[k]) for k in sizes),
            "log_z_k": dict(updated), "size_counts": dict(sorted(counts.items())),
            "sampling_seconds": elapsed,
        })
        zeta = updated
        converged = (
            iteration > config.tail_start_iteration
            and abs(previous_kl - kl) < config.tol_kl
        )
        history["stopping_reason"] = (
            "kl_plateau" if converged
            else "iteration_budget" if iteration + 1 == config.n_iters
            else "running"
        )
        LOGGER.info(
            "Iteration %d: KL=%g, samples=%d, tail=%g/%g, slope=%g",
            iteration, kl, budget, tail_count / budget, target_tail, slope,
        )
        if on_iteration is not None:
            on_iteration(history)
        if converged:
            break
        previous_kl = kl
        sample_budget *= config.sample_size_mult
        if config.max_sample_size is not None:
            sample_budget = min(sample_budget, config.max_sample_size)
        eta *= config.eta_mult
        if config.min_eta is not None:
            eta = max(eta, config.min_eta)
        if tail_active:
            tail_eta *= config.eta_mult
            if config.min_eta is not None:
                tail_eta = max(tail_eta, config.min_eta)
    return zeta, history
