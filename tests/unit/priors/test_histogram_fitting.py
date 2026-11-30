"""Tests for automatic Corpus histogram generation."""

from collections import Counter
import math
from types import SimpleNamespace

import numpy as np
import pytest

from pysips.priors import histogram_fitting


def test_parametric_histogram_has_normalized_full_support_and_selects_best_bic(monkeypatch):
    sizes = [1, 1, 2, 3, 3, 3, 5, 6, 8, 13]
    monkeypatch.setattr(
        histogram_fitting, "load_corpus",
        lambda _corpus: [SimpleNamespace(tree_complexity=size) for size in sizes],
    )
    result = histogram_fitting.fit_corpus_histogram("controlled", "parametric")
    assert result["counts"] == {str(k): v for k, v in Counter(sizes).items()}
    assert result["metadata"]["n_expressions"] == 10
    assert result["empirical"]["3"] == pytest.approx(math.log(0.3))
    parametric = result["parametric"]
    assert set(parametric["evaluated"]) == {str(k) for k in range(1, 14)}
    probabilities = np.exp(list(parametric["evaluated"].values()))
    assert probabilities.sum() == pytest.approx(1, abs=1e-12)
    assert np.isfinite(probabilities).all()
    assert parametric["distribution"] == min(
        parametric["fits"], key=lambda name: parametric["fits"][name]["bic"]
    )
    assert all(fit["params"]["loc"] == 0 for fit in parametric["fits"].values())


def test_empirical_generation_handles_single_size_without_parametric_fitting(monkeypatch):
    monkeypatch.setattr(
        histogram_fitting, "load_corpus",
        lambda _corpus: [SimpleNamespace(tree_complexity=2)] * 3,
    )
    monkeypatch.setattr(
        histogram_fitting, "_fit_parametric",
        lambda _counts: pytest.fail("Empirical histogram must not fit parametric models"),
    )
    result = histogram_fitting.fit_corpus_histogram("controlled", "empirical")
    assert result["empirical"] == {"2": 0}
    assert result["counts"] == {"2": 3}
    assert "parametric" not in result


def test_empty_corpus_is_an_explicit_error(monkeypatch):
    monkeypatch.setattr(histogram_fitting, "load_corpus", lambda _corpus: [])
    with pytest.raises(ValueError, match="contains no expressions"):
        histogram_fitting.fit_corpus_histogram("empty", "parametric")
