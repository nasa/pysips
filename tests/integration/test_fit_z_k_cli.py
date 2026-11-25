"""Small real fitting runs and safe CLI output/error handling."""

from collections import Counter
import json
import math
import subprocess
import sys

import numpy as np
import pytest
from bingo.expressions.agraph import AGraphExpression

from pysips.priors import fit_z_k
from pysips.priors import iterative_fitting
from pysips.priors import histogram_fitting
from pysips.priors.factory import build_prior
from pysips.bingo_construction import BingoConstructionConfig
from pysips.priors import prebuilt_loader


def _histogram(path):
    data = {
        "metadata": {"corpus": "benchmark", "size_measure": "tree_complexity"},
        "parametric": {"evaluated": {
            "1": math.log(0.5), "2": math.log(0.3), "3": math.log(0.2),
        }},
    }
    path.write_text(json.dumps(data))
    return data


def _arguments(histogram, output, family="uniform"):
    return [
        "--base-prior", family, "--corpus", "benchmark",
        "--operators", "sin,15", "--x-dim", "2",
        "--corpus-hist-path", str(histogram), "--output-dir", str(output),
        "--sample-size", "9", "--sample-splits", "2", "--n-iters", "1",
        "--max-complexity", "3", "--num-mcmc-samples", "1",
        "--target-ess", "0.5", "--random-state", "7",
    ]


@pytest.mark.parametrize("family", ["uniform", "katz", "bms"])
def test_real_parallel_cli_fit_loads_and_scores(tmp_path, monkeypatch, family):
    histogram = tmp_path / "prepared.json"
    _histogram(histogram)
    output = tmp_path / "run"
    result = subprocess.run(
        [sys.executable, "-m", "pysips.priors.fit_z_k",
         *_arguments(histogram, output, family), "--diagnostics"],
        cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    artifact = output / f"z_k_{family}_benchmark_x2_ops15.json"
    data = json.loads(artifact.read_text())
    assert data["metadata"]["operators"] == [15]
    assert data["metadata"]["base_prior_params"] == ({"n": 2} if family == "katz" else {})
    assert "iterations" not in data
    assert np.isfinite(list(data["log_z_k"].values())).all()
    assert data["metadata"]["provenance"]["inputs"]["histogram"]["sha256"]
    diagnostics = json.loads((output / "diagnostics.json").read_text())
    latest = diagnostics["iterations"][-1]
    assert latest["split_sample_sizes"] == [5, 4]
    assert sum(latest["size_counts"].values()) == 9
    assert diagnostics["stopping_reason"] == "iteration_budget"
    monkeypatch.setattr(prebuilt_loader, "_DATA_DIR", output)
    prior = build_prior(
        f"size_calibrated_{family}", {"corpus": "benchmark"},
        operators=["sin"], x_dim=2, bingo_config=BingoConstructionConfig(max_complexity=3),
    )
    expression = AGraphExpression(equation="X_0")
    score = prior.logpdf([expression])
    assert score.shape == (1, 1)
    assert np.isfinite(score).all()
    rejected = subprocess.run(
        [sys.executable, "-m", "pysips.priors.fit_z_k",
         *_arguments(histogram, output, family)],
        cwd=tmp_path, capture_output=True, text=True, timeout=30, check=False,
    )
    assert rejected.returncode != 0
    assert "already exists" in rejected.stderr
    assert json.loads(artifact.read_text()) == data
    if family == "uniform":
        repeated_output = tmp_path / "repeated"
        repeated = subprocess.run(
            [sys.executable, "-m", "pysips.priors.fit_z_k",
             *_arguments(histogram, repeated_output), "--diagnostics"],
            cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False,
        )
        assert repeated.returncode == 0, repeated.stdout + repeated.stderr
        repeated_data = json.loads(
            (repeated_output / artifact.name).read_text()
        )
        assert repeated_data["log_z_k"] == data["log_z_k"]
        repeated_diagnostics = json.loads(
            (repeated_output / "diagnostics.json").read_text()
        )
        assert repeated_diagnostics["iterations"][-1]["size_counts"] == latest["size_counts"]


def test_plots_use_latest_counts_without_resampling(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    histogram = tmp_path / "prepared.json"
    _histogram(histogram)
    draw = Counter({1: 5, 2: 3, 3: 1})
    calls = []

    def sample(*args):
        calls.append(args)
        return draw

    monkeypatch.setattr(iterative_fitting, "sample_sizes", sample)
    output = tmp_path / "run"
    assert fit_z_k.main([*_arguments(histogram, output), "--plots"]) == 0
    assert len(calls) == 1
    assert (output / "diagnostics.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    diagnostics = json.loads((output / "diagnostics.json").read_text())
    assert diagnostics["iterations"][-1]["size_counts"] == {"1": 5, "2": 3, "3": 1}


def test_no_diagnostics_by_default_and_failed_fit_is_not_published(tmp_path, monkeypatch):
    histogram = tmp_path / "prepared.json"
    _histogram(histogram)
    monkeypatch.setattr(
        iterative_fitting, "sample_sizes", lambda *args: Counter({1: 5, 2: 3, 3: 1})
    )
    output = tmp_path / "run"
    assert fit_z_k.main(_arguments(histogram, output)) == 0
    assert sorted(path.name for path in output.iterdir()) == [
        "corpus_histogram_benchmark.json", "z_k_uniform_benchmark_x2_ops15.json",
    ]

    def fail(*_args):
        raise RuntimeError("SMC failed")

    monkeypatch.setattr(iterative_fitting, "sample_sizes", fail)
    failed_output = tmp_path / "failed"
    assert fit_z_k.main(_arguments(histogram, failed_output)) == 1
    assert not list(failed_output.glob("z_k_*.json"))


def test_completed_diagnostics_survive_a_later_fitting_failure(tmp_path, monkeypatch):
    histogram = tmp_path / "prepared.json"
    _histogram(histogram)
    calls = 0

    def sample(*_args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("SMC failed")
        return Counter({1: 5, 2: 3, 3: 1})

    monkeypatch.setattr(iterative_fitting, "sample_sizes", sample)
    output = tmp_path / "run"
    assert fit_z_k.main([
        *_arguments(histogram, output), "--n-iters", "2", "--diagnostics",
    ]) == 1
    diagnostics = json.loads((output / "diagnostics.json").read_text())
    assert len(diagnostics["iterations"]) == 1
    assert diagnostics["stopping_reason"] == "running"
    assert not list(output.glob("z_k_*.json"))


@pytest.mark.parametrize("change,error", [
    ({"metadata": {"corpus": "benchmark", "size_measure": "complexity"}}, "tree_complexity"),
    ({"metadata": {"corpus": "other", "size_measure": "tree_complexity"}}, "corpus"),
    ({"parametric": {"evaluated": {"1": float("nan")}}}, "Invalid log probability"),
    ({"parametric": {"evaluated": {"0": -1}}}, "Invalid histogram size"),
])
def test_invalid_histogram_is_rejected_before_fitting(tmp_path, monkeypatch, caplog, change, error):
    histogram = tmp_path / "prepared.json"
    data = _histogram(histogram)
    data.update(change)
    histogram.write_text(json.dumps(data))
    monkeypatch.setattr(
        iterative_fitting, "sample_sizes", lambda *args: pytest.fail("Unexpected sampling")
    )
    output = tmp_path / "run"
    assert fit_z_k.main(_arguments(histogram, output)) == 1
    assert error in caplog.text
    assert not output.exists()


def test_invalid_budget_and_runtime_destination_are_rejected(tmp_path, caplog):
    histogram = tmp_path / "prepared.json"
    _histogram(histogram)
    assert fit_z_k.main([
        *_arguments(histogram, tmp_path / "run"), "--sample-size", "1",
    ]) == 1
    assert "sample_size >= sample_splits" in caplog.text
    assert fit_z_k.main(_arguments(histogram, prebuilt_loader._DATA_DIR)) == 1
    assert "approved runtime data" in caplog.text


def test_missing_histogram_is_generated_by_real_cli_and_loads(tmp_path, monkeypatch):
    missing = tmp_path / "missing" / "histogram.json"
    output = tmp_path / "run"
    result = subprocess.run(
        [sys.executable, "-m", "pysips.priors.fit_z_k",
         *_arguments(missing, output), "--corpus", "feynman"],
        cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not missing.exists()
    generated = json.loads((output / "corpus_histogram_feynman.json").read_text())
    assert generated["metadata"]["n_expressions"] > 0
    assert sum(generated["counts"].values()) == generated["metadata"]["n_expressions"]
    assert set(generated["parametric"]["fits"]) == {
        "lognormal", "gamma", "exponential", "weibull",
    }
    assert sum(math.exp(value) for value in generated["parametric"]["evaluated"].values()
               ) == pytest.approx(1)
    partition = json.loads((output / "z_k_uniform_feynman_x2_ops15.json").read_text())
    provenance = partition["metadata"]["provenance"]["inputs"]["histogram"]
    assert provenance["source"] == "generated_from_corpus"
    assert provenance["size_counts_sha256"]
    monkeypatch.setattr(prebuilt_loader, "_DATA_DIR", output)
    prior = build_prior(
        "size_calibrated_uniform", {"corpus": "feynman"},
        operators=[15], x_dim=2, bingo_config=BingoConstructionConfig(max_complexity=3),
    )
    assert np.isfinite(prior.logpdf([AGraphExpression(equation="X_0")])).all()


def test_existing_histogram_is_not_refitted(tmp_path, monkeypatch):
    prepared = tmp_path / "prepared.json"
    _histogram(prepared)
    monkeypatch.setattr(
        histogram_fitting, "fit_corpus_histogram",
        lambda *_args: pytest.fail("Existing histogram must be reused"),
    )
    monkeypatch.setattr(
        iterative_fitting, "sample_sizes", lambda *_args: Counter({1: 5, 2: 3, 3: 1})
    )
    assert fit_z_k.main(_arguments(prepared, tmp_path / "run")) == 0


def test_histogram_fitting_failure_is_not_a_successful_fallback(tmp_path, monkeypatch, caplog):
    def fail(*_args):
        raise ValueError("Corpus histogram fit failed")

    monkeypatch.setattr(histogram_fitting, "fit_corpus_histogram", fail)
    output = tmp_path / "run"
    assert fit_z_k.main(_arguments(tmp_path / "missing.json", output)) == 1
    assert "Corpus histogram fit failed" in caplog.text
    assert not output.exists()
