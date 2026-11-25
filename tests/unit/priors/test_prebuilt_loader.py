"""Tests for prebuilt_loader module."""

import pytest

from pysips.priors.prebuilt_loader import (
    _operator_filename_tag,
    _prebuilt_filename,
    katz_model_path,
    load_corpus_histogram,
    load_prebuilt_size_calibrated,
    load_z_k,
)

STANDARD_OPS_INT = [3, 4, 5, 6]
SHIPPED_OPS_INT = [3, 4, 5, 6, 11, 13, 14, 15, 16, 23]
AM_OPS_INT = [3, 4, 5, 6, 7, 11, 12, 13, 14]


class TestKatzModelPath:
    def test_uses_benchmark_default(self):
        assert katz_model_path(2).name == "default_katz_n2_benchmark.json"


class TestPrebuiltFileNaming:
    def test_operator_filename_tag_is_operator_specific(self):
        assert _operator_filename_tag(STANDARD_OPS_INT) == "ops3-4-5-6"

    def test_z_k_filename_uses_operator_ids(self):
        assert (
            _prebuilt_filename(
                "z_k",
                "benchmark",
                3,
                STANDARD_OPS_INT,
                base_prior_key="katz",
            )
            == "z_k_katz_benchmark_x3_ops3-4-5-6.json"
        )

    def test_histogram_filename_is_corpus_only(self):
        # Corpus histograms describe the corpus's size distribution and
        # do not depend on x_dim or the operator set.
        assert _prebuilt_filename("histogram", "benchmark") == (
            "corpus_histogram_benchmark.json"
        )

    def test_z_k_requires_x_dim_and_operators(self):
        with pytest.raises(ValueError, match="x_dim and operator_ids"):
            _prebuilt_filename("z_k", "benchmark", base_prior_key="katz")

    def test_z_k_requires_base_prior_key(self):
        with pytest.raises(ValueError, match="base_prior_key"):
            _prebuilt_filename("z_k", "benchmark", 1, STANDARD_OPS_INT)


class TestLoadCorpusHistogram:
    def test_defaults_to_parametric(self):
        assert load_corpus_histogram() == load_corpus_histogram("parametric")
        assert load_corpus_histogram() != load_corpus_histogram("empirical")

    def test_invalid_histogram_type_raises(self):
        with pytest.raises(ValueError, match="histogram_type must be"):
            load_corpus_histogram("invalid")

    def test_loads_empirical(self):
        hist = load_corpus_histogram("empirical")
        assert isinstance(hist, dict)
        assert all(isinstance(k, int) for k in hist)
        assert all(isinstance(v, float) for v in hist.values())
        assert len(hist) > 0

    def test_loads_parametric(self):
        hist = load_corpus_histogram("parametric")
        assert isinstance(hist, dict)
        assert len(hist) > 0

    def test_unknown_corpus_raises(self):
        with pytest.raises(FileNotFoundError):
            load_corpus_histogram(corpus="does_not_exist")


class TestLoadZK:
    @pytest.mark.parametrize("x_dim", [3, 4, 5])
    @pytest.mark.parametrize("family", ["uniform", "katz"])
    def test_loads_shipped_benchmark_tables(self, family, x_dim):
        z_k = load_z_k(family, SHIPPED_OPS_INT, x_dim)
        assert isinstance(z_k, dict)
        assert all(isinstance(k, int) for k in z_k)
        assert len(z_k) > 0

    def test_loads_shipped_am_weighted_all_katz_table(self):
        z_k = load_z_k("katz", AM_OPS_INT, 4, corpus="am_weighted_all")
        assert len(z_k) > 0

    def test_no_shipped_bms_tables(self):
        with pytest.raises(
            FileNotFoundError, match="No Z_k tables are shipped for base prior 'bms'"
        ):
            load_z_k("bms", SHIPPED_OPS_INT, 3)

    def test_unknown_base_prior(self):
        with pytest.raises(KeyError, match="No pre-built Z_k"):
            load_z_k("unknown", STANDARD_OPS_INT, 3)

    def test_non_canonical_operator_ids_rejected(self):
        with pytest.raises(TypeError, match="canonical_operator_ids"):
            load_z_k("katz", ["+", "*"], 3)

    def test_operator_mismatch(self):
        with pytest.raises(FileNotFoundError, match="Shipped 'katz' Z_k tables"):
            load_z_k("katz", [3, 5], 3)

    def test_x_dim_mismatch(self):
        with pytest.raises(FileNotFoundError):
            load_z_k("katz", SHIPPED_OPS_INT, 2)

    def test_matching_katz_settings_accepted(self):
        z_k = load_z_k(
            "katz",
            SHIPPED_OPS_INT,
            3,
            base_prior_params={"n": 2, "normalize": False},
        )
        assert len(z_k) > 0

    @pytest.mark.parametrize(
        "params", [{"n": 3, "normalize": False}, {"n": 2, "normalize": True}]
    )
    def test_incompatible_katz_settings_rejected(self, params):
        with pytest.raises(ValueError, match="Base Prior settings mismatch"):
            load_z_k("katz", SHIPPED_OPS_INT, 3, base_prior_params=params)

    def test_table_without_recorded_settings_rejected(self, tmp_path, mocker):
        mocker.patch("pysips.priors.prebuilt_loader._DATA_DIR", tmp_path)
        (tmp_path / "z_k_katz_benchmark_x3_ops3-5.json").write_text(
            '{"metadata": {"corpus": "benchmark", "x_dim": 3, '
            '"operators": [3, 5], "base_prior": "katz"}, "log_z_k": {"1": 0.0}}'
        )
        with pytest.raises(ValueError, match="does not record"):
            load_z_k("katz", [3, 5], 3, base_prior_params={"n": 2, "normalize": False})


class TestLoadPrebuiltSizeCalibrated:
    def test_defaults_to_parametric(self, mocker):
        mocker.patch(
            "pysips.priors.prebuilt_loader.load_z_k", return_value={3: 0.0}
        )
        hist, _ = load_prebuilt_size_calibrated("uniform", SHIPPED_OPS_INT, 3)
        assert hist == load_corpus_histogram("parametric")

    def test_loads_both(self):
        hist, z_k = load_prebuilt_size_calibrated("uniform", SHIPPED_OPS_INT, 3)
        assert isinstance(hist, dict)
        assert isinstance(z_k, dict)
        assert len(hist) > 0
        assert len(z_k) > 0
