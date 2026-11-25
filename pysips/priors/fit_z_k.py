"""Command-line fitting of runtime-loadable Size-Calibrated Prior artifacts."""

# pylint: disable=too-many-locals
import argparse
from dataclasses import asdict, fields
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import logging
import math
from pathlib import Path
import re

from bingo.expressions.agraph.pyagraph import IS_TERMINAL_ARRAY, OPERATOR_NAMES

from ..bingo_construction import BingoConstructionConfig
from . import histogram_fitting, iterative_fitting
from .bms_prior import _bms_weights_path
from .factory import _canonicalize_operator_ids, build_prior
from .iterative_fitting import FitConfig, SamplingConfig, fit_iterations
from .katz_prior import KATZ_MODEL_DIR
from .prebuilt_loader import _DATA_DIR, _prebuilt_filename, katz_model_path

LOGGER = logging.getLogger(__name__)


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _fingerprint(path: Path) -> dict[str, str]:
    return {"name": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}


def _load_target(data: dict, corpus: str, source: str, densify: bool, smoothing: float):
    # pylint: disable=too-many-branches
    metadata = data.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("corpus") != corpus:
        raise ValueError("Prepared histogram metadata must identify the requested corpus")
    if metadata.get("size_measure") != "tree_complexity":
        raise ValueError("Prepared histogram must use tree_complexity (tree node count)")
    if source == "parametric":
        parametric = data.get("parametric")
        if not isinstance(parametric, dict):
            raise ValueError(f"No parametric histogram for Corpus {corpus!r}")
        block = parametric.get("evaluated")
    else:
        block = data.get("empirical")
    if not isinstance(block, dict) or not block:
        raise ValueError(f"No {source} histogram for Corpus {corpus!r}")
    target = {}
    for key, value in block.items():
        size = int(key)
        if str(size) != key or size < 1:
            raise ValueError(f"Invalid histogram size: {key!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Invalid log probability for size {size}")
        if math.isnan(value) or value == math.inf or value > 0:
            raise ValueError(f"Invalid log probability for size {size}: {value}")
        probability = math.exp(value)
        if probability > 0:
            target[size] = probability
    if not target:
        raise ValueError("Prepared histogram has no positive probability mass")
    if densify:
        if smoothing <= 0:
            raise ValueError("--densify requires positive smoothing")
        target = {
            k: target.get(k, 0.0) + smoothing
            for k in range(min(target), max(target) + 1)
        }
    total = sum(target.values())
    return {k: p / total for k, p in target.items()}


def _parse_operators(value: str) -> tuple[int, ...]:
    tokens = [token.strip() for token in value.split(",")]
    if not all(tokens):
        raise ValueError("Operators must be a non-empty comma-separated list")
    operators = _canonicalize_operator_ids([
        int(token) if re.fullmatch(r"-?\d+", token) else token for token in tokens
    ])
    if any(op not in OPERATOR_NAMES or IS_TERMINAL_ARRAY[op] for op in operators):
        raise ValueError("Operators must be valid non-terminal Bingo operator IDs or names")
    return tuple(sorted(set(operators)))


def _load_warm_start(path: Path, metadata: dict) -> dict[int, float]:
    data = _read_json(path)
    recorded = data.get("metadata", {})
    if not isinstance(recorded, dict):
        raise ValueError("Warm-start artifact metadata must be a JSON object")
    for key in ("corpus", "base_prior", "base_prior_params", "operators", "x_dim",
                "size_measure"):
        if recorded.get(key) != metadata[key]:
            raise ValueError(f"Warm-start artifact has incompatible {key}")
    raw = data.get("log_z_k")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Warm-start artifact must contain a non-empty log_z_k table")
    result = {}
    for key, value in raw.items():
        size = int(key)
        if (str(size) != key or size < 1 or isinstance(value, bool)
                or not isinstance(value, (int, float))):
            raise ValueError("Invalid warm-start partition entry")
        if not math.isfinite(value):
            raise ValueError("Warm-start log_z_k must be finite")
        result[size] = float(value)
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit one Size-Calibrated Prior using iterative PySIPS SMC sampling."
    )
    parser.add_argument("--base-prior", required=True, choices=("uniform", "katz", "bms"))
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--operators", required=True, help="Comma-separated names or IDs")
    parser.add_argument("--x-dim", required=True, type=int)
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="New run directory; existing directories are never overwritten")
    parser.add_argument("--corpus-hist-path", type=Path,
                        help="Prepared histogram; fit from the named Corpus if missing "
                             "(defaults to the installed Corpus artifact)")
    parser.add_argument("--corpus-source", choices=("parametric", "empirical"),
                        default="parametric")
    parser.add_argument("--katz-n", type=int, default=2)
    parser.add_argument("--max-complexity", type=int, default=48)
    parser.add_argument("--num-mcmc-samples", type=int, default=10)
    parser.add_argument("--target-ess", type=float, default=0.95)
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--extrapolate-to", type=int)
    parser.add_argument("--densify", action="store_true",
                        help="Apply production pseudo-count densification to the target")
    parser.add_argument("--diagnostics", action="store_true",
                        help="Save fitting history after every iteration")
    parser.add_argument("--plots", action="store_true",
                        help="Also plot history and latest pooled counts; implies --diagnostics")
    defaults = FitConfig()
    integer_fields = {
        "sample_size", "sample_splits", "n_iters", "tail_start_iteration",
        "tail_fit_window", "count_floor", "random_state", "max_sample_size",
    }
    for field in fields(FitConfig):
        parser.add_argument(
            "--" + field.name.replace("_", "-"),
            type=int if field.name in integer_fields else float,
            default=getattr(defaults, field.name),
        )
    return parser


# pylint: disable=too-many-branches,too-many-statements
def _run(args: argparse.Namespace) -> Path:
    config = FitConfig(**{field.name: getattr(args, field.name) for field in fields(FitConfig)})
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.corpus):
        raise ValueError("Corpus must be a filename-safe name containing letters, digits, _ or -")
    for name in ("x_dim", "katz_n", "max_complexity", "num_mcmc_samples"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if not math.isfinite(args.target_ess) or not 0 < args.target_ess < 1:
        raise ValueError("target_ess must be between zero and one")
    if args.base_prior != "katz" and args.katz_n != 2:
        raise ValueError("--katz-n only applies to the Katz Base Prior")
    operators = _parse_operators(args.operators)
    output = args.output_dir.resolve()
    if output == _DATA_DIR.resolve() or _DATA_DIR.resolve() in output.parents:
        raise ValueError("Fitting outputs must not be written into approved runtime data")
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    hist_path = args.corpus_hist_path or _DATA_DIR / _prebuilt_filename(
        "histogram", args.corpus
    )
    generated_histogram = not hist_path.exists()
    if generated_histogram:
        LOGGER.info("No histogram at %s; fitting from Corpus %r", hist_path, args.corpus)
        histogram_data = histogram_fitting.fit_corpus_histogram(args.corpus, args.corpus_source)
        histogram_input = {
            "source": "generated_from_corpus", "corpus": args.corpus,
            "size_counts_sha256": sha256(json.dumps(
                histogram_data["counts"], sort_keys=True
            ).encode("utf-8")).hexdigest(),
        }
    else:
        histogram_data = _read_json(hist_path)
        histogram_input = _fingerprint(hist_path)
    target = _load_target(
        histogram_data, args.corpus, args.corpus_source, args.densify, config.smoothing
    )
    if args.extrapolate_to is not None and args.extrapolate_to < max(target):
        raise ValueError("--extrapolate-to must be at least the largest target size")
    prior_params = {"corpus": args.corpus}
    base_params = {}
    inputs = {"histogram": histogram_input}
    if args.base_prior == "katz":
        base_params = {"n": args.katz_n}
        prior_params["n"] = args.katz_n
        inputs["base_prior"] = _fingerprint(
            KATZ_MODEL_DIR / katz_model_path(args.katz_n, args.corpus).name
        )
    elif args.base_prior == "bms":
        inputs["base_prior"] = _fingerprint(_bms_weights_path(args.corpus))
    base_prior = None if args.base_prior == "uniform" else build_prior(
        args.base_prior, prior_params, operators=operators, x_dim=args.x_dim,
        bingo_config=BingoConstructionConfig(max_complexity=args.max_complexity),
    )
    metadata = {
        "corpus": args.corpus, "base_prior": args.base_prior,
        "base_prior_params": base_params, "operators": list(operators),
        "operator_names": [OPERATOR_NAMES[op][0] for op in operators],
        "x_dim": args.x_dim, "size_measure": "tree_complexity",
        "estimation_method": "iterative_option_b",
        "corpus_source": args.corpus_source, "densify": args.densify,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "fit_config": asdict(config),
        "sampling_config": {
            "max_complexity": args.max_complexity,
            "num_mcmc_samples": args.num_mcmc_samples, "target_ess": args.target_ess,
        },
        "provenance": {
            "inputs": inputs,
            "code": [_fingerprint(Path(__file__)),
                     _fingerprint(Path(iterative_fitting.__file__))],
            "versions": {name: version(name) for name in (
                "pysips", "numpy", "bingo-nasa", "smcpy"
            )},
        },
    }
    warm_start = None
    if generated_histogram:
        metadata["provenance"]["code"].append(
            _fingerprint(Path(histogram_fitting.__file__))
        )
        metadata["provenance"]["versions"]["scipy"] = version("scipy")
    if args.warm_start is not None:
        warm_start = _load_warm_start(args.warm_start, metadata)
        inputs["warm_start"] = _fingerprint(args.warm_start)
    plotter = None
    if args.plots:
        from .fitting_plots import plot_history  # pylint: disable=import-outside-toplevel
        plotter = plot_history
    output.mkdir(parents=True, exist_ok=False)

    def save_diagnostics(history: dict) -> None:
        _write_json(output / "diagnostics.json", {"metadata": metadata, **history})
        if plotter is not None:
            plotter(history, output / "diagnostics.png")

    log_z_k, history = fit_iterations(
        target, config,
        SamplingConfig(
            operators=operators, x_dim=args.x_dim, base_prior=base_prior,
            max_complexity=args.max_complexity,
            num_mcmc_samples=args.num_mcmc_samples, target_ess=args.target_ess,
        ),
        warm_start=warm_start,
        on_iteration=save_diagnostics if args.diagnostics or args.plots else None,
    )
    final = history["iterations"][-1]
    cutoff = history["tail_cutoff"]
    if args.extrapolate_to is not None:
        for size in range(max(log_z_k) + 1, args.extrapolate_to + 1):
            log_z_k[size] = log_z_k[cutoff] + final["tail_slope"] * (size - cutoff)
    if any(not math.isfinite(value) for value in log_z_k.values()):
        raise RuntimeError("Extrapolation produced non-finite partition values")
    metadata.update({
        "iterations_completed": len(history["iterations"]),
        "stopping_reason": history["stopping_reason"], "last_sample_kl": final["kl"],
        "tail_head_mass": iterative_fitting.TAIL_HEAD_MASS, "tail_cutoff": cutoff,
        "tail_slope": final["tail_slope"],
        "min_size": min(log_z_k), "max_size": max(log_z_k),
    })
    if args.diagnostics or args.plots:
        _write_json(output / "diagnostics.json", {"metadata": metadata, **history})
    histogram = histogram_data if generated_histogram else {
        "metadata": {"corpus": args.corpus, "size_measure": "tree_complexity",
                     "provenance": metadata["provenance"]},
    }
    histogram["metadata"]["provenance"] = metadata["provenance"]
    evaluated = {str(k): math.log(p) for k, p in sorted(target.items())}
    if args.corpus_source == "parametric":
        histogram.setdefault("parametric", {})["evaluated"] = evaluated
    else:
        histogram["empirical"] = evaluated
    _write_json(output / _prebuilt_filename("histogram", args.corpus), histogram)
    destination = output / _prebuilt_filename(
        "z_k", args.corpus, args.x_dim, list(operators), base_prior_key=args.base_prior
    )
    _write_json(destination, {
        "metadata": metadata,
        "log_z_k": {str(k): v for k, v in sorted(log_z_k.items())},
    })
    LOGGER.info("Wrote %s; review diagnostics before promoting runtime artifacts", destination)
    return destination


def main(argv: list[str] | None = None) -> int:
    """Run the installed fitting CLI, reporting invalid inputs and failed fits."""
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        _run(args)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError) as error:
        LOGGER.error("Z_k fitting failed: %s", error, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
