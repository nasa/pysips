"""Load named corpora of symbolic equations as bingo AGraph expressions."""

from typing import Iterator, List, Optional, Union
from pathlib import Path

from bingo.expressions.agraph import AGraphExpression
from sympy import SympifyError, sympify

_DATA_DIR = Path(__file__).parent

_CORPUS_PATHS = {
    "wikipedia": _DATA_DIR / "wikipedia_named_equations.txt",
    "feynman": _DATA_DIR / "feynman_equations.txt",
    "bonus": _DATA_DIR / "bonus_equations.txt",
    "amhardening": _DATA_DIR / "amhardening_equations.txt",
}

_BENCHMARK_PATH = _DATA_DIR / "benchmark_feynman_equations.txt"

_SPECIAL_CORPORA = {"all_unique", "benchmark", "am_unique", "am_weighted_all"}

_ALL_NAMES = set(_CORPUS_PATHS) | _SPECIAL_CORPORA

_AM_WEIGHTED_DUPLICATION = 3

# Raised by sympy and bingo parsing for equations bingo cannot represent
# (e.g. Sum, sign, symbolic pi); such corpus lines are skipped.
_UNPARSEABLE_ERRORS = (SympifyError, RuntimeError, IndexError)


def _iter_equations(path: Path) -> Iterator[AGraphExpression]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield AGraphExpression(equation=sympify(line))
            except _UNPARSEABLE_ERRORS:
                continue


def _load_equations_from_path(path: Path) -> List[AGraphExpression]:
    return list(_iter_equations(path))


def _load_all_named_equations() -> List[AGraphExpression]:
    all_equations = []
    for path in _CORPUS_PATHS.values():
        all_equations.extend(_load_equations_from_path(path))
    return all_equations


def _load_special_corpus(name: str) -> List[AGraphExpression]:
    if name == "all_unique":
        return list(set(_load_all_named_equations()))

    if name == "benchmark":
        all_equations = []
        for key in ["wikipedia", "bonus", "feynman"]:
            all_equations.extend(_load_equations_from_path(_CORPUS_PATHS[key]))
        equations = list(set(all_equations))
        benchmark_eqs = set(_load_equations_from_path(_BENCHMARK_PATH))
        return list(set(equations) - benchmark_eqs)

    am_equations = _load_equations_from_path(_CORPUS_PATHS["amhardening"])
    if name == "am_unique":
        return list(set(am_equations))

    # am_weighted_all
    equations = list(set(_load_all_named_equations()))
    for _ in range(_AM_WEIGHTED_DUPLICATION):
        equations.extend(list(set(am_equations)))
    return equations


def load_corpus(
    corpus_name: Union[str, List[str]],
    max_samples: Optional[int] = None,
) -> List[AGraphExpression]:
    """
    Load a corpus of equations from one or more datasets.

    Parameters
    ----------
    corpus_name : str or List[str]
        The name(s) of the corpus to load. May be a single string or a
        list of strings to combine multiple corpora. Supported values:

        - ``"wikipedia"``: Wikipedia named-equations corpus (~4000 eqs).
        - ``"feynman"``: 100 equations from the Feynman Lectures on Physics.
        - ``"bonus"``: 20 "bonus" problems from Goldstein, Jackson,
          Weinberg, and Schwartz.
        - ``"all_unique"``: All corpora combined with duplicates removed.
        - ``"benchmark"``: Unique Wikipedia + Feynman + Bonus equations
          minus the benchmark set. Useful as a training corpus for
          benchmark evaluation.

        Pass a list to combine, e.g. ``["feynman", "bonus"]`` for all
        120 FSReD equations, or ``["wikipedia", "feynman", "bonus"]``
        for everything. The special corpora ``"all_unique"`` and
        ``"benchmark"`` cannot be combined with other names.
    max_samples : Optional[int], default=None
        If specified, limits the total number of equations loaded.

    Returns
    -------
    List[AGraphExpression]
        A list of AGraph equations from the specified corpus.

    Examples
    --------
    >>> equations = load_corpus("wikipedia", max_samples=100)
    >>> len(equations)
    100
    >>> feynman_all = load_corpus(["feynman", "bonus"])
    >>> len(feynman_all)
    120
    """
    if isinstance(corpus_name, str):
        corpus_names = [corpus_name]
    else:
        corpus_names = list(corpus_name)

    for name in corpus_names:
        if name not in _ALL_NAMES:
            raise ValueError(
                f"Unsupported corpus name: {name!r}. "
                f"Supported: {sorted(_ALL_NAMES)}"
            )

    special = _SPECIAL_CORPORA.intersection(corpus_names)
    if special:
        if len(corpus_names) > 1:
            raise ValueError(
                f"Special corpus {special.pop()!r} cannot be combined "
                f"with other corpora."
            )
        equations = _load_special_corpus(corpus_names[0])
        if max_samples is not None:
            equations = equations[:max_samples]
        return equations

    equations: List[AGraphExpression] = []
    for name in corpus_names:
        for agraph in _iter_equations(_CORPUS_PATHS[name]):
            if max_samples is not None and len(equations) >= max_samples:
                return equations
            equations.append(agraph)
    return equations
