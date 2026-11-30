Fitting Size-Calibrated Priors
==============================

``pysips-fit-zk`` is the supported fitting interface. It replaces the removed
``fit_size_calibrated_prior()`` Python API and analytical/hybrid/Monte Carlo
partition estimators. Runtime Prior construction and artifact loading remain
unchanged.

Prepared inputs
---------------

Install PySIPS, then choose one Base Prior (``uniform``, ``katz``, or ``bms``),
one Corpus, a non-terminal Bingo operator set, and a positive input dimension.
The fitter runs with the installed project and declared dependencies, without
requiring a scheduler.
Katz scoring is unnormalized. Expression size is the tree node count
(``tree_complexity``) of the simplified expression, the same measure used when
scoring.

The fitter reuses the installed ``corpus_histogram_<corpus>.json`` when present.
Supply ``--corpus-hist-path PATH`` to select another histogram. If the selected
file is missing, the named Corpus is loaded through the existing PySIPS Corpus
loader and its histogram is generated automatically. Generated histograms are
written only to the run output directory, not to the missing input path or
shipped data. Existing files are validated, never silently replaced by a new fit.

For the default parametric target, production fitting is retained: fit
lognormal, gamma, exponential, and Weibull candidates with location fixed at
zero, select by BIC (AIC breaks ties), and normalize evaluated log densities
over tree sizes 1 through the Corpus maximum. With ``--corpus-source empirical``,
use observed size frequencies without fitting parametric candidates. An unknown
or empty Corpus, missing raw Corpus data, or a failed/non-finite parametric fit
is an explicit error.

A supplied histogram's JSON must identify
``metadata.corpus`` and ``metadata.size_measure = "tree_complexity"``, and have
``parametric.evaluated`` (default) or ``empirical`` (``--corpus-source empirical``)
mapping positive integer size strings to log probabilities. Zero mass may be
represented by ``-Infinity``. Invalid values, empty targets, and size-measure or
Corpus mismatches fail explicitly. Positive mass is normalized before fitting.

Katz requires the installed prepared ``default_katz_n<N>_<corpus>.json``
(``--katz-n``, default 2); BMS requires ``default_bms_<corpus>.json``. Existing
PySIPS loaders and construction settings are reused. Missing Base Prior inputs
are errors, not requests to fit or save a Base Prior automatically.

Minimal run
-----------

.. code-block:: bash

   pysips-fit-zk --base-prior uniform --corpus benchmark \
     --operators '+,-,*,/,sin,cos' --x-dim 3 \
     --sample-size 1000 --sample-splits 2 --n-iters 5 --random-state 0 \
     --output-dir ./prior-fit-review --diagnostics

The output directory must be new. Existing directories and destinations inside
the installed runtime data directory are rejected. No generated file is
automatically promoted. The module entry point is also available:
``python -m pysips.priors.fit_z_k --help``.

This small budget demonstrates usage; it does not certify a production fit.
``--max-complexity`` (default 48) is Bingo's command-stack bound, not a limit on
expanded tree node count. It should match the runtime configuration.
``--num-mcmc-samples`` and ``--target-ess`` control each SMC run.

Numerical and multiprocessing behavior
--------------------------------------

Each iteration draws from the current Size-Calibrated Prior and measures the
actual post-simplification ``tree_complexity``. ``--sample-size`` is a total
per-iteration budget, not a per-worker budget. ``--sample-splits`` divides it
across independent spawned SMC runs, including the remainder. Workers exit
after one sampling run. Counts are pooled before smoothing, KL measurement,
and one fitting update. No nested multiprocessing or shared sampler checkpoint
is used.

The production per-class log-Z update is retained below a fixed boundary: the
smallest size containing 99% of target mass. Above it, an anchored linear tail
is adjusted using aggregate tail mass and compensates for movement of its
anchor. ``--eta``, ``--tail-eta``, ``--tail-start-iteration``,
``--cold-start-slope``, ``--initial-tail-slope``, ``--count-floor``, and
``--smoothing`` control these updates. Research-only nonlinear tail choices are
not included.

The default cold start is flat: ``log Z_k = 0`` for every target size, with head
and tail slopes both zero. ``--cold-start-slope`` changes the head slope and,
unless overridden, the initial tail slope. ``--initial-tail-slope`` sets the
tail slope separately. The initial intercept is zero. Warm starts retain their
existing head-window or explicit tail initialization.

``--sample-size-mult`` grows the budget (``--max-sample-size`` caps it).
``--eta-mult`` decays learning rates (``--min-eta`` floors them). The tail rate
does not decay until tail updates begin. Fitting stops at ``--n-iters`` or when
the change in sampled KL falls below ``--tol-kl`` after tail updates begin.
Budget exhaustion and a KL plateau are recorded separately; neither guarantees
a good fit. Use ``--tol-kl 0`` to disable plateau stopping.

``--warm-start PATH`` accepts a compatible partition artifact, checking Corpus,
Base Prior settings, operators, input dimension, and node-count semantics.
Missing sizes use the production linear-fill rule; initial tail slope uses a
head-window fit (``--tail-fit-window``) unless explicitly supplied.
``--extrapolate-to`` extends the fitted linear tail beyond the target support.
It does not create target probability mass at the additional sizes.

Sparse target support can produce rejected sampled sizes. Prepare the intended
support deliberately, or explicitly request production ``--densify`` behavior:
add ``--smoothing`` to each size's probability weight across the target range
and renormalize. This changes the target, not just the observed-count smoothing.

Random seeds are propagated to independent SMC and Bingo RNG streams. Input
hashes, fitting-code hashes, dependency versions, and settings are recorded.
Matching seeds alone do not guarantee bit-identical results across versions or
platforms.

Outputs and optional diagnostics
--------------------------------

The compact ``z_k_<family>_<corpus>_x<dim>_ops<ids>.json`` contains ``log_z_k``
and configuration/provenance metadata required to interpret the fit. It has no
per-iteration tables, counts, or plots. A companion
``corpus_histogram_<corpus>.json`` records the exact normalized target used.
When a missing histogram was generated, it also retains Corpus counts, empirical
frequencies, and (for parametric targets) candidate fits. Otherwise the companion
contains only the selected representation. Use the same ``histogram_type`` as
the fit when loading the generated pair.

``--diagnostics`` writes ``diagnostics.json`` after every completed iteration.
It records schedules, KL, head/tail movement, log-Z trajectories, and pooled
raw size counts, including the most recent draw. ``--plots`` implies diagnostics
and updates ``diagnostics.png`` during fitting:

.. code-block:: bash

   pip install 'pysips[fitting-plots]'
   pysips-fit-zk ... --plots

Plots include convergence metrics, log-Z trajectories, and sampled-versus-target
size probabilities. No extra sampling is performed. The latest draw and its KL
belong to the prior *before* that iteration's update, not an independent
validation of the final artifact; the sampling panel is labeled accordingly.
Diagnostics are separate from the compact runtime artifact.

Fitting failures produce a nonzero exit status and do not publish a final
partition artifact. Diagnostics from completed iterations remain available.

Review before promotion
-----------------------

Inspect completion status, sampled KL, target support, tail mass/slope, and
sampling settings. A positive tail slope is reported for review, not silently
clamped. Use adequate budgets and independent validation before approving a
production fit; CI exercises only tiny controlled runs.

After approval, deliberately copy the compact partition artifact and matching
histogram into the runtime prior-data directory. Keep diagnostics separately
for review/provenance. Do not overwrite an existing Corpus histogram without
reviewing its effect on every configuration that uses that Corpus. The loader
validates canonical family/operator naming, dimension, Corpus, and Base Prior
settings. Shipped runtime artifacts are not changed by fitting.
