"""Shared machinery for the bouquet sweep and benchmark scripts.

A "sweep" runs ``bouquet.cli`` (with ``--auto --relax``) over a grid of
(configuration x molecule x seed) and records, per trial:

  - a tidy summary row (best step, final E-E0, ...) -> the summary CSV, and
  - a per-evaluation trajectory (running best-so-far) -> the trajectory CSV.

The individual scripts only differ in (a) the configurations being compared and
(b) which one is the paired-comparison baseline; everything else lives here:

  - :mod:`_bench.runner`   -- running a sweep (subprocess, thread pinning, resume/retry);
  - :mod:`_bench.manifest` -- molecule lists, dihedral counts, budget prediction;
  - :mod:`_bench.analysis` -- the paired-by-seed analysis and anytime plots;
  - :mod:`_bench.cli`      -- the shared run/analyze/traj command line;
  - :mod:`_bench.logparse` -- reading a run's result.json / runtime log;
  - :mod:`_bench.refset`    -- the reference.py global minima (:class:`ReferenceSet`);
  - :mod:`_bench.units`    -- unit constants shared by the analysis scripts;
  - :mod:`_bench.synthetic` -- the synthetic gradient-GP problem of the acquisition
    micro-benchmarks (acq_microbench.py, fast_gp_bench.py).

Scripts in ``scripts/`` import it as ``_bench`` (Python puts a script's own directory
on ``sys.path``).

Configurations are passed as ``{label: full_extra_cli_args}`` (each arm fully
specifies its own flags, including ``--priors`` where relevant), so ``run_one``
is configuration-agnostic.

Paired comparisons are by (molecule, seed): bouquet seeds every RNG (numpy +
torch) from ``--seed``, so the arms share their randomness at a fixed seed and
differencing per (name, seed) cancels much of the shared Bayesian-optimization
noise (common random numbers), isolating the configuration effect.

Caveat: common random numbers only hold *exactly* when runs are deterministic.
Multi-threaded BLAS (the default) has non-deterministic reduction order, and the
chaotic BO search amplifies that ~1e-6 noise into different basins -- two
identical runs can finish ~0.02 eV apart. That ~0.02 eV is the paired-comparison
noise floor unless you pass ``--single-thread`` (bit-reproducible, slower). For a
clean isolation of a single configuration knob, run single-threaded; for a broad
sweep, rely on the per-molecule-mean statistics in ``analyze`` to average it out.
"""
