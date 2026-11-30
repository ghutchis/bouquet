# Plan 5 (v2): Acquisition & surrogate speedup, measured first

Supersedes the Phase 1–2 scope of `acquisition_speedup_plan.md`. Phases 3–4 of that plan
(GPU L-BFGS, Rust) are out of scope here.

## What was measured (2026-11-29)

### Cluster: where a late d=12 step goes
`acq_sweep_d12/` (25 mols, `w150_a24`, GFN2, `--use-gradients --priors`), median s/step:

| step bin    | t_select | t_gp_fit | t_acq | other (≈ certificate) | t_eval |
|-------------|---------:|---------:|------:|----------------------:|-------:|
| 0–50        | 2.13 | 0.02 | 1.71 | 0.06 | 2.26 |
| 200–800     | 8.47 | 0.48 | 6.45 | 1.17 | 2.49 |
| 1200–2000   | 18.85 | 2.12 | 11.37 | **4.71** | 2.29 |

`other = t_select − t_gp_fit − t_acq` is almost entirely `_compute_certificate`. It sits
outside `t_acq`, so the d=12 restart sweep was right that it is not *in* `t_acq`. It is
still ~25% of a late step.

### Local (M4, 1 thread): the same operating point is ~10× cheaper
- Synthetic d=12, n=1000, W=233, N=3796, real bouquet code path (`scripts/acq_microbench.py`):
  condition-only fit **0.23 s**; acquisition **0.56 s** with 24 restarts (56 posterior
  calls), 0.22 s with 8 restarts (30 calls).
- Real m275_d12, 60 steps, production args: `t_acq` 0.23–0.31 s/step against **2.0 s** on
  the cluster for the same step range. Cluster/local ratios: t_acq ~9×, late t_gp_fit ~9×,
  certificate ~9×, xtb ~15×.
- **Unexplained: a ~9× cluster slowdown on torch linear algebra.** It could be slow
  per-core speed, memory-bandwidth contention across the `--workers 4` processes, or the
  linux-64 torch BLAS build. This may be the single biggest lever and costs nothing
  algorithmically.

### Per-call anatomy (d=12, N=3796, local)
- LogEI forward+backward: M=1 8.6 ms, M=8 5.6, M=24 8.1, M=96 23.5, M=1024 202 ms. The
  cost is **flat from M=1 to M=24**: the call is bound by bandwidth and overhead, not FLOPs.
- At M=24: value_value 0.25 ms, value_grad 0.54 ms, **trsm f64 2.42 ms → f32 1.12 ms**,
  K⁻¹ GEMM 3.34 ms (K⁻¹ loses, as v1 found). Autograd backward is ~46% of t_acq.
- **This explains the "6.4 s restart floor".** BoTorch 0.17.2 with SciPy 1.16 already runs the
  *decoupled* batched L-BFGS-B fast path (`fmin_l_bfgs_b_batched`, active-set batching).
  The cost is roughly (iterations of the slowest restart) × (a per-call cost that barely
  depends on how many restarts are active). Fewer restarts only shorten the max-iteration
  tail a little.
- The default `maxiter` in `gen_candidates_scipy` is **2000** (not 200).

### PiBO overhead (only for `--priors` runs, which every benchmark/manuscript arm uses)
- With `DEFAULT_PRIOR_DECAY = 0.5`/step the exponent is 5e-7 by step 20 and 1e-15 by
  step 50. `PriorGuidedAcquisitionFunction` keeps evaluating the full von Mises mixture
  plus its backward on every L-BFGS call for the whole run.
- In the local m275 profile, `DihedralPriorModule.forward` was 5.1 s of 13.1 s t_acq
  (~40%, more with backward). v1's “+1.8 ms/call, non-bottleneck” timed one call in
  isolation. At ~80 evals/step it is comparable to the GP posterior until N is large.

### Value-only GP (v1 numbers confirmed)
100-Adam `_fit_value_gp`, local: d=8/n=200 1.3 s; d=12/n=500 8.9 s; **d=12/n=1000 37.6 s**;
d=20/n=500 10.3 s. The cost grows faster than n² per Adam step. It matters for plain
(non-gradient) runs and the ensemble selection GP, not for the gradient production arm.

### Corrections to v1
- "12→24 restarts = 7× slowdown" contradicts the d=12 sweep (a12 6.6 → a24 10.3 s, 1.56×).
- "BoTorch's coupled multi-start L-BFGS-B": coupling is already gone (fast path above), so
  the chunked `4×6` ablation and a hand-written decoupled L-BFGS are moot on CPU. Check that
  the cluster env is on SciPy 1.13–1.17, or the fast path silently turns off.
- The value-only period is no longer 360. It is a *fitted* hyperparameter with prior
  N(1.0, 0.1) on the non-symmetric path, so pinning it to 1.0 is a small behavior change
  that needs its own arm.

---

## Decisions (2026-11-29)

- **Arms with behavior changes are fine as paired arms.** We give up the bit-for-bit match
  with old runs; the w150_a24 control stays the reproducibility check for exact changes
  (1b, 1e, `fast-f64-box`).
- **Priors.**
  - Remove PiBO from the benchmark/manuscript arms **and** add the cutoff (1a).
  - Category moves do not need PiBO. Their groups come from torlib SMARTS, and only the
    first `category_min_moves` (6) warmup draws use the prior modes (uniform without
    priors).
  - To keep that seeding (and `--init-method peaks`) without any acquisition cost, use
    `--priors --prior-exponent 0`. The module still loads, and the `prior_exponent > 0`
    check skips the PiBO wrapper. Whether prior-mode warmup beats uniform warmup for
    category moves is an open (cheap) question; it is not a reason to keep PiBO.
- **Node variability.** CPU type and co-tenants vary per job, so absolute s/step is not
  comparable across tasks.
  - Timing gates use **within-task ratios**: `acq_sweep*.slurm` already runs all arms of a
    molecule in one task, on one node, concurrently.
  - Every run logs the CPU model plus a ~1 s calibration microbench (trsm 4000×24,
    Cholesky 2000) in `run_params.json`, so cross-task numbers can be normalized.
  - For the Phase 0 attribution job only, use `--exclusive` (or a `--constraint` CPU
    feature if the cluster defines them).

## Phase 0 — Close the measurement gaps (≈1 day, mostly cluster queue)

**Status 2026-11-29:** item 1 (counters) DONE; certificate columns `t_cert`, `t_prior`,
`acq_calls`, `acq_points`, `acq_restarts`. Phase 1a (floor 1e-4, `--prior-exponent-floor`,
0 = old behaviour) and 1b (single-posterior certificate) are also DONE. Local m275_d12
check: the cutoff fires at step 13 and t_acq drops 0.27 → 0.11 s/step. The slowest
restart takes ~80 calls vs a mean of ~45 per restart, which supports 1d and lever D.

1. **Counters in the certificate CSV** (new columns, no behavior change): `n_acq_evals`,
   `lbfgs_nit_max`, `lbfgs_nit_median`, `t_prior` (time inside the prior module),
   `t_cert`. They come from a thin wrapper around the acqf and the batched-L-BFGS results.
2. **Cluster microbenchmark**: run `scripts/acq_microbench.py` on one node alone,
   with 4 concurrent copies, and with 16 concurrent copies. Print the BLAS config.
   - If alone ≈ local and concurrent ≫ alone, the problem is bandwidth contention. Fix it
     in the harness (fewer workers per node, or `OMP_NUM_THREADS=2–4` with fewer workers).
   - If alone ≫ local, the problem is per-core speed or the BLAS build. Try an MKL or
     OpenBLAS torch build and pin the node type.
3. **One real d=12 trajectory** (m275_d12, 300 steps) with the counters, on the cluster.
   It gives the real eval-count distribution and the `maxiter` tail that Phase 1d needs.

Gate: we can attribute ≥90% of a late `t_select` to named components on the cluster.

## Phase 1 — Quick wins on the production gradient path (low risk, small diffs)

| # | Change | Expected effect (cluster, late d=12) | Reproducibility |
|---|--------|--------------------------------------|-----------------|
| 1a | Drop the PiBO wrapper once `prior_exponent < PRIOR_EXPONENT_FLOOR` (e.g. 1e-4, ≈step 12 at the defaults). Also remove `--priors` from benchmark arms (see Decisions) | −30–45% t_acq early; ~10–15% late (Phase 0 `t_prior` gives the real number) | trajectories change from ~step 12 (numerically ~nil, not bit-identical) |
| 1b | Certificate: one posterior call. Compute EI from (μ, σ) with BoTorch's `_log_ei_helper` instead of calling `base_acqf(pool)`, which re-runs the posterior on the same ~3000-point pool | other 4.7 → ~2.4 s | identical to ~1e-12 |
| 1c | Optional: `--certificate-every k` (cert rows carry forward between) | other → 4.7/k | stopping replay needs to tolerate gaps |
| 1d | Pass L-BFGS-B options through `optimize_acqf(options=…)`: `maxiter` ∈ {30, 50, 100, 2000}, optionally `factr`/`pgtol`. All are fast-path-compatible keys | depends on the Phase 0 nit tail | arm |
| 1e | Vectorize `DihedralPriorModule.forward`: stack all univariate mixtures into one tensor op and precompute `log I0(κ)`, which is constant per run | matters only before the 1a cutoff or with `--prior-decay 1` | identical to ~1e-12 |

Benchmark: paired CRN on a fixed subset (window_bench_d12's 25 molecules at W=150 plus
~30 stopbench-500 molecules at d=6–9, 1 seed, single-thread). Use the bit-reproducibility
check (w150_a24 ≡ window_bench w150) as the control. 1b and 1e should reproduce the
control exactly; 1a and 1d are arms.

Promotion: the paired median ΔE is non-inferior at the ±0.05 kcal/mol margin v1 proposed.
Note that the d=12 MDE is ~0.5 kcal/mol, so at d=12 this is really "no detectable
regression". Each change ships independently.

## Phase 2 — Faster gradient-GP posterior (the per-call cost)

All of it is behind `--acq-engine botorch|fast` (default `botorch` until Gate 2).

1. **`PeriodicPosteriorCache`** (`bouquet/fast_gp.py`), built once per step from the conditioned
   `GradientEnhancedPeriodicGP`:
   - It holds `L` (f64) and a **float32 copy of `L` for the search**, `alpha`, `outputscale`,
     `inv_l` (with the `m_j²` symmetry folding), and the cached training trig and
     gradient-point trig.
   - `mean_var_and_grads(X)`: a value block via one GEMM, the value-grad block from cached
     trig, and one forward trsm for the variance. The gradient of the variance needs one
     more trsm with `Lᵀ`. Analytic chain rule, no autograd tape.
   - `mean_var(X)`: no-grad path for pool scoring and the certificate (it also speeds 1b).
   - Expected per call: trsm 2.4 → 1.1 ms, and the ~46% autograd overhead goes away, so
     **~2–3× per call**. Parity tests use f64 against autograd, as in v1's
     `tests/test_fast_gp.py` list, restricted to the gradient GP.
2. **`_optimize_acqf_fast`**: the same clash-pool seeding as today, then BoTorch's own
   `fmin_l_bfgs_b_batched` with our `(value, grad)` callback. That keeps the decoupled,
   active-set L-BFGS-B without writing one. It keeps the `[0, 1]` box by default.
   - **Torus wrap (`x % 1`, unbounded) is a separate arm.** v1's single-case "higher LogEI"
     is not evidence of better search. This codebase has already seen predictive and
     acquisition gains turn into search losses (the additive-kernel note in `surrogate.py`).
   - Also fix the existing fallback quirk: check feasibility across all refined restarts,
     not just the top one.
3. **f32 search, f64 final scoring**: re-score the refined candidates in f64 before
   choosing. That bounds the f32 risk to the search trajectory, never to the selection.
4. *Deprioritized*: incremental Cholesky bordering. Late in a run the matrix cap binds,
   so W = (4000 − n)/d shrinks every step and "both" re-selects the kept set. The
   bordering precondition ("the kept set only grew") fails exactly where `t_gp_fit` is
   large (2.1 s). Revisit only if Phase 0 shows long non-binding stretches.

Gate 2: re-run the Phase 1 subset plus `acq_sweep_d12`'s molecules. Promote if there is
a ≥2× median reduction in `t_acq` at d=8–12 and paired ΔE is non-inferior. The arms are
`fast-f64-box` (pure engineering; should be ~bit-close to botorch), `fast-f32-box`,
and `fast-f32-torus`.

## Phase 2.5 — Spend evaluations to save acquisitions

At d≥10 a late step is ~11% xtb and ~89% selection, so trading cheap evaluations for
expensive acquisitions pays off. Benchmark these at **equal wall-clock**, not equal evals.

| # | Lever | Why it should work | Cost to try |
|---|-------|--------------------|-------------|
| A | **Lower `GRADIENT_MATRIX_CAP` at d≥10** (arms N_max 3000 and 2500 vs 4000) | d=12 quality was FLAT from W=500 to W=50 (MDE ~0.5 kcal), and selection cost is ~linear in N (w50 8.2 vs w150 13.2 s/step). Keep 4000 at d≤9, where d=8 hinted more gradients help | one constant, plus a d-dependent rule |
| B | **q>1 from one acquisition**: return the top-q *distinct* clash-free local optima from the 24 refined restarts (dedup by periodic distance, e.g. >30°), evaluate all q, condition once | one acquisition plus one condition per q evals, so selection per eval falls ~q×. The restarts already produce these optima, which today are thrown away | moderate; overlaps `batch_optimization_plan.md` (Plan 4), so coordinate |
| C | **Angle-scale stopping**: stop L-BFGS when the step is < ~0.5° (≈1/720 in unit coords), via `pgtol`/`factr` or the Phase 2 driver | with `--relax`, the candidate is relaxed anyway, so sub-degree precision is wasted iterations | arm; pairs with 1d |
| D | **Kill laggard restarts**: after k iterations, drop restarts whose LogEI is >Δ nats below the running best | cost ≈ the slowest restart, so trimming the tail is direct | needs the Phase 2 driver |
| E | **Warm-start restarts**: replace ~4 of the 24 pool seeds with the previous step's refined optima | the GP moved by one point, so the old optima sit near the new ones and converge in a few iterations | small; arm |
| F | **Overlap the certificate with the xtb call** (thread) | the certificate does not affect the next candidate | only helps with >1 core per worker; low priority on shared nodes |

B is the largest structural lever: ~q× on selection where selection dominates. Its risk
is data efficiency per evaluation, which is exactly why the gate is equal wall-clock.
A is the cheapest with existing evidence. Run A and C alongside Phase 1; B after Phase 2's
driver exists.

## Phase 3 — Value-only path (v1's Phase 1, reordered: it is not the production arm)

Where it is used: plain runs without `--use-gradients`, the ensemble selection GP
(`solver_ensemble._build_selection_gp`, which is in `ms_ensemble`), and category moves on
non-gradient runs.

1. **`valuefreeze` first**, reusing the gradfreeze schedule (`dense_until=20`, condition-only
   afterwards) with the existing GPyTorch model. That turns a 37 s fit at n=1000 into one
   Cholesky. The gradient-path evidence (freeze@20 was quality-neutral, and warm-starting
   is harmful) is a strong prior that this is safe, and it needs no new kernel code.
2. Only if fit or acq still matters after (1): add `DirectPeriodicGP` on the Phase 2 cache
   (`has_grad=False`) with a precomputed `G0 = F Fᵀ`. Pinned period 1.0 is its own arm.
3. Gate: the ensemble bench (Boltzmann recall) plus a non-gradient stopbench subset.

---

## Expected end state (late d=12 step on the cluster, before any Phase 0 harness fix)

18.9 s → roughly 8–10 s from Phases 1 and 2: certificate −2.3, prior −1 to 1.5, posterior
engine −4 to 6. These are estimates to be replaced by Phase 0 numbers. If Phase 0 finds
contention, the harness fix multiplies with all of the above.
