"""Parity tests for bouquet.fast_gp (the ``--acq-engine fast-*`` acquisition).

The closed-form posterior cache must agree with the gradient GP's own
``posterior`` (mean and variance) and with autograd through BoTorch's
``LogExpectedImprovement`` (value and input gradient), for every kernel arm, with
symmetry folding and with a gradient window (some points value-only). The
float32 cache only has to be close; the optimizer has to return an in-box,
feasible candidate and honour the feasibility fallback order.
"""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("botorch")

from botorch.acquisition.analytic import LogExpectedImprovement  # noqa: E402

from bouquet.fast_gp import (  # noqa: E402
    FAST_ENGINES,
    PeriodicPosteriorCache,
    log_ei,
    log_ei_and_grad,
    optimize_acqf_fast,
)
from bouquet.gradient_gp import _JITTER, GradientEnhancedPeriodicGP, _softplus_inv  # noqa: E402
from bouquet.surrogate import unit_bounds  # noqa: E402


def _make_gp(d=4, n=30, arm="product", symmetry=None, window=True, seed=0):
    """Gradient GP on a smooth toy surface. ``window``: True keeps gradients on 2/3 of
    the points, False on all, "none" on none (value-only conditioning, n_grad = 0)."""
    g = torch.Generator().manual_seed(seed)
    X = torch.rand(n, d, generator=g, dtype=torch.float64)
    y = torch.sin(2 * math.pi * X).sum(-1, keepdim=True)
    grad = 2 * math.pi * torch.cos(2 * math.pi * X)
    mask = None
    if window == "none":
        mask = torch.zeros(n, dtype=torch.bool)
    elif window:
        mask = torch.ones(n, dtype=torch.bool)
        mask[::3] = False
    gp = GradientEnhancedPeriodicGP(
        X, y, grad, grad_mask=mask, kernel_arm=arm, symmetry_orders=symmetry, condition=False
    )
    # Non-trivial hyperparameters, including per-dimension ones for ARD/hierarchical.
    with torch.no_grad():
        ls = 0.4 + 0.3 * torch.rand(gp.kernel.raw_lengthscale.shape, generator=g)
        gp.kernel.lengthscale = ls.to(X)
        if gp.kernel.log_lengthscale_delta is not None:
            gp.kernel.log_lengthscale_delta.copy_(0.2 * torch.randn(d, generator=g))
        gp.raw_outputscale.fill_(_softplus_inv(1.7))
        gp.raw_value_noise.fill_(_softplus_inv(1e-3))
        gp.raw_grad_noise.fill_(_softplus_inv(2e-3))
        gp.mean_const.fill_(0.3)
    gp.condition()
    return gp, y


def _logei(gp, best_f):
    """BoTorch LogEI with a float64 threshold, as select_next_point builds it (a python
    float would be stored as float32 and round the incumbent by ~1e-8)."""
    return LogExpectedImprovement(
        gp, best_f=torch.as_tensor(best_f, dtype=torch.float64), maximize=True
    )


CASES = [
    dict(arm="product"),
    dict(arm="ard"),
    dict(arm="hierarchical"),
    dict(arm="product", symmetry=(1, 3, 1, 2)),
    dict(arm="ard", window=False),
    dict(arm="product", d=1),
    dict(arm="product", window="none"),
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: "-".join(f"{k}={v}" for k, v in c.items()))
def test_mean_var_matches_posterior(case):
    gp, _ = _make_gp(**case)
    cache = PeriodicPosteriorCache(gp)
    Xs = torch.rand(17, gp._d, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    post = gp.posterior(Xs.unsqueeze(1))
    mean, var = cache.mean_var(Xs)
    torch.testing.assert_close(mean, post.mean.reshape(-1), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(
        var.clamp_min(_JITTER), post.variance.reshape(-1), rtol=1e-9, atol=1e-10
    )


@pytest.mark.parametrize("case", CASES, ids=lambda c: "-".join(f"{k}={v}" for k, v in c.items()))
def test_log_ei_and_grad_match_autograd(case):
    gp, y = _make_gp(**case)
    best_f = float(y.max())
    cache = PeriodicPosteriorCache(gp)
    Xs = torch.rand(9, gp._d, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    val, grad = log_ei_and_grad(cache, Xs, best_f)

    acqf = _logei(gp, best_f)
    Xr = Xs.clone().unsqueeze(1).requires_grad_(True)
    ref = acqf(Xr)
    (ref_grad,) = torch.autograd.grad(ref.sum(), Xr)
    torch.testing.assert_close(val, ref.detach(), rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(grad, ref_grad.squeeze(1), rtol=1e-7, atol=1e-8)


def test_mean_var_grads_match_autograd_directly():
    """Mean/variance gradients separately (log-EI can mask a wrong variance sign)."""
    gp, _ = _make_gp(arm="ard", symmetry=(2, 1, 1, 3))
    cache = PeriodicPosteriorCache(gp)
    Xs = torch.rand(6, gp._d, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    _, dmean = cache.value_and_grad(Xs, lambda m, v: m)
    _, dvar = cache.value_and_grad(Xs, lambda m, v: v)
    Xr = Xs.clone().unsqueeze(1).requires_grad_(True)
    post = gp.posterior(Xr)
    (gm,) = torch.autograd.grad(post.mean.sum(), Xr, retain_graph=True)
    (gv,) = torch.autograd.grad(post.variance.sum(), Xr)
    torch.testing.assert_close(dmean, gm.squeeze(1), rtol=1e-8, atol=1e-9)
    torch.testing.assert_close(dvar, gv.squeeze(1), rtol=1e-7, atol=1e-9)


def test_float32_cache_is_close():
    gp, y = _make_gp(arm="product", n=60)
    best_f = float(y.max())
    Xs = torch.rand(20, gp._d, dtype=torch.float64, generator=torch.Generator().manual_seed(11))
    v64, g64 = log_ei_and_grad(PeriodicPosteriorCache(gp), Xs, best_f)
    v32, g32 = log_ei_and_grad(PeriodicPosteriorCache(gp, torch.float32), Xs, best_f)
    assert v32.dtype == torch.float64  # always handed back to L-BFGS-B in float64
    torch.testing.assert_close(v32, v64, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(g32, g64, rtol=1e-2, atol=1e-2)


def test_log_ei_floor_matches_botorch_far_from_data():
    """In the improvement tail log-EI must not lose precision (helper used verbatim)."""
    gp, y = _make_gp()
    cache = PeriodicPosteriorCache(gp)
    Xs = gp._train_X[:4]  # at data: tiny sigma, u << 0 for non-incumbents
    best_f = float(y.max()) + 5.0
    ref = _logei(gp, best_f)(Xs.unsqueeze(1))
    torch.testing.assert_close(log_ei(*cache.mean_var(Xs), best_f), ref, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("engine", sorted(FAST_ENGINES))
def test_optimizer_returns_feasible_in_box(engine):
    gp, y = _make_gp(d=3, n=25)
    bounds = unit_bounds(3, torch.float64, torch.device("cpu"))

    def feasible(x_deg):  # forbid a slab of the box
        return ~((x_deg[:, 0] > 100.0) & (x_deg[:, 0] < 200.0))

    stats = {}
    acqf = _logei(gp, float(y.max()))
    cand = optimize_acqf_fast(acqf, engine, bounds, 6, 6, feasible, seed_offset=1, stats=stats)
    assert cand.shape == (1, 3)
    assert bool(((cand >= 0) & (cand <= 1)).all())
    assert bool(feasible(cand.numpy() * 360.0)[0])
    assert stats["acq_restarts"] == 6 and stats["acq_calls"] > 1
    assert stats["acq_points"] >= stats["acq_calls"]


def test_optimizer_f64_matches_botorch_optimum():
    """fast-f64-box finds the same optimum value as BoTorch's optimize_acqf."""
    from bouquet.surrogate import optimize_acqf_clash_free

    gp, y = _make_gp(d=3, n=25, seed=4)
    best_f = float(y.max())
    bounds = unit_bounds(3, torch.float64, torch.device("cpu"))

    def feasible(x_deg):
        return np.ones(len(x_deg), dtype=bool)

    acqf = _logei(gp, best_f)
    ref = optimize_acqf_clash_free(acqf, bounds, 8, 8, feasible, seed_offset=2)
    fast = optimize_acqf_fast(acqf, "fast-f64-box", bounds, 8, 8, feasible, seed_offset=2)
    with torch.no_grad():
        a_ref = float(acqf(ref.unsqueeze(1)))
        a_fast = float(acqf(fast.unsqueeze(1)))
    assert a_fast == pytest.approx(a_ref, abs=1e-6)
    torch.testing.assert_close(fast, ref, rtol=0, atol=1e-4)


def test_optimizer_skips_clashed_restarts_before_pool_fallback(monkeypatch):
    """When the best refined optimum clashes, the next-best clash-free one is taken."""
    gp, y = _make_gp(d=2, n=20)
    bounds = unit_bounds(2, torch.float64, torch.device("cpu"))
    n_feasible_calls = 0

    def feasible(x_deg):
        nonlocal n_feasible_calls
        n_feasible_calls += 1
        mask = np.ones(len(x_deg), dtype=bool)
        if n_feasible_calls > 1:  # pool draw passes; first refined row "clashes"
            mask[0] = False
        return mask

    seen = {}

    def fake_lbfgs(func, x0, **kw):  # "refinement" returns the seeds unchanged
        seen["x0"] = x0.copy()
        return x0, None, None

    monkeypatch.setattr("botorch.optim.batched_lbfgs_b.fmin_l_bfgs_b_batched", fake_lbfgs)
    acqf = _logei(gp, float(y.max()))
    cand = optimize_acqf_fast(acqf, "fast-f64-box", bounds, 4, 4, feasible)
    x0 = torch.from_numpy(seen["x0"])
    scores = log_ei(*PeriodicPosteriorCache(gp).mean_var(x0), float(y.max()))
    order = torch.argsort(scores, descending=True).tolist()
    expected = next(i for i in order if i != 0)
    torch.testing.assert_close(cand, x0[expected].unsqueeze(0))


def test_optimizer_falls_back_to_best_pool_point_when_all_refined_clash(monkeypatch):
    gp, y = _make_gp(d=2, n=20)
    bounds = unit_bounds(2, torch.float64, torch.device("cpu"))
    n_feasible_calls = 0

    def feasible(x_deg):  # the pool draw passes; every refined optimum "clashes"
        nonlocal n_feasible_calls
        n_feasible_calls += 1
        return np.full(len(x_deg), n_feasible_calls == 1)

    seen = {}

    def fake_lbfgs(func, x0, **kw):  # refinement moves every restart off its seed
        seen["x0"] = x0.copy()
        return x0 * 0.5, None, None

    monkeypatch.setattr("botorch.optim.batched_lbfgs_b.fmin_l_bfgs_b_batched", fake_lbfgs)
    acqf = _logei(gp, float(y.max()))
    cand = optimize_acqf_fast(acqf, "fast-f64-box", bounds, 4, 4, feasible)
    # The best-scoring seed (seeds are passed best first) is the fallback.
    torch.testing.assert_close(cand, torch.from_numpy(seen["x0"][:1]))


@pytest.mark.parametrize("engine", sorted(FAST_ENGINES))
def test_optimizer_unconstrained_path(engine):
    """feasible=None seeds from BoTorch's raw-sample initializer and returns the best."""
    gp, y = _make_gp(d=3, n=25, seed=2)
    bounds = unit_bounds(3, torch.float64, torch.device("cpu"))
    acqf = _logei(gp, float(y.max()))
    stats = {}
    cand = optimize_acqf_fast(acqf, engine, bounds, 5, 16, None, stats=stats)
    assert cand.shape == (1, 3) and bool(((cand >= 0) & (cand <= 1)).all())
    assert stats["acq_restarts"] == 5


def _deg_data(n=14, d=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    x_deg = torch.rand(n, d, generator=g, dtype=torch.double) * 360.0
    t = torch.deg2rad(x_deg)
    e = 0.05 * torch.cos(t).sum(-1)
    return x_deg, e - e.min(), -0.05 * torch.sin(t)


@pytest.mark.parametrize("engine", ["botorch", *sorted(FAST_ENGINES)])
def test_select_next_point_engines(engine):
    from bouquet.surrogate import SurrogateSettings, select_next_point

    x_deg, e, grad = _deg_data()
    res = select_next_point(
        x_deg,
        e,
        SurrogateSettings(acq_engine=engine, acq_num_restarts=6, acq_raw_samples=6),
        observed_gradients=grad,
        use_gradients=True,
        return_certificate=True,
        feasible=lambda x: np.ones(len(x), dtype=bool),
    )
    assert res.candidate_deg.shape == (3,)
    assert np.all((res.candidate_deg >= 0) & (res.candidate_deg <= 360))
    assert res.certificate["acq_restarts"] == 6


def test_fast_engine_falls_back_for_pibo_and_value_gp(monkeypatch):
    """PiBO-wrapped steps and value-only GPs never reach the fast optimizer."""
    import bouquet.fast_gp as F
    from bouquet.surrogate import SurrogateSettings, select_next_point

    class FlatPrior(torch.nn.Module):  # log-prior 0 everywhere; only its presence matters
        def forward(self, X):
            return X.new_zeros(X.shape[:-1])

    def boom(*a, **k):
        raise AssertionError("fast engine used")

    monkeypatch.setattr(F, "optimize_acqf_fast", boom)
    x_deg, e, grad = _deg_data()
    settings = SurrogateSettings(acq_engine="fast-f64-box", acq_num_restarts=4, acq_raw_samples=4)
    select_next_point(x_deg, e, settings)  # value-only GP
    prior = FlatPrior()
    select_next_point(
        x_deg,
        e,
        settings,
        observed_gradients=grad,
        use_gradients=True,
        prior_module=prior,
        prior_exponent=1.0,
    )
    with pytest.raises(AssertionError, match="fast engine used"):
        select_next_point(x_deg, e, settings, observed_gradients=grad, use_gradients=True)


def test_acq_engine_is_validated():
    from bouquet.config import RunOptions
    from bouquet.surrogate import SurrogateSettings

    with pytest.raises(ValueError):
        SurrogateSettings(acq_engine="fast")
    with pytest.raises(ValueError):
        RunOptions(acq_engine="nope")


def test_certificate_from_cache_matches_posterior():
    from bouquet.surrogate import _compute_certificate

    gp, y = _make_gp(d=3, n=25)
    base = _logei(gp, float(y.max()))
    cand = torch.rand(1, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    args = (gp, base, gp._train_X, cand, torch.tensor([[0.7]]), torch.tensor([[0.1]]), (0.5, 2.0))
    ref = _compute_certificate(*args)
    fast = _compute_certificate(*args, mean_var=PeriodicPosteriorCache(gp).mean_var)
    assert fast["mu_min"] == pytest.approx(ref["mu_min"], rel=1e-10)
    assert fast["alpha_max"] == pytest.approx(ref["alpha_max"], rel=1e-8)
    assert fast["lb"] == pytest.approx(ref["lb"], rel=1e-10)
    # The float32 arms score the certificate in float32: close, not exact.
    f32 = _compute_certificate(*args, mean_var=PeriodicPosteriorCache(gp, torch.float32).mean_var)
    assert f32["mu_min"] == pytest.approx(ref["mu_min"], rel=1e-4, abs=1e-5)
    assert f32["alpha_max"] == pytest.approx(ref["alpha_max"], rel=1e-3, abs=1e-6)
    assert f32["lb"] == pytest.approx(ref["lb"], rel=1e-3, abs=1e-4)


def test_engine_names_match_config():
    from bouquet.config import ACQ_ENGINES

    assert ACQ_ENGINES == ("botorch", *FAST_ENGINES)


def test_float64_threshold_parity():
    """A float64 incumbent (as select_next_point passes it) must stay float64 in the
    fast engine: log-EI, its gradient and the chosen optimum match BoTorch given the
    same tensor threshold, with no float32 rounding of best_f on the way."""
    gp, y = _make_gp(d=3, n=25, seed=4)
    best_f = torch.tensor(float(y.max()) + 1.0 / 3.0, dtype=torch.float64)  # not f32-exact
    acqf = _logei(gp, best_f)
    assert acqf.best_f.dtype == torch.float64

    Xs = torch.rand(9, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(8))
    val, grad = log_ei_and_grad(PeriodicPosteriorCache(gp), Xs, float(acqf.best_f))
    Xr = Xs.clone().unsqueeze(1).requires_grad_(True)
    ref = acqf(Xr)
    (ref_grad,) = torch.autograd.grad(ref.sum(), Xr)
    torch.testing.assert_close(val, ref.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(grad, ref_grad.squeeze(1), rtol=1e-9, atol=1e-10)

    from bouquet.surrogate import optimize_acqf_clash_free

    bounds = unit_bounds(3, torch.float64, torch.device("cpu"))

    def feasible(x_deg):
        return np.ones(len(x_deg), dtype=bool)

    ref_x = optimize_acqf_clash_free(acqf, bounds, 8, 8, feasible, seed_offset=2)
    fast_x = optimize_acqf_fast(acqf, "fast-f64-box", bounds, 8, 8, feasible, seed_offset=2)
    with torch.no_grad():
        assert float(acqf(fast_x.unsqueeze(1))) == pytest.approx(
            float(acqf(ref_x.unsqueeze(1))), abs=1e-9
        )
    torch.testing.assert_close(fast_x, ref_x, rtol=0, atol=1e-4)
