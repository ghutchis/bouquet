"""Tests for the acquisition cost diagnostics, the single-posterior certificate, and
the PiBO exponent floor."""

import csv
import math
import os

import numpy as np
import pytest
import torch
from botorch.acquisition.analytic import LogExpectedImprovement

from bouquet.io import (
    CERTIFICATE_BASE_FIELDNAMES,
    CERTIFICATE_DIAG_FIELDNAMES,
    certificate_lb_column,
    create_certificate_logger,
)
from bouquet.surrogate import (
    SurrogateSettings,
    _compute_certificate,
    _count_module_calls,
    fit_gradient_gp,
    fit_value_gp,
    make_covar_module,
    select_next_point,
)

D = 3
BETAS = (0.5, 1.0, 2.0)


def _data(n=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    x_deg = torch.rand(n, D, generator=g, dtype=torch.double) * 360.0
    t = torch.deg2rad(x_deg)
    e = 0.05 * torch.cos(t).sum(-1) + 0.02 * torch.cos(2 * t[:, 0] - t[:, 1])
    grad = -0.05 * torch.sin(t)
    grad[:, 0] += -0.04 * torch.sin(2 * t[:, 0] - t[:, 1])
    grad[:, 1] += 0.02 * torch.sin(2 * t[:, 0] - t[:, 1])
    return x_deg, e - e[0], grad


def _standardized(x_deg, e):
    neg = -e[:, None]
    std = neg.std(dim=0, keepdim=True)
    mean = neg.mean(dim=0, keepdim=True)
    return x_deg / 360.0, (neg - mean) / std, std, mean


def _old_alpha_max(gp, base_acqf, train_x, cand, y_std):
    """The pre-change certificate EI: base_acqf re-runs the posterior on the pool."""
    from bouquet.surrogate import cert_sobol_pool

    sobol = cert_sobol_pool(D, cand.dtype, cand.device)
    pool = torch.cat([sobol, train_x.to(cand.dtype), cand], dim=0).unsqueeze(1)
    with torch.no_grad():
        return float((torch.exp(base_acqf(pool)) * float(y_std)).max())


@pytest.mark.parametrize("surrogate", ["value", "gradient"])
def test_certificate_alpha_max_matches_double_posterior(surrogate):
    x_deg, e, grad = _data()
    train_x, train_y, y_std, neg_mean = _standardized(x_deg, e)
    if surrogate == "value":
        gp = fit_value_gp(train_x, train_y, covar_module=make_covar_module(D))
    else:
        cap = torch.full_like(e, 1e9)
        gp = fit_gradient_gp(train_x, train_y, e, cap, grad, y_std)
    base = LogExpectedImprovement(gp, best_f=train_y.max(), maximize=True)
    cand = torch.rand(1, D, dtype=torch.double)

    cert = _compute_certificate(gp, base, train_x, cand, y_std, neg_mean, BETAS)
    old = _old_alpha_max(gp, base, train_x, cand, y_std)
    assert cert["alpha_max"] == pytest.approx(old, rel=1e-10, abs=1e-15)
    assert len(cert["lb"]) == len(BETAS)


def test_count_module_calls_is_passive():
    lin = torch.nn.Linear(D, 1).double()
    stats: dict = {}
    x = torch.rand(5, 1, D, dtype=torch.double)
    ref = lin(x)
    with _count_module_calls(lin, stats, "calls", "points", "t"):
        out = lin(x)
        lin(x[:2])
    assert torch.equal(out, ref)
    assert stats["calls"] == 2
    assert stats["points"] == 5 + 2
    assert stats["t"] >= 0.0
    # hooks are removed on exit
    lin(x)
    assert stats["calls"] == 2
    # None stats/module is a no-op
    with _count_module_calls(None, stats, "calls"):
        pass
    with _count_module_calls(lin, None, "calls"):
        lin(x)


class _QuadPrior(torch.nn.Module):
    """Minimal normalized-input log-prior peaked at 0.5 in every dim."""

    input_in_degrees = False

    def forward(self, X):
        return -((X - 0.5) ** 2).sum(-1)


def _all_feasible(angles):
    return np.ones(len(np.atleast_2d(angles)), dtype=bool)


def _select(prior_exponent, floor, certificate=True):
    x_deg, e, grad = _data()
    return select_next_point(
        x_deg,
        e,
        SurrogateSettings(
            prior_exponent_floor=floor, cert_betas=BETAS, acq_num_restarts=4, acq_raw_samples=4
        ),
        prior_module=_QuadPrior(),
        prior_exponent=prior_exponent,
        observed_gradients=grad,
        use_gradients=True,
        return_certificate=certificate,
        feasible=_all_feasible,
    )


def test_diagnostics_populated_and_do_not_change_candidate():
    with_diag = _select(prior_exponent=0.5, floor=1e-4)
    without = _select(prior_exponent=0.5, floor=1e-4, certificate=False)
    np.testing.assert_array_equal(with_diag.candidate_deg, without.candidate_deg)
    assert without.certificate is None

    cert = with_diag.certificate
    assert cert["acq_restarts"] == 4
    assert cert["acq_calls"] >= 1
    assert cert["acq_points"] >= cert["acq_calls"]
    assert cert["t_prior"] > 0.0  # PiBO active above the floor
    assert 0.0 <= cert["t_cert"]
    for key in ("t_gp_fit", "t_acq", "mu_min", "alpha_max", "lb"):
        assert key in cert


def test_prior_floor_drops_pibo():
    assert _select(prior_exponent=5e-5, floor=1e-4).certificate["t_prior"] == 0.0
    # floor 0 restores the old "any positive exponent" behaviour
    assert _select(prior_exponent=5e-5, floor=0.0).certificate["t_prior"] > 0.0
    # below the floor is exactly the no-prior acquisition
    np.testing.assert_array_equal(
        _select(prior_exponent=5e-5, floor=1e-4, certificate=False).candidate_deg,
        _select(prior_exponent=0.0, floor=1e-4, certificate=False).candidate_deg,
    )


def test_certificate_logger_appends_diag_columns_last(tmp_path):
    path = tmp_path / "cert.csv"
    log = create_certificate_logger(path, BETAS)
    cert = {
        "mu_min": -0.1,
        "alpha_max": 0.01,
        "lb": [-0.2, -0.3, -0.4],
        "t_select": 1.0,
        "t_eval": 2.0,
        "t_gp_fit": 0.1,
        "t_acq": 0.8,
        "t_collective": 0.0,
        "t_cert": 0.05,
        "t_prior": 0.0,
        "acq_calls": 30,
        "acq_points": 70,
        "acq_restarts": 4,
    }
    log(0, -0.05, -0.05, 6, 3.0, cert)
    with path.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames == (
        CERTIFICATE_BASE_FIELDNAMES
        + [certificate_lb_column(b) for b in BETAS]
        + CERTIFICATE_DIAG_FIELDNAMES
    )
    assert rows[0]["acq_calls"] == "30"
    assert math.isclose(float(rows[0]["t_cert"]), 0.05)


@pytest.mark.skipif(
    not os.environ.get("PIXI_ENVIRONMENT_NAME"),
    reason="only the locked pixi environment pins scipy<1.18; a pip install may "
    "legitimately be off the fast path (bouquet warns about it at startup)",
)
def test_botorch_fast_path_in_locked_environment():
    """The pixi environment pins scipy<1.18 so BoTorch keeps its batched L-BFGS-B.
    If this fails under ``pixi run``, the installed environment is not the locked one."""
    from bouquet.surrogate import botorch_fast_path_blockers

    assert botorch_fast_path_blockers() == []


def test_botorch_fast_path_blockers_report_scipy_gate(monkeypatch):
    import scipy

    from bouquet.surrogate import botorch_fast_path_blockers

    monkeypatch.setattr(scipy, "__version__", "1.18.1")
    blockers = botorch_fast_path_blockers()
    assert blockers and any("cipy" in b for b in blockers)


@pytest.mark.parametrize("exponent", [float("inf"), float("nan")])
def test_non_finite_prior_exponent_falls_back_to_log_ei(exponent):
    assert _select(prior_exponent=exponent, floor=1e-4).certificate["t_prior"] == 0.0
