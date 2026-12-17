"""The GP covariance arms: the shipped product kernel and its ARD variant.

Only two arms survive. A first-order additive component and two pairwise
("trellis") variants were built, measured and removed -- see
``bouquet.surrogate.make_covar_module`` for why, in short: the additive term won held-out
prediction decisively and then made the end-to-end SEARCH worse, so predictive
accuracy and search utility are anti-correlated for this surrogate.
"""

import math

import pytest
import torch

from bouquet.config import KERNEL_ARMS
from bouquet.gradient_gp import GradientEnhancedPeriodicGP
from bouquet.surrogate import SurrogateSettings, fit_value_gp, make_covar_module, select_next_point


@pytest.fixture(autouse=True)
def double_precision():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.double)
    yield
    torch.set_default_dtype(old)


@pytest.fixture
def X():
    return torch.rand(24, 5, dtype=torch.double)


class TestValueKernelArms:
    def test_every_arm_builds_a_valid_covariance(self, X):
        for arm in KERNEL_ARMS:
            K = make_covar_module(X.shape[1], arm=arm)(X, X).to_dense()
            assert K.shape == (len(X), len(X)), arm
            assert torch.linalg.eigvalsh(K).min() > -1e-8, arm

    def test_ard_has_one_lengthscale_per_torsion(self, X):
        d = X.shape[1]
        assert make_covar_module(d, arm="ard").base_kernel.lengthscale.numel() == d
        assert make_covar_module(d, arm="product").base_kernel.lengthscale.numel() == 1

    def test_period_is_fixed_at_one_in_every_arm(self, X):
        """/360 inputs make the period exactly 1.0: never a fitted hyperparameter."""
        for arm in KERNEL_ARMS:
            for sym in (None, (1, 3, 1, 2, 1)):
                base = make_covar_module(X.shape[1], arm=arm, symmetry_orders=sym).base_kernel
                assert torch.allclose(base.period_length, torch.ones(())), (arm, sym)
                assert not base.raw_period_length.requires_grad, (arm, sym)

    def test_ard_reduces_to_product_when_lengthscales_are_equal(self, X):
        """ARD is a strict generalization, so equal lengthscales must recover product."""
        d = X.shape[1]
        ard, prod = make_covar_module(d, arm="ard"), make_covar_module(d, arm="product")
        with torch.no_grad():
            ard.outputscale = prod.outputscale
            ard.base_kernel.lengthscale = torch.full((1, d), float(prod.base_kernel.lengthscale))
        assert torch.allclose(ard(X, X).to_dense(), prod(X, X).to_dense(), atol=1e-10)

    def test_ard_falls_back_below_two_torsions(self):
        """One torsion has nothing to differentiate, so ARD is the product kernel."""
        assert not hasattr(make_covar_module(1, arm="ard"), "kernels")

    def test_unknown_arm_rejected(self):
        with pytest.raises(ValueError):
            make_covar_module(4, arm="additive")  # removed; must not silently pass

    def test_fits_through_the_standard_gp_path(self, X):
        d = X.shape[1]
        torch.manual_seed(0)
        y = torch.sin(2 * math.pi * X[:, 0])[:, None].double()
        for arm in KERNEL_ARMS:
            gp = fit_value_gp(X, y, covar_module=make_covar_module(d, arm=arm))
            gp.eval()
            with torch.no_grad():
                pred = gp.likelihood(gp(X)).mean
            assert torch.isfinite(pred).all(), arm


class TestGradientKernelArms:
    def test_both_arms_fit_and_predict(self):
        torch.manual_seed(0)
        n, d = 18, 4
        X, Y, G = torch.rand(n, d), torch.randn(n, 1), torch.randn(n, d)
        for arm in KERNEL_ARMS:
            gp = GradientEnhancedPeriodicGP(X, Y, G, period=1.0, kernel_arm=arm)
            gp.fit(steps=10)
            assert torch.isfinite(gp.posterior(torch.rand(4, 1, d)).mean).all(), arm

    def test_ard_gives_the_gradient_kernel_per_torsion_lengthscales(self):
        n, d = 12, 4
        X, Y, G = torch.rand(n, d), torch.randn(n, 1), torch.randn(n, d)
        prod = GradientEnhancedPeriodicGP(X, Y, G, period=1.0, kernel_arm="product")
        ard = GradientEnhancedPeriodicGP(X, Y, G, period=1.0, kernel_arm="ard")
        assert prod.kernel.lengthscale.numel() == 1
        assert ard.kernel.lengthscale.numel() == d

    def test_unknown_arm_rejected(self):
        n, d = 8, 3
        X, Y, G = torch.rand(n, d), torch.randn(n, 1), torch.randn(n, d)
        with pytest.raises(ValueError):
            GradientEnhancedPeriodicGP(X, Y, G, period=1.0, kernel_arm="ard_additive")


class TestHierarchicalArm:
    """Tests for partially-pooled ARD ('hierarchical') periodic kernels."""

    def test_hierarchical_equals_product_at_zero_delta(self, X):
        d = X.shape[1]
        hier = make_covar_module(d, arm="hierarchical")
        prod = make_covar_module(d, arm="product")
        with torch.no_grad():
            hier.outputscale = prod.outputscale
            hier.base_kernel.lengthscale = float(prod.base_kernel.lengthscale)
        assert torch.allclose(hier(X, X).to_dense(), prod(X, X).to_dense(), atol=1e-10)
        assert hier.base_kernel.log_lengthscale_delta.shape == (d,)
        assert torch.allclose(hier.base_kernel.log_lengthscale_delta, torch.zeros(d))

    def test_hierarchical_shrinks_deviations_on_value_and_gradient_gps(self):
        torch.manual_seed(0)
        n, d = 16, 5
        X = torch.rand(n, d, dtype=torch.double)
        # Pure noise: tighter prior should keep log_lengthscale_delta closer to 0.
        Y = torch.randn(n, 1, dtype=torch.double)
        G = torch.randn(n, d, dtype=torch.double)

        gp_tight = fit_value_gp(
            X, Y, covar_module=make_covar_module(d, arm="hierarchical", hierarchical_std=0.1)
        )
        gp_loose = fit_value_gp(
            X, Y, covar_module=make_covar_module(d, arm="hierarchical", hierarchical_std=5.0)
        )
        tight_norm = gp_tight.covar_module.base_kernel.log_lengthscale_delta.detach().abs().mean()
        loose_norm = gp_loose.covar_module.base_kernel.log_lengthscale_delta.detach().abs().mean()
        assert tight_norm < loose_norm

        ggp_tight = GradientEnhancedPeriodicGP(
            X, Y, G, period=1.0, kernel_arm="hierarchical", hierarchical_std=0.1
        ).fit(steps=40)
        ggp_loose = GradientEnhancedPeriodicGP(
            X, Y, G, period=1.0, kernel_arm="hierarchical", hierarchical_std=5.0
        ).fit(steps=40)
        assert (
            ggp_tight.kernel.log_lengthscale_delta.detach().abs().mean()
            < ggp_loose.kernel.log_lengthscale_delta.detach().abs().mean()
        )
        priors = [name for name, *_ in ggp_tight.kernel.named_priors()]
        assert priors == ["log_delta_prior"]

    def test_hierarchical_matches_equivalent_ard_with_symmetry(self, X):
        d = X.shape[1]
        sym = [1, 3, 1, 2, 1]
        delta = torch.tensor([0.2, -0.5, 0.0, 0.7, -0.3], dtype=torch.double)
        l0 = 1.4
        expected_ls = l0 * torch.exp(delta)

        hier_v = make_covar_module(
            d, arm="hierarchical", lengthscale_prior="dim_scaled", symmetry_orders=sym
        )
        ard_v = make_covar_module(d, arm="ard", lengthscale_prior="dim_scaled", symmetry_orders=sym)
        with torch.no_grad():
            hier_v.outputscale = ard_v.outputscale
            hier_v.base_kernel.lengthscale = l0
            hier_v.base_kernel.log_lengthscale_delta.copy_(delta)
            ard_v.base_kernel.lengthscale = expected_ls.unsqueeze(0)
        assert torch.allclose(hier_v(X, X).to_dense(), ard_v(X, X).to_dense(), atol=1e-10)

        torch.manual_seed(1)
        Y = torch.randn(len(X), 1, dtype=torch.double)
        G = torch.randn(len(X), d, dtype=torch.double)
        hier_g = GradientEnhancedPeriodicGP(
            X, Y, G, period=1.0, kernel_arm="hierarchical", symmetry_orders=sym, condition=False
        )
        ard_g = GradientEnhancedPeriodicGP(
            X, Y, G, period=1.0, kernel_arm="ard", symmetry_orders=sym, condition=False
        )
        with torch.no_grad():
            hier_g.kernel.lengthscale = torch.full((1, 1), l0, dtype=torch.double)
            hier_g.kernel.log_lengthscale_delta.copy_(delta)
            ard_g.kernel.lengthscale = expected_ls.unsqueeze(0)
        hier_g.condition()
        ard_g.condition()
        Xt = torch.rand(6, 1, d, dtype=torch.double)
        assert torch.allclose(hier_g.posterior(Xt).mean, ard_g.posterior(Xt).mean, atol=1e-10)
        assert torch.allclose(
            hier_g.posterior(Xt).variance, ard_g.posterior(Xt).variance, atol=1e-10
        )

    def test_gradient_gp_freeze_reload_and_select_next_point(self):
        torch.manual_seed(2)
        n, d = 10, 5
        X_deg = torch.rand(n, d, dtype=torch.double) * 360.0
        energies = torch.randn(n, dtype=torch.double)
        grads = torch.randn(n, d, dtype=torch.double)
        sym = (1, 1, 3, 1, 1)

        settings = SurrogateSettings(
            kernel_arm="hierarchical",
            lengthscale_prior="dim_scaled",
            symmetry_orders=sym,
            acq_num_restarts=4,
            acq_raw_samples=8,
        )
        # Value-only path
        res_v = select_next_point(X_deg, energies, settings)
        assert res_v.candidate_deg.shape == (d,)

        # Gradient cold fit + frozen condition-only reload
        res_cold = select_next_point(
            X_deg,
            energies,
            settings,
            observed_gradients=grads,
            use_gradients=True,
            return_hypers=True,
        )
        assert res_cold.gp_hypers is not None
        res_frozen = select_next_point(
            X_deg,
            energies,
            settings,
            observed_gradients=grads,
            use_gradients=True,
            gp_frozen_hypers=res_cold.gp_hypers,
        )
        assert res_frozen.candidate_deg.shape == (d,)
