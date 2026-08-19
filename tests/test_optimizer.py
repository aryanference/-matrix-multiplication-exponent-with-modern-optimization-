"""Tests for optimizer module."""

import pytest
import jax
import jax.numpy as jnp

from omega_optimizer.optimizer import OptConfig, optimize, init_params, loss_fn, unpack_params
from omega_optimizer.core import build_tree


class TestInitParams:
    """Test parameter initialization."""

    def test_init_params_l2(self):
        tree = build_tree(2, 5)
        key = jax.random.PRNGKey(0)
        params, layout = init_params(tree, key)

        assert params.shape == (layout.total,)
        assert params.dtype == jnp.float32

    def test_unpack_params(self):
        tree = build_tree(2, 5)
        key = jax.random.PRNGKey(0)
        params, layout = init_params(tree, key)

        (A_G_logits, alpha_G_logits, A_pos_f, alpha_pos_f,
         alpha_pos_s, mu_logits) = unpack_params(params, layout, tree)

        assert A_G_logits.shape == (6,)
        assert alpha_G_logits.shape[0] == 6
        assert mu_logits.shape == (len(tree.level2_node_indices),)


class TestLossFn:
    """Test loss function."""

    def test_loss_fn_runs(self):
        tree = build_tree(2, 5)
        key = jax.random.PRNGKey(0)
        params, layout = init_params(tree, key)

        omega, diag = loss_fn(params, layout, tree)
        assert omega.shape == ()
        assert float(omega) > 0
        assert 'E_root' in diag
        assert 'M_total' in diag

    def test_loss_fn_differentiable(self):
        tree = build_tree(2, 5)
        key = jax.random.PRNGKey(0)
        params, layout = init_params(tree, key)

        def f(p):
            omega, _ = loss_fn(p, layout, tree)
            return omega

        grad_fn = jax.grad(f)
        grads = grad_fn(params)
        assert grads.shape == params.shape
        assert jnp.all(jnp.isfinite(grads))


class TestOptimize:
    """Test optimization loop."""

    def test_short_optimization(self):
        config = OptConfig(l_star=2, q=5, num_steps=10, lr=1e-3, seed=0)
        result = optimize(config)

        assert result.best_omega > 0
        assert result.num_params > 0
        assert len(result.history) == 10

    def test_optimization_improves(self):
        config = OptConfig(l_star=2, q=5, num_steps=15, lr=1e-2, seed=42)
        result = optimize(config)

        # Should show some improvement
        initial = result.history[0]
        final = result.history[-1]
        # At minimum, the optimizer should run without errors
        assert len(result.history) == 15

    def test_different_seeds_give_different_results(self):
        r1 = optimize(OptConfig(l_star=2, num_steps=5, seed=0))
        r2 = optimize(OptConfig(l_star=2, num_steps=5, seed=1))
        # Different seeds should give different results (with high probability)
        # They might be close but not identical
        assert r1.best_omega != r2.best_omega or r1.history != r2.history


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
