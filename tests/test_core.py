"""Tests for core computation module."""

import pytest
import jax
import jax.numpy as jnp

from omega_optimizer.core import (
    build_tree, shapes_at_level, positive_shapes_at_level, split_shapes,
    entropy_dist, entropy3, forward,
)


class TestShapeHelpers:
    """Test shape enumeration functions."""

    def test_shapes_level_2(self):
        shapes = shapes_at_level(2)
        assert len(shapes) == 15  # C(4+2,2) = 15
        for i, j, k in shapes:
            assert i + j + k == 4

    def test_shapes_level_3(self):
        shapes = shapes_at_level(3)
        for i, j, k in shapes:
            assert i + j + k == 8

    def test_positive_shapes(self):
        pos = positive_shapes_at_level(2)
        assert len(pos) == 3  # (1,1,2), (1,2,1), (2,1,1)
        for i, j, k in pos:
            assert i > 0 and j > 0 and k > 0

    def test_split_shapes(self):
        splits = split_shapes((4, 4, 0), 2)
        for i, j, k in splits:
            assert i <= 4 and j <= 4 and k <= 0
            assert i + j + k == 4


class TestTree:
    """Test tree construction."""

    def test_tree_l2(self):
        tree = build_tree(2, 5)
        assert tree.num_nodes > 0
        assert tree.l_star == 2
        # Root + 6 regions * 15 shapes = 1 + 90 = 91
        assert tree.num_nodes == 91

    def test_tree_l3(self):
        tree = build_tree(3, 5)
        assert tree.num_nodes > 91  # More nodes than l_star=2

    def test_root_has_children(self):
        tree = build_tree(2, 5)
        n_children = int(tree.node_children_end[0]) - int(tree.node_children_start[0])
        assert n_children == 90  # 6 * 15

    def test_shapes_array(self):
        tree = build_tree(2, 5)
        # All root children should sum to 4 (= 2^2)
        root_children_shapes = tree.node_shapes[1:91]
        sums = jnp.sum(root_children_shapes, axis=1)
        assert jnp.all(sums == 4)


class TestEntropy:
    """Test entropy functions."""

    def test_entropy_dist_uniform(self):
        p = jnp.array([0.25, 0.25, 0.25, 0.25])
        h = entropy_dist(p)
        assert abs(float(h) - 2.0) < 0.01  # H(uniform 4) = 2

    def test_entropy_dist_deterministic(self):
        p = jnp.array([1.0, 0.0, 0.0])
        h = entropy_dist(p)
        assert float(h) < 0.01  # H(delta) = 0

    def test_entropy3_symmetric(self):
        h = entropy3(1/3, 1/3, 1/3)
        assert abs(float(h) - jnp.log2(3.0)) < 0.01

    def test_entropy3_binary(self):
        h = entropy3(0.5, 0.5, 0.0)
        assert abs(float(h) - 1.0) < 0.01


class TestForward:
    """Test the forward pass."""

    def test_forward_runs(self):
        tree = build_tree(2, 5)
        key = jax.random.PRNGKey(0)

        # Minimal params
        A_G_logits = jax.random.normal(key, (6,))
        alpha_G_logits = jax.random.normal(key, (6, tree.num_alpha_root))
        mu_logits = jax.random.normal(key, (len(tree.level2_node_indices),))

        omega, diag = forward(
            A_G_logits, alpha_G_logits,
            {}, {}, {},
            mu_logits, tree,
        )

        assert omega.shape == ()
        assert float(omega) > 0

    def test_forward_differentiable(self):
        tree = build_tree(2, 5)

        def f(mu_logits):
            A_G_logits = jnp.zeros(6)
            alpha_G_logits = jnp.zeros((6, tree.num_alpha_root))
            omega, _ = forward(
                A_G_logits, alpha_G_logits,
                {}, {}, {},
                mu_logits, tree,
            )
            return omega

        key = jax.random.PRNGKey(42)
        mu0 = jax.random.normal(key, (len(tree.level2_node_indices),))

        grad_fn = jax.grad(f)
        grads = grad_fn(mu0)
        assert grads.shape == mu0.shape
        assert jnp.all(jnp.isfinite(grads))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
