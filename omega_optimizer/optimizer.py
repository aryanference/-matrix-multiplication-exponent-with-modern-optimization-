"""Pure functional JAX optimizer for the matrix multiplication exponent.

All state is explicit — no mutable side effects inside traced functions.
Parameters are a flat float32 array; the loss is a pure function.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import optax

from omega_optimizer.core import TreeStructure, build_tree, forward


# ---------------------------------------------------------------------------
# Parameter layout
# ---------------------------------------------------------------------------

@dataclass
class ParamLayout:
    """Tracks where each parameter group lives in the flat parameter vector."""
    total: int = 0

    # Offsets and sizes (filled during init)
    a_g_offset: int = 0;       a_g_size: int = 6
    alpha_g_offset: int = 0;   alpha_g_size: int = 0

    # Per-level positive node params
    a_pos_offsets: dict[int, int] = field(default_factory=dict)
    a_pos_sizes: dict[int, int] = field(default_factory=dict)
    alpha_pos_offsets: dict[int, int] = field(default_factory=dict)
    alpha_pos_sizes: dict[int, int] = field(default_factory=dict)
    alpha_pos_splits: dict[int, jnp.ndarray] = field(default_factory=dict)  # level -> (n_nodes,) actual split counts

    # Level-2 mu
    mu_offset: int = 0
    mu_size: int = 0


def init_params(tree: TreeStructure, key: jax.Array) -> tuple[jnp.ndarray, ParamLayout]:
    """Initialize all parameters as a flat array. Returns (params, layout)."""
    layout = ParamLayout()
    parts = []

    # A_G: logits for 6 regions
    layout.a_g_offset = layout.total
    key, sub = jax.random.split(key)
    a_g = jax.random.normal(sub, (6,))
    parts.append(a_g)
    layout.total += 6

    # alpha_G: logits for shapes per region
    layout.alpha_g_offset = layout.total
    n_root_shapes = tree.num_alpha_root
    key, sub = jax.random.split(key)
    alpha_g = jax.random.normal(sub, (6, n_root_shapes))
    parts.append(alpha_g.ravel())
    layout.alpha_g_size = 6 * n_root_shapes
    layout.total += 6 * n_root_shapes

    # Positive-shape node params at levels 3..l_star
    for ell in range(3, tree.l_star + 1):
        if ell not in tree.positive_node_indices:
            continue
        n_nodes = len(tree.positive_node_indices[ell])
        splits_per_node = [len(tree.split_shape_indices[int(i)])
                           for i in tree.positive_node_indices[ell]]
        max_splits = max(splits_per_node) if splits_per_node else 1
        splits_arr = jnp.array(splits_per_node, dtype=jnp.int32)

        # A_T: (n_nodes, 6)
        layout.a_pos_offsets[ell] = layout.total
        layout.a_pos_sizes[ell] = n_nodes * 6
        key, sub = jax.random.split(key)
        parts.append(jax.random.normal(sub, (n_nodes, 6)).ravel())
        layout.total += n_nodes * 6

        # alpha_T: (n_nodes, 6, max_splits)
        layout.alpha_pos_offsets[ell] = layout.total
        layout.alpha_pos_sizes[ell] = n_nodes * 6 * max_splits
        layout.alpha_pos_splits[ell] = splits_arr
        key, sub = jax.random.split(key)
        parts.append(jax.random.normal(sub, (n_nodes, 6, max_splits)).ravel())
        layout.total += n_nodes * 6 * max_splits

    # Level-2 mu logits
    n_lev2 = len(tree.level2_node_indices)
    layout.mu_offset = layout.total
    layout.mu_size = n_lev2
    key, sub = jax.random.split(key)
    parts.append(jax.random.normal(sub, (n_lev2,)))
    layout.total += n_lev2

    return jnp.concatenate(parts), layout


def unpack_params(flat: jnp.ndarray, layout: ParamLayout, tree: TreeStructure):
    """Unpack flat parameter vector into structured arrays for forward()."""
    def _get(off, shape):
        n = 1
        for s in shape:
            n *= s
        return flat[off:off + n].reshape(shape)

    A_G_logits = _get(layout.a_g_offset, (6,))
    alpha_G_logits = _get(layout.alpha_g_offset, (6, tree.num_alpha_root))

    A_pos_logits_flat = {}
    alpha_pos_logits_flat = {}
    alpha_pos_splits = {}

    for ell in range(3, tree.l_star + 1):
        if ell not in tree.positive_node_indices:
            continue
        n_nodes = len(tree.positive_node_indices[ell])
        n_splits_arr = layout.alpha_pos_splits[ell]
        max_splits = int(jnp.max(n_splits_arr))

        A_pos_logits_flat[ell] = _get(layout.a_pos_offsets[ell], (n_nodes, 6))
        alpha_pos_logits_flat[ell] = _get(layout.alpha_pos_offsets[ell], (n_nodes, 6, max_splits))
        alpha_pos_splits[ell] = n_splits_arr

    mu_logits = _get(layout.mu_offset, (layout.mu_size,))

    return A_G_logits, alpha_G_logits, A_pos_logits_flat, alpha_pos_logits_flat, alpha_pos_splits, mu_logits


# ---------------------------------------------------------------------------
# Loss function (pure!)
# ---------------------------------------------------------------------------

def loss_fn(
    params: jnp.ndarray,
    layout: ParamLayout,
    tree: TreeStructure,
) -> tuple[jnp.ndarray, dict]:
    """Pure loss function. Returns (omega_bound, diagnostics).

    We MINIMIZE this, so we return omega_bound directly
    (lower omega bound = better).
    """
    A_G_logits, alpha_G_logits, A_pos_f, alpha_pos_f, alpha_pos_s, mu_logits = \
        unpack_params(params, layout, tree)

    omega, diag = forward(
        A_G_logits, alpha_G_logits,
        A_pos_f, alpha_pos_f, alpha_pos_s,
        mu_logits, tree,
    )

    return omega, diag


# Differentiable version (only returns scalar)
def loss_scalar(params, layout, tree):
    omega, _ = loss_fn(params, layout, tree)
    return omega


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

@dataclass
class OptConfig:
    l_star: int = 3
    q: int = 5
    lr: float = 1e-3
    num_steps: int = 500
    log_every: int = 10
    seed: int = 42
    weight_decay: float = 0.0


@dataclass
class OptResult:
    best_params: jnp.ndarray
    best_omega: float
    final_omega: float
    history: list[float]
    num_params: int
    runtime_sec: float
    diagnostics: dict


def optimize(config: OptConfig) -> OptResult:
    """Run the full optimization loop."""
    import time

    key = jax.random.PRNGKey(config.seed)
    tree = build_tree(config.l_star, config.q)

    key, sub = jax.random.split(key)
    params, layout = init_params(tree, sub)
    num_params = params.size

    print(f"Tree: l_star={config.l_star}, q={config.q}, {tree.num_nodes} nodes")
    print(f"Parameters: {num_params:,}")

    # Set up optimizer
    optimizer = optax.adam(config.lr)
    if config.weight_decay > 0:
        optimizer = optax.chain(optax.add_decayed_weights(config.weight_decay), optimizer)
    opt_state = optimizer.init(params)

    # Compute gradients (no JIT wrapper since forward() uses tree structure
    # as closures that are not static-argnum compatible)
    grad_fn = jax.value_and_grad(loss_scalar)

    best_omega = float('inf')
    best_params = params
    history = []

    t0 = time.time()

    for step in range(config.num_steps):
        omega_val, grads = grad_fn(params, layout, tree)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

        omega_f = float(omega_val)
        history.append(omega_f)

        if omega_f < best_omega:
            best_omega = omega_f
            best_params = params

        if step % config.log_every == 0:
            print(f"  step {step:4d}  omega <= {omega_f:.6f}  (best: {best_omega:.6f})")

    runtime = time.time() - t0

    # Final diagnostics
    _, diag = loss_fn(best_params, layout, tree)
    final_omega = float(loss_scalar(best_params, layout, tree))

    print(f"\nDone in {runtime:.1f}s. Best omega <= {best_omega:.6f}")

    return OptResult(
        best_params=best_params,
        best_omega=best_omega,
        final_omega=final_omega,
        history=history,
        num_params=num_params,
        runtime_sec=runtime,
        diagnostics={k: float(v) for k, v in diag.items()},
    )
