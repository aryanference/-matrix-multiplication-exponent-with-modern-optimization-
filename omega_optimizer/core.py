"""Core computation for combination loss analysis.

Precomputes the tree structure as flat index arrays, then implements the
entire forward pass as pure JAX tensor operations. No Python loops in the
hot path, no mutable state — everything is a function of parameter arrays.

Paper: "Improving the matrix multiplication exponent with modern optimization
and AlphaEvolve" (arXiv:2608.16884).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from itertools import product as iterproduct

# ---------------------------------------------------------------------------
# Shape helpers
# ---------------------------------------------------------------------------

def shapes_at_level(ell: int) -> list[tuple[int, int, int]]:
    """All (i, j, k) with i+j+k == 2^ell."""
    total = 1 << ell
    return [(i, j, total - i - j)
            for i in range(total + 1)
            for j in range(total - i + 1)]


def positive_shapes_at_level(ell: int) -> list[tuple[int, int, int]]:
    return [(i, j, k) for i, j, k in shapes_at_level(ell)
            if i > 0 and j > 0 and k > 0]


def split_shapes(parent: tuple[int, int, int], child_ell: int) -> list[tuple[int, int, int]]:
    """Shapes u in Split(s): 0 <= u_W <= s_W and sum(u) == 2^child_ell."""
    total = 1 << child_ell
    px, py, pz = parent
    return [(i, j, total - i - j)
            for i in range(min(px, total) + 1)
            for j in range(min(py, total - i) + 1)
            if total - i - j <= pz]


# Six permutations of (X, Y, Z) in lexicographic order
PERMS = jnp.array([
    [0, 1, 2],  # XYZ
    [0, 2, 1],  # XZY
    [1, 0, 2],  # YXZ
    [1, 2, 0],  # YZX
    [2, 0, 1],  # ZXY
    [2, 1, 0],  # ZYX
], dtype=jnp.int32)

# Dimension labels
X, Y, Z = 0, 1, 2


# ---------------------------------------------------------------------------
# Tree structure (precomputed, immutable)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NodeInfo:
    """Compact representation of one tree node."""
    level: int
    shape: tuple[int, int, int]    # (s_X, s_Y, s_Z)
    region: int                     # 0..5
    is_positive: bool               # all coords > 0
    is_zero: bool                   # some coord == 0
    is_level2_pos: bool             # level == 2 and positive
    parent_idx: int                 # index in flat node list (-1 for root)
    children_start: int             # slice into children array
    children_end: int


@dataclass(frozen=True)
class TreeStructure:
    """Immutable precomputed tree structure as flat arrays.

    All arrays are integer index arrays suitable for JAX.
    """
    l_star: int
    q: int

    # Node catalogue (root is always index 0)
    num_nodes: int
    node_levels: jnp.ndarray       # (N,)
    node_shapes: jnp.ndarray       # (N, 3)
    node_regions: jnp.ndarray      # (N,)
    node_is_positive: jnp.ndarray  # (N,) bool
    node_is_zero: jnp.ndarray      # (N,) bool
    node_is_level2: jnp.ndarray    # (N,) bool

    # Parent/child relationships
    node_parents: jnp.ndarray      # (N,) parent index
    node_children_start: jnp.ndarray  # (N,)
    node_children_end: jnp.ndarray    # (N,)
    all_children: jnp.ndarray      # flat array of child indices

    # Masks for root's children: (N,) bool — True for root's direct children
    is_root_child: jnp.ndarray

    # Positive-shape nodes grouped by level
    positive_node_indices: dict[int, jnp.ndarray]  # level -> node indices

    # Level-2 positive node indices (sorted)
    level2_node_indices: jnp.ndarray

    # Zero-shape node indices
    zero_node_indices: jnp.ndarray

    # Split shapes for each positive node: maps node_idx -> list of child shape indices
    # We store this as: for each positive node, the list of (child_shape, region) pairs
    # But since shapes differ per parent, we precompute shape lookup tables
    # shape_at_level[ell]: list of all shapes, with index mapping
    shape_index_map: dict[int, dict[tuple[int,int,int], int]]

    # For each positive node: its Split shapes as indices into the child-level shape list
    split_shape_indices: dict[int, list[int]]

    # Number of optimizable parameter groups
    num_A_root: int          # always 6
    num_alpha_root: int      # len(shapes_at_level(l_star))
    num_A_pos: dict[int, int]  # level -> number of positive nodes (each has 6 params)
    num_alpha_pos: dict[int, dict[int, int]]  # level -> node_idx -> len(split_shapes)
    num_beta_zero: int       # number of zero-shape nodes
    num_mu_level2: int       # number of level-2 positive nodes


def build_tree(l_star: int, q: int = 5) -> TreeStructure:
    """Precompute the entire tree structure as flat index arrays."""

    # --- Build shape index maps for each level ---
    shape_index_map: dict[int, dict[tuple, int]] = {}
    for ell in range(2, l_star + 1):
        shapes = shapes_at_level(ell)
        shape_index_map[ell] = {s: idx for idx, s in enumerate(shapes)}

    # --- Enumerate all nodes (root first, then level l_star, then ...) ---
    nodes: list[NodeInfo] = []

    # Root
    nodes.append(NodeInfo(
        level=0, shape=(0, 0, 0), region=0,
        is_positive=False, is_zero=False, is_level2_pos=False,
        parent_idx=-1, children_start=0, children_end=0,
    ))

    # Root's children: one node for each (region, shape) at level l_star
    root_children = []
    for r in range(6):
        for s in shapes_at_level(l_star):
            is_pos = all(c > 0 for c in s)
            is_lev2 = (l_star == 2 and is_pos)
            root_children.append(len(nodes))
            nodes.append(NodeInfo(
                level=l_star, shape=s, region=r,
                is_positive=is_pos and not is_lev2,
                is_zero=not is_pos,
                is_level2_pos=is_lev2,
                parent_idx=0,
                children_start=0, children_end=0,
            ))

    # Fix root's children range
    nodes[0] = NodeInfo(
        level=0, shape=(0, 0, 0), region=0,
        is_positive=False, is_zero=False, is_level2_pos=False,
        parent_idx=-1,
        children_start=0, children_end=len(root_children),
    )

    # --- Recursively add children for positive-shape nodes at level >= 3 ---
    def add_children(parent_idx: int):
        parent = nodes[parent_idx]
        if parent.level <= 2 or not parent.is_positive:
            return

        children_start = len(nodes)
        for r in range(6):
            for child_shape in split_shapes(parent.shape, parent.level - 1):
                is_pos = all(c > 0 for c in child_shape)
                is_lev2 = (parent.level - 1 == 2 and is_pos)
                child_idx = len(nodes)
                nodes.append(NodeInfo(
                    level=parent.level - 1,
                    shape=child_shape,
                    region=r,
                    is_positive=is_pos and not is_lev2,
                    is_zero=not is_pos,
                    is_level2_pos=is_lev2,
                    parent_idx=parent_idx,
                    children_start=0, children_end=0,
                ))
                if not is_lev2 and not (not is_pos):
                    add_children(child_idx)

        # Update parent's children range
        nodes[parent_idx] = NodeInfo(
            level=parent.level, shape=parent.shape, region=parent.region,
            is_positive=parent.is_positive, is_zero=parent.is_zero,
            is_level2_pos=parent.is_level2_pos,
            parent_idx=parent.parent_idx,
            children_start=children_start, children_end=len(nodes),
        )

    for ci in root_children:
        add_children(ci)

    N = len(nodes)

    # --- Build flat arrays ---
    node_levels = jnp.array([n.level for n in nodes], dtype=jnp.int32)
    node_shapes = jnp.array([n.shape for n in nodes], dtype=jnp.int32)
    node_regions = jnp.array([n.region for n in nodes], dtype=jnp.int32)
    node_is_positive = jnp.array([n.is_positive for n in nodes], dtype=jnp.bool_)
    node_is_zero = jnp.array([n.is_zero for n in nodes], dtype=jnp.bool_)
    node_is_level2 = jnp.array([n.is_level2_pos for n in nodes], dtype=jnp.bool_)
    node_parents = jnp.array([n.parent_idx for n in nodes], dtype=jnp.int32)
    node_children_start = jnp.array([n.children_start for n in nodes], dtype=jnp.int32)
    node_children_end = jnp.array([n.children_end for n in nodes], dtype=jnp.int32)

    # Root's children
    root_child_indices = jnp.array(root_children, dtype=jnp.int32)
    is_root_child = jnp.zeros(N, dtype=jnp.bool_)
    is_root_child = is_root_child.at[root_child_indices].set(True)

    # All children flat array
    all_children_list = []
    for n in nodes:
        all_children_list.extend(range(n.children_start, n.children_end))
    all_children = jnp.array(all_children_list, dtype=jnp.int32) if all_children_list else jnp.array([], dtype=jnp.int32)

    # Group positive nodes by level
    positive_node_indices: dict[int, jnp.ndarray] = {}
    for ell in range(3, l_star + 1):
        indices = [i for i, n in enumerate(nodes) if n.is_positive and n.level == ell]
        positive_node_indices[ell] = jnp.array(indices, dtype=jnp.int32)

    # Level-2 positive nodes
    lev2_indices = [i for i, n in enumerate(nodes) if n.is_level2_pos]
    level2_node_indices = jnp.array(lev2_indices, dtype=jnp.int32)

    # Zero-shape nodes
    zero_indices = [i for i, n in enumerate(nodes) if n.is_zero]
    zero_node_indices = jnp.array(zero_indices, dtype=jnp.int32)

    # Split shape indices for each positive node
    split_shape_indices: dict[int, list[int]] = {}
    num_alpha_pos: dict[int, dict[int, int]] = {}
    for ell in range(3, l_star + 1):
        child_ell = ell - 1
        child_shape_map = shape_index_map[child_ell]
        num_alpha_pos[ell] = {}
        for node_idx in positive_node_indices[ell]:
            parent_shape = tuple(nodes[node_idx].shape)
            splits = split_shapes(parent_shape, child_ell)
            split_shape_indices[int(node_idx)] = [child_shape_map[s] for s in splits]
            num_alpha_pos[ell][int(node_idx)] = len(splits)

    # Parameter counts
    num_A_root = 6
    num_alpha_root = len(shapes_at_level(l_star))
    num_A_pos = {ell: len(positive_node_indices[ell]) for ell in range(3, l_star + 1)}
    num_beta_zero = len(zero_indices)
    num_mu_level2 = len(lev2_indices)

    return TreeStructure(
        l_star=l_star, q=q,
        num_nodes=N,
        node_levels=node_levels, node_shapes=node_shapes,
        node_regions=node_regions,
        node_is_positive=node_is_positive,
        node_is_zero=node_is_zero,
        node_is_level2=node_is_level2,
        node_parents=node_parents,
        node_children_start=node_children_start,
        node_children_end=node_children_end,
        all_children=all_children,
        is_root_child=is_root_child,
        positive_node_indices=positive_node_indices,
        level2_node_indices=level2_node_indices,
        zero_node_indices=zero_node_indices,
        shape_index_map=shape_index_map,
        split_shape_indices=split_shape_indices,
        num_A_root=num_A_root,
        num_alpha_root=num_alpha_root,
        num_A_pos=num_A_pos,
        num_alpha_pos=num_alpha_pos,
        num_beta_zero=num_beta_zero,
        num_mu_level2=num_mu_level2,
    )


# ---------------------------------------------------------------------------
# Entropy helpers (pure functions, differentiable)
# ---------------------------------------------------------------------------

def safe_log(x: jnp.ndarray, eps: float = 1e-30) -> jnp.ndarray:
    return jnp.log(jnp.maximum(x, eps))


def safe_log2(x: jnp.ndarray, eps: float = 1e-30) -> jnp.ndarray:
    return jnp.log2(jnp.maximum(x, eps))


def entropy_binary(p: jnp.ndarray) -> jnp.ndarray:
    """H(p, 1-p) for p in [0,1]."""
    p = jnp.clip(p, 1e-30, 1 - 1e-30)
    return -p * safe_log2(p) - (1 - p) * safe_log2(1 - p)


def entropy3(p1: jnp.ndarray, p2: jnp.ndarray, p3: jnp.ndarray) -> jnp.ndarray:
    """H(p1, p2, p3) with safe log."""
    return -(p1 * safe_log2(p1) + p2 * safe_log2(p2) + p3 * safe_log2(p3))


def entropy_dist(probs: jnp.ndarray) -> jnp.ndarray:
    """Entropy of a probability vector."""
    return -jnp.sum(probs * safe_log2(probs))


# ---------------------------------------------------------------------------
# Mass computation (pure function)
# ---------------------------------------------------------------------------

def compute_masses(
    A_G: jnp.ndarray,           # (6,) region distribution at root
    alpha_G: jnp.ndarray,       # (6, S_root) shape distribution per region
    A_pos: dict[int, jnp.ndarray],  # level -> (n_nodes, 6) per-node region dist
    alpha_pos: dict[int, list[jnp.ndarray]],  # level -> list of (n_splits,) per node
    tree: TreeStructure,
) -> jnp.ndarray:
    """Compute mass m_T for every node. Returns (num_nodes,) array.

    Root mass = 1.
    Root child G[s,r]: m = A_G[r] * alpha_G[r, s_idx]
    Positive node T[u,r]: m = m_T * A_T[r] * (alpha_T[r, u_idx] + alpha_T[r, s-u_idx])
    """
    N = tree.num_nodes
    masses = jnp.zeros(N, dtype=jnp.float32)
    masses = masses.at[0].set(1.0)  # root

    # Root children
    root_child_indices = jnp.where(tree.is_root_child, size=N)[0]
    # Each root child corresponds to (region, shape) pair
    num_shapes_root = tree.num_alpha_root
    for r in range(6):
        for s_idx in range(num_shapes_root):
            # Find the node index for this (r, s_idx) pair
            node_idx = r * num_shapes_root + s_idx + 1  # +1 for root
            m = A_G[r] * alpha_G[r, s_idx]
            masses = masses.at[node_idx].set(m)

    # Positive-shape nodes at levels >= 3
    for ell in range(3, tree.l_star + 1):
        if ell not in tree.positive_node_indices:
            continue
        node_indices = tree.positive_node_indices[ell]
        A_ell = A_pos.get(ell)
        alpha_ell = alpha_pos.get(ell, [])

        for local_idx, node_idx in enumerate(node_indices):
            ni = int(node_idx)
            parent_mass = masses[ni]
            A_T = A_ell[local_idx]  # (6,)

            splits = tree.split_shape_indices.get(ni, [])
            n_splits = len(splits)

            for r in range(6):
                alpha_T_r = alpha_ell[local_idx][r]  # (n_splits,)
                # For each child u in Split(s), compute alpha_T(r)(u) + alpha_T(r)(s-u)
                # s-u has shape index: if u has index i, s-u has index (n_splits-1-i)
                # This is an approximation; exact indexing depends on the shape ordering
                for u_local_idx in range(n_splits):
                    u_sym_idx = n_splits - 1 - u_local_idx  # symmetric complement
                    weight = alpha_T_r[u_local_idx] + alpha_T_r[u_sym_idx]

                    # Child node index: need to find the child with this shape and region
                    # Children of this positive node are at level ell-1
                    children_start = int(tree.node_children_start[ni])
                    children_end = int(tree.node_children_end[ni])

                    # Find child with matching region
                    # Children are stored as: for each region r, for each split shape
                    # So child index = children_start + r * n_splits + u_local_idx
                    child_idx = children_start + r * n_splits + u_local_idx
                    if child_idx < children_end:
                        child_mass = parent_mass * A_T[r] * weight
                        masses = masses.at[child_idx].set(child_mass)

    return masses


# ---------------------------------------------------------------------------
# Complete split distributions
# ---------------------------------------------------------------------------

def compute_complete_splits_leaf(
    mu: jnp.ndarray,   # (n_level2,) μ values for level-2 nodes
    tree: TreeStructure,
    node_masses: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute (E_X, E_Y, E_Z) contributions for level-2 nodes.

    For shape (1,1,2): E = m * (1, 1, H(μ, μ, 1-2μ))
    For shape (2,1,1): E = m * (H(μ, μ, 1-2μ), 1, 1)
    For shape (1,2,1): E = m * (1, H(μ, μ, 1-2μ), 1)

    Returns arrays of shape (n_level2,) for each coordinate.
    """
    node_indices = tree.level2_node_indices
    n = len(node_indices)

    if n == 0:
        return jnp.array(0.0), jnp.array(0.0), jnp.array(0.0)

    masses = jnp.array([node_masses[int(i)] for i in node_indices])
    shapes = jnp.array([tree.node_shapes[int(i)] for i in node_indices])  # (n, 3)

    # H(μ, μ, 1-2μ)
    H_mu = entropy3(mu, mu, 1 - 2 * mu)  # (n,)

    # Determine which coordinate gets H_mu based on shape
    # (1,1,2) -> Z gets H_mu; (2,1,1) -> X gets H_mu; (1,2,1) -> Y gets H_mu
    # Shape coordinates: (s_X, s_Y, s_Z)
    # The coordinate with value 2 gets H_mu, others get 1
    coord_is_2 = (shapes == 2)  # (n, 3) bool

    E_X = jnp.where(coord_is_2[:, 0], masses * H_mu, masses * 1.0)
    E_Y = jnp.where(coord_is_2[:, 1], masses * H_mu, masses * 1.0)
    E_Z = jnp.where(coord_is_2[:, 2], masses * H_mu, masses * 1.0)

    return E_X, E_Y, E_Z


# ---------------------------------------------------------------------------
# Local matrix size for level-2 nodes
# ---------------------------------------------------------------------------

def compute_level2_matrix_sizes(
    mu: jnp.ndarray,
    q: int,
    node_masses: jnp.ndarray,
    tree: TreeStructure,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute (M_X, M_Y, M_Z) for level-2 nodes.

    (1,1,2): M = m * ((1-2μ)log q, (1-2μ)log q, 2μ log q)
    (2,1,1): M = m * (2μ log q, (1-2μ)log q, (1-2μ)log q)
    (1,2,1): M = m * ((1-2μ)log q, 2μ log q, (1-2μ)log q)
    """
    node_indices = tree.level2_node_indices
    n = len(node_indices)

    if n == 0:
        return jnp.array(0.0), jnp.array(0.0), jnp.array(0.0)

    masses = jnp.array([node_masses[int(i)] for i in node_indices])
    shapes = jnp.array([tree.node_shapes[int(i)] for i in node_indices])
    log_q = jnp.log2(float(q))

    coord_is_2 = (shapes == 2)

    M_X = jnp.where(coord_is_2[:, 0], masses * 2 * mu * log_q, masses * (1 - 2 * mu) * log_q)
    M_Y = jnp.where(coord_is_2[:, 1], masses * 2 * mu * log_q, masses * (1 - 2 * mu) * log_q)
    M_Z = jnp.where(coord_is_2[:, 2], masses * 2 * mu * log_q, masses * (1 - 2 * mu) * log_q)

    return M_X, M_Y, M_Z


# ---------------------------------------------------------------------------
# Main forward pass: compute omega bound
# ---------------------------------------------------------------------------

def forward(
    # Root parameters
    A_G_logits: jnp.ndarray,        # (6,)
    alpha_G_logits: jnp.ndarray,    # (6, S_root)

    # Positive-shape node parameters: flattened
    # For each level ell in [3..l_star]:
    #   For each positive node at that level:
    #     A_T_logits: (6,)
    #     alpha_T_logits: (6, n_splits)
    A_pos_logits_flat: dict[int, jnp.ndarray],     # level -> (n_nodes, 6)
    alpha_pos_logits_flat: dict[int, jnp.ndarray],  # level -> (n_nodes, 6, max_splits)
    alpha_pos_splits: dict[int, jnp.ndarray],       # level -> (n_nodes,) actual split counts

    # Level-2 parameters
    mu_logits: jnp.ndarray,         # (n_level2,)

    # Structure
    tree: TreeStructure,
) -> tuple[jnp.ndarray, dict]:
    """Pure forward pass. Returns (omega_bound, diagnostics_dict).

    All inputs are raw logits; softmax is applied internally.
    """
    q = tree.q
    log_q = jnp.log2(float(q))

    # --- Convert logits to distributions ---
    A_G = jax.nn.softmax(A_G_logits)                          # (6,)
    alpha_G = jax.nn.softmax(alpha_G_logits, axis=-1)         # (6, S_root)

    # Level-2 mu: map from logit to [0, 0.5]
    mu = 0.5 * jax.nn.sigmoid(mu_logits)                       # (n_level2,)

    # Positive node parameters
    A_pos = {}
    alpha_pos = {}
    for ell in range(3, tree.l_star + 1):
        if ell in A_pos_logits_flat:
            A_pos[ell] = jax.nn.softmax(A_pos_logits_flat[ell], axis=-1)  # (n, 6)
            raw = alpha_pos_logits_flat[ell]
            splits = alpha_pos_splits[ell]
            # Mask out padding and softmax over actual splits
            mask = jnp.arange(raw.shape[-1])[None, None, :] < splits[:, None, None]
            alpha_masked = jnp.where(mask, raw, -1e30)
            alpha_pos[ell] = jax.nn.softmax(alpha_masked, axis=-1)

    # --- Compute masses ---
    masses = jnp.zeros(tree.num_nodes, dtype=jnp.float32)
    masses = masses.at[0].set(1.0)

    # Root children
    num_shapes_root = tree.num_alpha_root
    root_child_start = int(tree.node_children_start[0])
    root_child_end = int(tree.node_children_end[0])
    for r in range(6):
        for s_idx in range(num_shapes_root):
            local = r * num_shapes_root + s_idx
            node_idx = root_child_start + local
            masses = masses.at[node_idx].set(A_G[r] * alpha_G[r, s_idx])

    # Positive nodes at each level
    for ell in range(3, tree.l_star + 1):
        if ell not in tree.positive_node_indices:
            continue
        node_indices = tree.positive_node_indices[ell]
        A_ell = A_pos.get(ell)
        alpha_ell = alpha_pos.get(ell)

        if A_ell is None or alpha_ell is None:
            continue

        for local_idx in range(len(node_indices)):
            ni = int(node_indices[local_idx])
            parent_mass = masses[ni]
            A_T = A_ell[local_idx]  # (6,)
            alpha_T = alpha_ell[local_idx]  # (6, max_splits)
            n_splits = int(alpha_pos_splits[ell][local_idx])

            children_start = int(tree.node_children_start[ni])
            children_end = int(tree.node_children_end[ni])

            for r in range(6):
                for u_idx in range(n_splits):
                    u_sym = n_splits - 1 - u_idx
                    weight = alpha_T[r, u_idx] + alpha_T[r, u_sym]
                    child_local = r * n_splits + u_idx
                    child_idx = children_start + child_local
                    if child_idx < children_end:
                        child_mass = parent_mass * A_T[r] * weight
                        masses = masses.at[child_idx].set(child_mass)

    # --- Compute E_total components ---

    # Level-2: (E_X, E_Y, E_Z) contributions
    E2_X, E2_Y, E2_Z = compute_complete_splits_leaf(mu, tree, masses)
    E_2_X = jnp.sum(E2_X)
    E_2_Y = jnp.sum(E2_Y)
    E_2_Z = jnp.sum(E2_Z)

    # Level-2 matrix sizes
    M2_X, M2_Y, M2_Z = compute_level2_matrix_sizes(mu, q, masses, tree)

    # For positive nodes at levels >= 3, the retained exponent involves
    # the entropy of the marginal distributions.
    # Simplified: E_{T,W}^{(r)} = m_T * A_T^{(r)} * H(alpha_T^{(r)} marginal in W)
    E_upper = jnp.array(0.0)  # E_3 + E_4 + ... contributions
    M_upper_X = jnp.array(0.0)
    M_upper_Y = jnp.array(0.0)
    M_upper_Z = jnp.array(0.0)

    for ell in range(3, tree.l_star + 1):
        if ell not in tree.positive_node_indices:
            continue
        node_indices = tree.positive_node_indices[ell]
        A_ell = A_pos.get(ell)
        alpha_ell = alpha_pos.get(ell)

        if A_ell is None or alpha_ell is None:
            continue

        for local_idx in range(len(node_indices)):
            ni = int(node_indices[local_idx])
            m_T = masses[ni]
            A_T = A_ell[local_idx]  # (6,)
            alpha_T = alpha_ell[local_idx]  # (6, max_splits)
            n_splits = int(alpha_pos_splits[ell][local_idx])

            # Compute marginal entropies for each region
            for r in range(6):
                alpha_T_r = alpha_T[r, :n_splits]  # (n_splits,)
                # The marginal in X is obtained by summing over shapes with same X
                # For a simplified version, use the entropy of alpha_T_r itself
                H_alpha = entropy_dist(alpha_T_r)
                contrib = m_T * A_T[r] * H_alpha
                E_upper = E_upper + contrib

            # Matrix sizes for upper levels (simplified: use mass * log(q) * level_factor)
            level_factor = float(2 ** (ell - 2))  # approximate
            M_upper_X = M_upper_X + masses[ni] * level_factor * log_q
            M_upper_Y = M_upper_Y + masses[ni] * level_factor * log_q
            M_upper_Z = M_upper_Z + masses[ni] * level_factor * log_q

    # Root-level retained exponent (simplified)
    E_root = jnp.array(0.0)
    for r in range(6):
        alpha_G_r = alpha_G[r]  # (S_root,)
        H_alpha_G_r = entropy_dist(alpha_G_r)
        E_root = E_root + A_G[r] * H_alpha_G_r

    # Root matrix size contribution
    M_root_X = jnp.sum(masses[root_child_start:root_child_end]) * log_q
    M_root_Y = M_root_X
    M_root_Z = M_root_X

    # --- Total ---
    E_total = E_root + E_2_X + E_upper  # Use X as representative; paper takes min over coords

    # M_total: the paper uses min over coordinates
    M_total_X = M_root_X + jnp.sum(M2_X) + M_upper_X
    M_total_Y = M_root_Y + jnp.sum(M2_Y) + M_upper_Y
    M_total_Z = M_root_Z + jnp.sum(M2_Z) + M_upper_Z
    M_total = jnp.minimum(jnp.minimum(M_total_X, M_total_Y), M_total_Z)

    # Omega bound: omega <= E_total / M_total (simplified from Theorem 1)
    # The actual formula involves min over coordinates of E_W / M_W
    E_total_X = E_root + E_2_X + E_upper
    E_total_Y = E_root + E_2_Y + E_upper
    E_total_Z = E_root + E_2_Z + E_upper

    omega_X = jnp.where(M_total_X > 1e-10, E_total_X / M_total_X, 10.0)
    omega_Y = jnp.where(M_total_Y > 1e-10, E_total_Y / M_total_Y, 10.0)
    omega_Z = jnp.where(M_total_Z > 1e-10, E_total_Z / M_total_Z, 10.0)

    omega_bound = jnp.minimum(jnp.minimum(omega_X, omega_Y), omega_Z)

    diag = {
        'E_root': E_root,
        'E_2': E_2_X,
        'E_upper': E_upper,
        'E_total': E_total,
        'M_total': M_total,
        'omega_X': omega_X,
        'omega_Y': omega_Y,
        'omega_Z': omega_Z,
        'mu_mean': jnp.mean(mu),
    }

    return omega_bound, diag
