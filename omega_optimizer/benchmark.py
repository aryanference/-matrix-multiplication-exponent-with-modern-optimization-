"""Comprehensive benchmarking suite for the matrix multiplication exponent optimizer.

Runs optimization at multiple settings, collects metrics, produces
publication-ready result tables, and generates convergence plots.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp

from omega_optimizer.optimizer import OptConfig, OptResult, optimize, loss_fn
from omega_optimizer.core import build_tree


# ---------------------------------------------------------------------------
# Known bounds for comparison
# ---------------------------------------------------------------------------

KNOWN_BOUNDS = {
    "Strassen (1969)":            2.8074,
    "Pan (1978)":                 2.7799,
    "Schonhage (1981)":           2.5155,
    "Coppersmith-Winograd (1990)": 2.3756,
    "Williams (2012)":            2.372864,
    "Le Gall (2014)":             2.372859,
    "Alman & Williams (2024)":    2.371866,
    "Williams et al. (2024)":     2.371552,
    "Duan et al. (2023)":         2.371339,
    "This paper (2026)":          2.371177,
}


# ---------------------------------------------------------------------------
# Single benchmark run
# ---------------------------------------------------------------------------

def run_single(
    l_star: int,
    q: int = 5,
    num_steps: int = 500,
    lr: float = 1e-3,
    seed: int = 42,
    verbose: bool = True,
) -> OptResult:
    """Run a single optimization and return results."""
    config = OptConfig(
        l_star=l_star, q=q,
        num_steps=num_steps, lr=lr,
        seed=seed,
        log_every=num_steps // 5 if verbose else num_steps + 1,
    )
    return optimize(config)


# ---------------------------------------------------------------------------
# Multi-seed benchmark
# ---------------------------------------------------------------------------

def benchmark_seeds(
    l_star: int,
    q: int = 5,
    num_steps: int = 500,
    lr: float = 1e-3,
    num_seeds: int = 5,
) -> dict:
    """Run optimization with multiple seeds and aggregate results."""
    omegas = []
    runtimes = []
    all_histories = []

    for seed in range(num_seeds):
        print(f"\n--- l_star={l_star}, seed={seed} ---")
        result = run_single(l_star, q, num_steps, lr, seed, verbose=False)
        omegas.append(result.best_omega)
        runtimes.append(result.runtime_sec)
        all_histories.append(result.history)

    omegas_arr = jnp.array(omegas)
    return {
        'l_star': l_star,
        'q': q,
        'num_steps': num_steps,
        'num_seeds': num_seeds,
        'lr': lr,
        'mean_omega': float(jnp.mean(omegas_arr)),
        'std_omega': float(jnp.std(omegas_arr)),
        'min_omega': float(jnp.min(omegas_arr)),
        'max_omega': float(jnp.max(omegas_arr)),
        'median_omega': float(jnp.median(omegas_arr)),
        'mean_runtime': float(jnp.mean(jnp.array(runtimes))),
        'std_runtime': float(jnp.std(jnp.array(runtimes))),
        'omegas': [float(x) for x in omegas],
        'all_histories': all_histories,
    }


# ---------------------------------------------------------------------------
# Learning rate sweep
# ---------------------------------------------------------------------------

def lr_sweep(
    l_star: int = 2,
    q: int = 5,
    num_steps: int = 300,
    lrs: list[float] | None = None,
    seed: int = 0,
) -> list[dict]:
    """Test multiple learning rates to find the best."""
    if lrs is None:
        lrs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]

    results = []
    for lr in lrs:
        print(f"\n  LR = {lr}")
        config = OptConfig(l_star=l_star, q=q, num_steps=num_steps, lr=lr, seed=seed)
        r = optimize(config)
        results.append({'lr': lr, 'best_omega': r.best_omega, 'history': r.history})
        print(f"  -> omega <= {r.best_omega:.6f}")

    return results


# ---------------------------------------------------------------------------
# Full benchmark sweep
# ---------------------------------------------------------------------------

def run_full_benchmark(
    l_star_values: list[int] | None = None,
    num_steps: int = 200,
    lrs: list[float] | None = None,
    num_seeds: int = 3,
    q: int = 5,
) -> dict:
    """Run the full benchmark sweep across l_star values, learning rates, and seeds.

    Returns a dict with:
      - per_config: list of dicts with results per (l_star, lr) pair
      - summary: aggregated best results
    """
    if l_star_values is None:
        l_star_values = [2]
    if lrs is None:
        lrs = [1e-3, 3e-3, 1e-2]

    per_config = []

    for l_star in l_star_values:
        for lr in lrs:
            print(f"\n{'='*60}")
            print(f"Benchmark: l_star={l_star}, lr={lr}, steps={num_steps}, seeds={num_seeds}")
            print(f"{'='*60}")

            r = benchmark_seeds(l_star, q, num_steps, lr, num_seeds=num_seeds)
            per_config.append(r)

            print(f"\n  Results: omega <= {r['min_omega']:.6f} "
                  f"(mean={r['mean_omega']:.6f} +/- {r['std_omega']:.6f})")
            print(f"  Runtime: {r['mean_runtime']:.1f}s +/- {r['std_runtime']:.1f}s")

    # Find overall best
    best = min(per_config, key=lambda r: r['min_omega'])

    summary = {
        'best_omega': best['min_omega'],
        'best_l_star': best['l_star'],
        'best_lr': best['lr'],
        'best_seed_omegas': best['omegas'],
        'known_bounds': KNOWN_BOUNDS,
    }

    return {'per_config': per_config, 'summary': summary}


# ---------------------------------------------------------------------------
# Convergence analysis
# ---------------------------------------------------------------------------

def convergence_test(
    l_star: int = 2,
    q: int = 5,
    max_steps: int = 1000,
    lr: float = 1e-3,
    seed: int = 0,
) -> dict:
    """Run a long optimization to study convergence behavior."""
    config = OptConfig(
        l_star=l_star, q=q,
        num_steps=max_steps, lr=lr, seed=seed,
        log_every=max_steps // 10,
    )
    result = optimize(config)

    history = result.history
    best_step = min(range(len(history)), key=lambda i: history[i])

    # Convergence rate: avg improvement per step in last quarter
    last_quarter = history[3 * len(history) // 4:]
    if len(last_quarter) > 1:
        rate = (last_quarter[0] - last_quarter[-1]) / len(last_quarter)
    else:
        rate = 0.0

    return {
        'best_omega': result.best_omega,
        'best_step': best_step,
        'final_omega': result.history[-1],
        'convergence_rate': rate,
        'history': history,
        'runtime': result.runtime_sec,
        'num_params': result.num_params,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_convergence(
    results: dict,
    output_dir: str = "results",
    title: str = "Convergence Analysis",
):
    """Plot convergence curves from benchmark results.

    Args:
        results: dict from run_full_benchmark() with 'per_config' key,
                 or a single list of (label, history) tuples.
        output_dir: directory to save plots
        title: plot title prefix
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: Convergence by (l_star, lr) ---
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(jnp.linspace(0.1, 0.9, 20))

    if isinstance(results, dict) and 'per_config' in results:
        configs = results['per_config']
        for idx, cfg in enumerate(configs):
            l_star = cfg['l_star']
            lr = cfg['lr']
            histories = cfg.get('all_histories', [])
            if not histories:
                continue

            # Compute mean and std across seeds
            min_len = min(len(h) for h in histories)
            trimmed = [h[:min_len] for h in histories]
            arr = jnp.array(trimmed)
            mean_h = jnp.mean(arr, axis=0)
            std_h = jnp.std(arr, axis=0)

            steps = jnp.arange(min_len)
            color = colors[idx % len(colors)]
            label = f"l*={l_star}, lr={lr:.0e}"
            ax.plot(steps, mean_h, label=label, color=color, linewidth=1.5)
            ax.fill_between(
                steps,
                mean_h - std_h,
                mean_h + std_h,
                alpha=0.15,
                color=color,
            )
    elif isinstance(results, list):
        for idx, (label, history) in enumerate(results):
            steps = jnp.arange(len(history))
            color = colors[idx % len(colors)]
            ax.plot(steps, history, label=label, color=color, linewidth=1.5)

    ax.set_xlabel("Optimization Step", fontsize=12)
    ax.set_ylabel("Omega Bound", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)

    # Add known bounds as horizontal lines
    bounds_to_show = {
        "Coppersmith-Winograd": 2.3756,
        "Duan et al. (2023)": 2.371339,
        "This paper (2026)": 2.371177,
    }
    for name, val in bounds_to_show.items():
        ax.axhline(y=val, linestyle="--", alpha=0.5, linewidth=0.8)
        ax.text(ax.get_xlim()[1] * 0.01, val + 0.002, name, fontsize=7, alpha=0.7)

    plt.tight_layout()
    fig_path = out / "convergence.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fig_path}")

    # --- Figure 2: LR comparison (single l_star) ---
    lr_results = {}
    if isinstance(results, dict) and 'per_config' in results:
        for cfg in results['per_config']:
            lr = cfg['lr']
            histories = cfg.get('all_histories', [])
            if histories:
                min_len = min(len(h) for h in histories)
                trimmed = [h[:min_len] for h in histories]
                arr = jnp.array(trimmed)
                lr_results[lr] = {
                    'mean': jnp.mean(arr, axis=0),
                    'std': jnp.std(arr, axis=0),
                }

    if lr_results:
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        for idx, (lr, data) in enumerate(sorted(lr_results.items())):
            steps = jnp.arange(len(data['mean']))
            color = colors[idx * len(colors) // max(len(lr_results), 1)]
            ax2.plot(steps, data['mean'], label=f"lr={lr:.0e}", color=color, linewidth=1.5)
            ax2.fill_between(
                steps,
                data['mean'] - data['std'],
                data['mean'] + data['std'],
                alpha=0.15,
                color=color,
            )

        ax2.set_xlabel("Optimization Step", fontsize=12)
        ax2.set_ylabel("Omega Bound", fontsize=12)
        ax2.set_title(f"{title} - Learning Rate Comparison", fontsize=14)
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        fig2_path = out / "lr_comparison.png"
        plt.savefig(fig2_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {fig2_path}")

    # --- Figure 3: Bar chart of best omega vs known bounds ---
    fig3, ax3 = plt.subplots(figsize=(12, 5))

    # Collect best omegas
    bar_names = []
    bar_vals = []
    bar_colors = []

    if isinstance(results, dict) and 'summary' in results:
        bar_names.append(f"This work (l*={results['summary']['best_l_star']})")
        bar_vals.append(results['summary']['best_omega'])
        bar_colors.append("#e74c3c")  # red for our result

    for name, val in KNOWN_BOUNDS.items():
        bar_names.append(name)
        bar_vals.append(val)
        bar_colors.append("#3498db")  # blue for known

    y_pos = jnp.arange(len(bar_names))
    ax3.barh(y_pos, bar_vals, color=bar_colors, edgecolor="white", height=0.6)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(bar_names, fontsize=9)
    ax3.set_xlabel("Omega Bound", fontsize=12)
    ax3.set_title("Comparison with Known Bounds", fontsize=14)
    ax3.grid(True, axis="x", alpha=0.3)

    # Set x-axis limits to zoom into the relevant range
    if bar_vals:
        vmin = min(bar_vals) * 0.999
        vmax = max(bar_vals) * 1.001
        ax3.set_xlim(vmin, vmax)

    plt.tight_layout()
    fig3_path = out / "bounds_comparison.png"
    plt.savefig(fig3_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fig3_path}")


# ---------------------------------------------------------------------------
# Results formatting
# ---------------------------------------------------------------------------

def print_results_table(results: list[dict]):
    """Print a formatted results table."""
    print(f"\n{'='*90}")
    print("BENCHMARK RESULTS")
    print(f"{'='*90}")
    print(f"{'l_star':<8} {'lr':<10} {'steps':<8} {'Best omega':<12} {'Mean omega':<12} "
          f"{'Std omega':<12} {'Time (s)':<12}")
    print(f"{'-'*90}")

    for r in results:
        print(f"{r['l_star']:<8} {r.get('lr', 0):<10.0e} {r.get('num_steps', '?'):<8} "
              f"{r['min_omega']:<12.6f} {r['mean_omega']:<12.6f} "
              f"{r['std_omega']:<12.6f} {r['mean_runtime']:<12.1f}")

    print(f"{'-'*90}")

    # Comparison
    print(f"\nComparison with known bounds:")
    best = min(r['min_omega'] for r in results)
    for name, bound in KNOWN_BOUNDS.items():
        marker = " <-- NEW BEST" if best < bound else ""
        print(f"  {name:<35} {bound:.6f}{marker}")


def save_results(results: dict, output_dir: str = "results"):
    """Save all results to JSON and generate plots."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Save JSON
    clean = {}
    if 'per_config' in results:
        clean_configs = []
        for r in results['per_config']:
            c = {k: v for k, v in r.items() if k != 'all_histories'}
            c['history_length'] = len(r.get('all_histories', [[]])[0])
            c['num_seeds'] = len(r.get('all_histories', []))
            clean_configs.append(c)
        clean['per_config'] = clean_configs
    if 'summary' in results:
        clean['summary'] = results['summary']

    json_path = out / "benchmark_results.json"
    with open(json_path, 'w') as f:
        json.dump(clean, f, indent=2)
    print(f"  Saved: {json_path}")

    # Generate plots
    plot_convergence(results, output_dir)
