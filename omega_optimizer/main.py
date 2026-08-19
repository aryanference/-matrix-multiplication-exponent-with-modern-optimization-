"""Entry point for the omega optimizer.

Usage:
    python -m omega_optimizer.main --mode single  --l-star 2 --steps 200
    python -m omega_optimizer.main --mode sweep    --steps 200 --seeds 3
    python -m omega_optimizer.main --mode converge --steps 1000
    python -m omega_optimizer.main --mode plot     --steps 200
"""

from __future__ import annotations

import argparse
import sys

from omega_optimizer.benchmark import (
    run_single,
    run_full_benchmark,
    convergence_test,
    lr_sweep,
    print_results_table,
    save_results,
    plot_convergence,
    KNOWN_BOUNDS,
)


def main():
    parser = argparse.ArgumentParser(
        description="Matrix multiplication exponent optimizer"
    )
    parser.add_argument(
        "--mode",
        choices=["single", "sweep", "converge", "lr-sweep", "plot", "full"],
        default="full",
        help="Run mode",
    )
    parser.add_argument("--l-star", type=int, default=2, help="Tree depth parameter")
    parser.add_argument("--q", type=int, default=5, help="Base q parameter")
    parser.add_argument("--steps", type=int, default=200, help="Number of optimization steps")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--seeds", type=int, default=3, help="Number of seeds for sweep")
    parser.add_argument("--output", type=str, default="results", help="Output directory")
    args = parser.parse_args()

    print("=" * 70)
    print("Matrix Multiplication Exponent Optimizer")
    print("=" * 70)
    print(f"Mode: {args.mode}")
    print(f"Config: l_star={args.l_star}, q={args.q}, steps={args.steps}, lr={args.lr}")
    print()

    if args.mode == "single":
        result = run_single(
            l_star=args.l_star, q=args.q,
            num_steps=args.steps, lr=args.lr, seed=args.seed,
        )
        print(f"\nBest omega <= {result.best_omega:.6f}")

    elif args.mode == "sweep":
        results = run_full_benchmark(
            l_star_values=[args.l_star],
            num_steps=args.steps,
            num_seeds=args.seeds,
            q=args.q,
        )
        print_results_table(results['per_config'])
        save_results(results, args.output)
        plot_convergence(results, args.output)

    elif args.mode == "converge":
        result = convergence_test(
            l_star=args.l_star, q=args.q,
            max_steps=args.steps, lr=args.lr, seed=args.seed,
        )
        print(f"\nConvergence results:")
        print(f"  Best omega <= {result['best_omega']:.6f} at step {result['best_step']}")
        print(f"  Final omega: {result['final_omega']:.6f}")
        print(f"  Convergence rate: {result['convergence_rate']:.8f} per step")
        print(f"  Runtime: {result['runtime']:.1f}s")
        print(f"  Parameters: {result['num_params']}")

    elif args.mode == "lr-sweep":
        lrs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
        results = lr_sweep(
            l_star=args.l_star, q=args.q,
            num_steps=args.steps, lrs=lrs, seed=args.seed,
        )
        # Plot LR sweep
        plot_convergence(
            {'per_config': [{'l_star': args.l_star, 'lr': r['lr'],
                             'all_histories': [r['history']]}
                            for r in results]},
            args.output,
            title=f"LR Sweep (l*={args.l_star})",
        )

    elif args.mode == "plot":
        # Run sweep and plot
        results = run_full_benchmark(
            l_star_values=[args.l_star],
            num_steps=args.steps,
            num_seeds=args.seeds,
            q=args.q,
        )
        save_results(results, args.output)

    elif args.mode == "full":
        # Full benchmark: l_star=2 with multiple LRs and seeds
        results = run_full_benchmark(
            l_star_values=[2],
            num_steps=args.steps,
            lrs=[1e-3, 3e-3, 1e-2],
            num_seeds=args.seeds,
            q=args.q,
        )
        print_results_table(results['per_config'])
        save_results(results, args.output)

        # Also run convergence test
        print("\n" + "=" * 70)
        print("Convergence Test (l_star=2, 1000 steps)")
        print("=" * 70)
        conv = convergence_test(l_star=2, q=args.q, max_steps=1000, lr=3e-3, seed=42)
        print(f"  Best omega <= {conv['best_omega']:.6f} at step {conv['best_step']}")

        # Print comparison
        print("\n" + "=" * 70)
        print("Known Bounds Comparison")
        print("=" * 70)
        best = results['summary']['best_omega']
        for name, bound in KNOWN_BOUNDS.items():
            marker = " <-- IMPROVED" if best < bound else ""
            print(f"  {name:<40} {bound:.6f}{marker}")
        print(f"\n  Our best: {best:.6f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
