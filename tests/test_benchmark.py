"""Tests for benchmark module."""

import pytest

from omega_optimizer.benchmark import (
    run_single, lr_sweep, run_full_benchmark,
    convergence_test, print_results_table,
)


class TestRunSingle:
    """Test single benchmark run."""

    def test_single_run(self):
        result = run_single(l_star=2, num_steps=5, seed=0, verbose=False)
        assert result.best_omega > 0
        assert result.runtime_sec > 0

    def test_single_run_with_config(self):
        result = run_single(l_star=2, q=5, num_steps=5, lr=1e-3, seed=42, verbose=False)
        assert result.best_omega > 0


class TestLRSweep:
    """Test learning rate sweep."""

    def test_lr_sweep(self):
        results = lr_sweep(l_star=2, num_steps=5, lrs=[1e-3, 1e-2], seed=0)
        assert len(results) == 2
        for r in results:
            assert 'lr' in r
            assert 'best_omega' in r
            assert 'history' in r


class TestFullBenchmark:
    """Test full benchmark sweep."""

    def test_full_benchmark(self):
        results = run_full_benchmark(
            l_star_values=[2],
            num_steps=5,
            lrs=[1e-3],
            num_seeds=1,
        )
        assert 'per_config' in results
        assert 'summary' in results
        assert results['summary']['best_omega'] > 0
        assert len(results['per_config']) == 1


class TestConvergence:
    """Test convergence analysis."""

    def test_convergence(self):
        result = convergence_test(l_star=2, max_steps=10, lr=1e-2, seed=0)
        assert result['best_omega'] > 0
        assert result['runtime'] > 0
        assert len(result['history']) == 10


class TestPlotting:
    """Test that plotting doesn't crash."""

    def test_plot_convergence(self, tmp_path):
        from omega_optimizer.benchmark import plot_convergence
        results = run_full_benchmark(
            l_star_values=[2],
            num_steps=5,
            lrs=[1e-3],
            num_seeds=1,
        )
        plot_convergence(results, str(tmp_path))
        # Check that files were created
        assert (tmp_path / "convergence.png").exists()
        assert (tmp_path / "lr_comparison.png").exists()
        assert (tmp_path / "bounds_comparison.png").exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
