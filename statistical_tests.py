"""
  1. Paired bootstrap CI on per-sample Δ = size_baseline - size_ours
  2. Wilcoxon signed-rank test (non-parametric paired test)
  3. Cohen's d effect size
  4. Win rate (fraction of samples where ours is smaller)
  5. Multi-seed aggregation with proper error bars
  6. Holm-Bonferroni correction for multiple comparisons

Usage:
    from statistical_tests import PairedMethodComparator, MultiSeedAggregator

    # Single-seed, per-sample comparison
    comp = PairedMethodComparator(
        sizes_a=result_baseline.set_sizes,   # (n_test,)
        sizes_b=result_umtta.set_sizes,      # (n_test,)
        name_a='tta_learned',
        name_b='umtta',
    )
    report = comp.full_report()

    # Multi-seed aggregation
    agg = MultiSeedAggregator()
    for seed in range(10):
        agg.add_seed(seed, sizes_a=..., sizes_b=..., coverage_a=..., coverage_b=...)
    multi_report = agg.report()
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any


@dataclass
class BootstrapResult:
    """Output of paired bootstrap test on per-sample deltas."""
    mean_delta: float               # mean(sizes_a - sizes_b), positive = b is better
    ci_lower: float                 # 2.5th percentile of bootstrap distribution
    ci_upper: float                 # 97.5th percentile
    p_value: float                  # one-sided: P(bootstrap_mean ≤ 0)
    p_value_two_sided: float        # two-sided: 2 * min(p_one, 1-p_one)
    significant: bool               # True if CI does not contain 0
    n_bootstrap: int
    n_samples: int                  # number of per-sample pairs
    bootstrap_means: np.ndarray     # (n_bootstrap,) — full distribution for plotting


@dataclass
class WilcoxonResult:
    """Output of Wilcoxon signed-rank test."""
    statistic: float
    p_value: float                  # two-sided
    significant: bool               # at α = 0.05
    n_nonzero: int                  # pairs with non-zero difference
    direction: str                  # 'a_larger', 'b_larger', or 'no_difference'


@dataclass
class EffectSizeResult:
    """Cohen's d and related effect size measures."""
    cohens_d: float                 # mean(Δ) / std(Δ)
    magnitude: str                  # 'negligible', 'small', 'medium', 'large'
    mean_delta: float
    std_delta: float
    # Percentage improvement
    pct_improvement: float          # mean(Δ) / mean(sizes_a) * 100


@dataclass
class WinRateResult:
    """Per-sample win/tie/loss counts."""
    win_rate: float                 # fraction where sizes_b < sizes_a (b wins)
    tie_rate: float                 # fraction where sizes_b == sizes_a
    loss_rate: float                # fraction where sizes_b > sizes_a (b loses)
    n_wins: int
    n_ties: int
    n_losses: int
    n_total: int


@dataclass
class PairedComparisonReport:
    """Complete paired comparison between two methods."""
    name_a: str
    name_b: str
    n_samples: int
    # Core results
    bootstrap: BootstrapResult
    wilcoxon: WilcoxonResult
    effect_size: EffectSizeResult
    win_rate: WinRateResult
    # Summary
    significant_at_005: bool        # any test significant at 0.05?
    significant_at_001: bool        # any test significant at 0.01?


class PairedMethodComparator:
    """
    Compare two methods using per-sample paired observations.

    Computes:
      Δ_i = sizes_a[i] - sizes_b[i]  for each test sample i.
      Positive Δ means method B has smaller sets (B is better).

    Convention: method A is the baseline, method B is "ours" (UM-TTA).
    """

    def __init__(
        self,
        sizes_a: np.ndarray,
        sizes_b: np.ndarray,
        name_a: str = "baseline",
        name_b: str = "umtta",
    ):
        """
        Args:
            sizes_a: (n,) per-sample set sizes for method A (baseline).
            sizes_b: (n,) per-sample set sizes for method B (ours).
            name_a:  display name for method A.
            name_b:  display name for method B.
        """
        self.sizes_a = np.asarray(sizes_a, dtype=float)
        self.sizes_b = np.asarray(sizes_b, dtype=float)
        self.name_a = name_a
        self.name_b = name_b
        self.n = len(sizes_a)

        assert len(sizes_b) == self.n, \
            f"Size mismatch: {len(sizes_a)} vs {len(sizes_b)}"

        # Per-sample deltas: positive = B is better
        self.deltas = self.sizes_a - self.sizes_b


    def paired_bootstrap(
        self,
        n_bootstrap: int = 10000,
        confidence: float = 0.95,
        seed: Optional[int] = None,
    ) -> BootstrapResult:
        """
        Bootstrap CI on mean(Δ) where Δ_i = sizes_a[i] - sizes_b[i].

        This is the KEY statistical test from the revision plan:
        instead of bootstrapping over splits (n ≈ 10), we bootstrap
        over samples (n ≈ 5000+), giving much higher power.

        Args:
            n_bootstrap: number of bootstrap resamples (paper uses 10000).
            confidence:  CI confidence level (0.95 for 95% CI).
            seed:        random seed for reproducibility.

        Returns:
            BootstrapResult with CI, p-value, and full bootstrap distribution.
        """
        rng = np.random.RandomState(seed)

        # Bootstrap the mean of deltas
        bootstrap_means = np.empty(n_bootstrap, dtype=np.float64)
        for b in range(n_bootstrap):
            indices = rng.randint(0, self.n, size=self.n)
            bootstrap_means[b] = self.deltas[indices].mean()

        # Sort for percentile CI
        sorted_means = np.sort(bootstrap_means)
        alpha = 1.0 - confidence
        ci_lower = sorted_means[int(np.floor(alpha / 2 * n_bootstrap))]
        ci_upper = sorted_means[int(np.ceil((1 - alpha / 2) * n_bootstrap)) - 1]

        # One-sided p-value: P(bootstrap_mean ≤ 0)
        # Under H1 (B is better), mean(Δ) > 0.
        # p_value = fraction of bootstrap means ≤ 0.
        p_value_one = float(np.mean(bootstrap_means <= 0))

        # Two-sided p-value
        p_value_two = 2.0 * min(p_value_one, 1.0 - p_value_one)

        # Significant if CI does not contain 0
        significant = (ci_lower > 0) or (ci_upper < 0)

        return BootstrapResult(
            mean_delta=float(self.deltas.mean()),
            ci_lower=float(ci_lower),
            ci_upper=float(ci_upper),
            p_value=p_value_one,
            p_value_two_sided=min(p_value_two, 1.0),
            significant=significant,
            n_bootstrap=n_bootstrap,
            n_samples=self.n,
            bootstrap_means=bootstrap_means,
        )

    def wilcoxon_test(self) -> WilcoxonResult:
        """
        Wilcoxon signed-rank test on paired deltas.

        Non-parametric test that doesn't assume normality.
        Tests H0: median(Δ) = 0 vs H1: median(Δ) ≠ 0.

        Returns:
            WilcoxonResult with statistic and p-value.
        """
        from scipy.stats import wilcoxon

        # Remove zero differences (Wilcoxon convention)
        nonzero_mask = self.deltas != 0
        n_nonzero = int(nonzero_mask.sum())

        if n_nonzero < 10:
            # Too few non-zero pairs for a meaningful test
            return WilcoxonResult(
                statistic=np.nan,
                p_value=1.0,
                significant=False,
                n_nonzero=n_nonzero,
                direction="no_difference",
            )

        stat, p_value = wilcoxon(
            self.deltas[nonzero_mask],
            alternative="two-sided",
        )

        # Direction
        if self.deltas.mean() > 0:
            direction = "a_larger"   # B has smaller sets → B is better
        elif self.deltas.mean() < 0:
            direction = "b_larger"   # A has smaller sets → A is better
        else:
            direction = "no_difference"

        return WilcoxonResult(
            statistic=float(stat),
            p_value=float(p_value),
            significant=p_value < 0.05,
            n_nonzero=n_nonzero,
            direction=direction,
        )


    def cohens_d(self) -> EffectSizeResult:
        """
        Cohen's d effect size on paired deltas.

        d = mean(Δ) / std(Δ)

        Interpretation:
          |d| < 0.2:  negligible
          0.2 ≤ |d| < 0.5:  small
          0.5 ≤ |d| < 0.8:  medium
          |d| ≥ 0.8:  large

        Returns:
            EffectSizeResult.
        """
        mean_d = float(self.deltas.mean())
        std_d = float(self.deltas.std(ddof=1))   # sample std

        if std_d < 1e-12:
            d = 0.0 if abs(mean_d) < 1e-12 else np.inf * np.sign(mean_d)
        else:
            d = mean_d / std_d

        abs_d = abs(d)
        if abs_d < 0.2:
            magnitude = "negligible"
        elif abs_d < 0.5:
            magnitude = "small"
        elif abs_d < 0.8:
            magnitude = "medium"
        else:
            magnitude = "large"

        # Percentage improvement
        mean_a = float(self.sizes_a.mean())
        pct = (mean_d / mean_a * 100) if mean_a > 0 else 0.0

        return EffectSizeResult(
            cohens_d=d,
            magnitude=magnitude,
            mean_delta=mean_d,
            std_delta=std_d,
            pct_improvement=pct,
        )

    def win_rate(self) -> WinRateResult:
        """
        Per-sample win/tie/loss: how often does B beat A?

        Win:  sizes_b[i] < sizes_a[i]  (B has smaller set)
        Tie:  sizes_b[i] == sizes_a[i]
        Loss: sizes_b[i] > sizes_a[i]  (B has larger set)

        Returns:
            WinRateResult.
        """
        wins = int((self.sizes_b < self.sizes_a).sum())
        ties = int((self.sizes_b == self.sizes_a).sum())
        losses = int((self.sizes_b > self.sizes_a).sum())

        return WinRateResult(
            win_rate=wins / self.n,
            tie_rate=ties / self.n,
            loss_rate=losses / self.n,
            n_wins=wins,
            n_ties=ties,
            n_losses=losses,
            n_total=self.n,
        )


    def full_report(
        self,
        n_bootstrap: int = 10000,
        bootstrap_seed: Optional[int] = 42,
        verbose: bool = True,
    ) -> PairedComparisonReport:
        """
        Run all statistical tests and produce a complete report.

        Args:
            n_bootstrap:    number of bootstrap samples.
            bootstrap_seed: seed for bootstrap reproducibility.
            verbose:        print summary table.

        Returns:
            PairedComparisonReport.
        """
        boot = self.paired_bootstrap(
            n_bootstrap=n_bootstrap, seed=bootstrap_seed
        )
        wilc = self.wilcoxon_test()
        eff = self.cohens_d()
        wr = self.win_rate()

        # Combined significance
        sig_005 = boot.significant or wilc.significant
        sig_001 = (boot.p_value < 0.01) or (wilc.p_value < 0.01)

        report = PairedComparisonReport(
            name_a=self.name_a,
            name_b=self.name_b,
            n_samples=self.n,
            bootstrap=boot,
            wilcoxon=wilc,
            effect_size=eff,
            win_rate=wr,
            significant_at_005=sig_005,
            significant_at_001=sig_001,
        )

        if verbose:
            self._print_report(report)

        return report

    def _print_report(self, report: PairedComparisonReport):
        boot = report.bootstrap
        wilc = report.wilcoxon
        eff = report.effect_size
        wr = report.win_rate

        stars = _significance_stars(boot.p_value)

        print(f"\n{'─' * 70}")
        print(f"PAIRED COMPARISON: {report.name_a} vs {report.name_b}")
        print(f"{'─' * 70}")
        print(f"  Samples: {report.n_samples}")
        print(f"  Mean set size A ({report.name_a}): {self.sizes_a.mean():.3f}")
        print(f"  Mean set size B ({report.name_b}): {self.sizes_b.mean():.3f}")

        print(f"\n  Paired Bootstrap (n_boot={boot.n_bootstrap}):")
        print(f"    Mean Δ (A − B):  {boot.mean_delta:+.4f} {stars}")
        print(f"    95% CI:          [{boot.ci_lower:+.4f}, {boot.ci_upper:+.4f}]")
        print(f"    p-value (1-sided): {boot.p_value:.6f}")
        print(f"    p-value (2-sided): {boot.p_value_two_sided:.6f}")
        print(f"    Significant:     {'Yes' if boot.significant else 'No'} "
              f"(CI {'excludes' if boot.significant else 'includes'} 0)")

        print(f"\n  Wilcoxon Signed-Rank:")
        print(f"    Statistic:       {wilc.statistic:.1f}")
        print(f"    p-value:         {wilc.p_value:.6f}")
        print(f"    Non-zero pairs:  {wilc.n_nonzero}")
        print(f"    Significant:     {'Yes' if wilc.significant else 'No'}")

        print(f"\n  Effect Size:")
        print(f"    Cohen's d:       {eff.cohens_d:+.4f} ({eff.magnitude})")
        print(f"    % improvement:   {eff.pct_improvement:+.2f}%")

        print(f"\n  Win Rate ({report.name_b} vs {report.name_a}):")
        print(f"    Wins:  {wr.n_wins:>6} ({wr.win_rate:.1%})")
        print(f"    Ties:  {wr.n_ties:>6} ({wr.tie_rate:.1%})")
        print(f"    Losses:{wr.n_losses:>6} ({wr.loss_rate:.1%})")

        print(f"\n  Overall significance:")
        print(f"    At α=0.05: {'✓ SIGNIFICANT' if report.significant_at_005 else '✗ Not significant'}")
        print(f"    At α=0.01: {'✓ SIGNIFICANT' if report.significant_at_001 else '✗ Not significant'}")
        print(f"{'─' * 70}\n")


@dataclass
class SeedRecord:
    """Data from a single seed/split."""
    seed: int
    sizes_a: np.ndarray         # (n_test,) per-sample
    sizes_b: np.ndarray         # (n_test,) per-sample
    coverage_a: float           # marginal coverage for method A
    coverage_b: float           # marginal coverage for method B


@dataclass
class MultiSeedReport:
    """Aggregated results across multiple seeds."""
    n_seeds: int
    name_a: str
    name_b: str

    # Per-seed summaries
    per_seed_mean_size_a: np.ndarray        # (n_seeds,)
    per_seed_mean_size_b: np.ndarray
    per_seed_coverage_a: np.ndarray
    per_seed_coverage_b: np.ndarray
    per_seed_mean_delta: np.ndarray         # mean(Δ) per seed

    # Aggregated statistics
    mean_size_a: float
    mean_size_b: float
    std_size_a: float
    std_size_b: float
    mean_coverage_a: float
    mean_coverage_b: float

    # Pooled paired comparison (all seeds concatenated)
    pooled_comparison: PairedComparisonReport

    # Seed-level paired t-test (tests consistency across seeds)
    seed_level_t_stat: float
    seed_level_t_pvalue: float
    seed_level_significant: bool


class MultiSeedAggregator:
    """
    Aggregate results across multiple random seeds/splits.

    1. Stores per-sample results from each seed.
    2. Reports mean ± std across seeds.
    3. Pools all samples for a high-power paired comparison.
    4. Runs seed-level t-test for consistency check.
    """

    def __init__(self, name_a: str = "baseline", name_b: str = "umtta"):
        self.name_a = name_a
        self.name_b = name_b
        self.seeds: List[SeedRecord] = []

    def add_seed(
        self,
        seed: int,
        sizes_a: np.ndarray,
        sizes_b: np.ndarray,
        coverage_a: float,
        coverage_b: float,
    ):
        """
        Add results from one seed.

        Args:
            seed:       seed identifier.
            sizes_a:    (n_test,) per-sample set sizes for method A.
            sizes_b:    (n_test,) per-sample set sizes for method B.
            coverage_a: marginal coverage for method A at this seed.
            coverage_b: marginal coverage for method B at this seed.
        """
        assert len(sizes_a) == len(sizes_b), \
            f"Size mismatch at seed {seed}: {len(sizes_a)} vs {len(sizes_b)}"

        self.seeds.append(SeedRecord(
            seed=seed,
            sizes_a=np.asarray(sizes_a, dtype=float),
            sizes_b=np.asarray(sizes_b, dtype=float),
            coverage_a=coverage_a,
            coverage_b=coverage_b,
        ))

    def report(
        self,
        n_bootstrap: int = 10000,
        bootstrap_seed: int = 42,
        verbose: bool = True,
    ) -> MultiSeedReport:
        """
        Aggregate across seeds and produce full report.

        Returns:
            MultiSeedReport.
        """
        from scipy.stats import ttest_rel

        n_seeds = len(self.seeds)
        assert n_seeds >= 2, f"Need ≥2 seeds, got {n_seeds}"

        # Per-seed summaries
        mean_size_a = np.array([s.sizes_a.mean() for s in self.seeds])
        mean_size_b = np.array([s.sizes_b.mean() for s in self.seeds])
        cov_a = np.array([s.coverage_a for s in self.seeds])
        cov_b = np.array([s.coverage_b for s in self.seeds])
        mean_deltas = np.array([
            (s.sizes_a - s.sizes_b).mean() for s in self.seeds
        ])

        # Pooled paired comparison: concatenate all per-sample deltas
        all_sizes_a = np.concatenate([s.sizes_a for s in self.seeds])
        all_sizes_b = np.concatenate([s.sizes_b for s in self.seeds])

        pooled_comp = PairedMethodComparator(
            all_sizes_a, all_sizes_b,
            name_a=self.name_a, name_b=self.name_b,
        )
        pooled_report = pooled_comp.full_report(
            n_bootstrap=n_bootstrap,
            bootstrap_seed=bootstrap_seed,
            verbose=False,
        )

        # Seed-level paired t-test on mean set sizes
        # This tests: is the mean-size difference consistent across seeds?
        if n_seeds >= 3:
            t_stat, t_pval = ttest_rel(mean_size_a, mean_size_b)
        else:
            t_stat, t_pval = np.nan, np.nan

        result = MultiSeedReport(
            n_seeds=n_seeds,
            name_a=self.name_a,
            name_b=self.name_b,
            per_seed_mean_size_a=mean_size_a,
            per_seed_mean_size_b=mean_size_b,
            per_seed_coverage_a=cov_a,
            per_seed_coverage_b=cov_b,
            per_seed_mean_delta=mean_deltas,
            mean_size_a=float(mean_size_a.mean()),
            mean_size_b=float(mean_size_b.mean()),
            std_size_a=float(mean_size_a.std(ddof=1)) if n_seeds > 1 else 0.0,
            std_size_b=float(mean_size_b.std(ddof=1)) if n_seeds > 1 else 0.0,
            mean_coverage_a=float(cov_a.mean()),
            mean_coverage_b=float(cov_b.mean()),
            pooled_comparison=pooled_report,
            seed_level_t_stat=float(t_stat),
            seed_level_t_pvalue=float(t_pval),
            seed_level_significant=t_pval < 0.05 if not np.isnan(t_pval) else False,
        )

        if verbose:
            self._print_report(result)

        return result

    def _print_report(self, r: MultiSeedReport):
        print(f"\n{'=' * 75}")
        print(f"MULTI-SEED AGGREGATION: {r.name_a} vs {r.name_b}")
        print(f"{'=' * 75}")
        print(f"  Seeds: {r.n_seeds}")

        print(f"\n  Per-seed mean set sizes:")
        print(f"    {'Seed':<8} {r.name_a:>12} {r.name_b:>12} {'Δ':>10}")
        print(f"    {'─' * 44}")
        for i, s in enumerate(self.seeds):
            a = r.per_seed_mean_size_a[i]
            b = r.per_seed_mean_size_b[i]
            d = r.per_seed_mean_delta[i]
            print(f"    {s.seed:<8} {a:>12.3f} {b:>12.3f} {d:>+10.3f}")

        print(f"    {'─' * 44}")
        print(f"    {'Mean':<8} {r.mean_size_a:>12.3f} {r.mean_size_b:>12.3f} "
              f"{r.per_seed_mean_delta.mean():>+10.3f}")
        std_delta = r.per_seed_mean_delta.std(ddof=1) if r.n_seeds > 1 else 0.0
        print(f"    {'Std':<8} {r.std_size_a:>12.3f} {r.std_size_b:>12.3f} "
              f"{std_delta:>10.3f}")

        print(f"\n  Per-seed coverage:")
        std_cov_a = r.per_seed_coverage_a.std(ddof=1) if r.n_seeds > 1 else 0.0
        std_cov_b = r.per_seed_coverage_b.std(ddof=1) if r.n_seeds > 1 else 0.0
        print(f"    {r.name_a}: {r.mean_coverage_a:.4f} ± {std_cov_a:.4f}")
        print(f"    {r.name_b}: {r.mean_coverage_b:.4f} ± {std_cov_b:.4f}")

        print(f"\n  Seed-level paired t-test (on mean sizes):")
        print(f"    t = {r.seed_level_t_stat:.4f}, p = {r.seed_level_t_pvalue:.6f}")
        print(f"    {'✓ Consistent' if r.seed_level_significant else '✗ Not significant'} "
              f"across seeds")

        print(f"\n  Pooled per-sample comparison "
              f"(n = {r.pooled_comparison.n_samples}):")
        pc = r.pooled_comparison
        print(f"    Bootstrap Δ: {pc.bootstrap.mean_delta:+.4f} "
              f"[{pc.bootstrap.ci_lower:+.4f}, {pc.bootstrap.ci_upper:+.4f}] "
              f"p={pc.bootstrap.p_value:.6f} "
              f"{_significance_stars(pc.bootstrap.p_value)}")
        print(f"    Wilcoxon p: {pc.wilcoxon.p_value:.6f}")
        print(f"    Cohen's d: {pc.effect_size.cohens_d:+.4f} "
              f"({pc.effect_size.magnitude})")
        print(f"    Win rate: {pc.win_rate.win_rate:.1%} "
              f"(wins={pc.win_rate.n_wins}, ties={pc.win_rate.n_ties}, "
              f"losses={pc.win_rate.n_losses})")
        print(f"{'=' * 75}\n")


def holm_bonferroni(
    p_values: List[float],
    comparison_names: List[str],
    alpha: float = 0.05,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Holm-Bonferroni correction for multiple pairwise comparisons.

    When comparing UM-TTA against multiple baselines (baseline, tta_avg,
    tta_learned), we need correction to control family-wise error rate.

    Args:
        p_values:         list of raw p-values from paired tests.
        comparison_names: list of comparison labels (same order).
        alpha:            family-wise error rate.
        verbose:          print results.

    Returns:
        dict with:
            'adjusted_p':    list of adjusted p-values.
            'reject':        list of booleans.
            'n_rejected':    number of null hypotheses rejected.
    """
    n = len(p_values)
    raw_p = np.array(p_values)

    # Sort by raw p-value (ascending)
    sorted_idx = np.argsort(raw_p)

    # Holm-Bonferroni: for the k-th smallest p-value,
    # reject if p_(k) < α / (n - k + 1)   (1-indexed k)
    adjusted_p = np.ones(n)
    reject = np.zeros(n, dtype=bool)

    # Step-down: once we fail to reject, stop rejecting all subsequent
    rejected_so_far = True
    for rank, idx in enumerate(sorted_idx):
        k = rank + 1        # 1-indexed rank
        threshold = alpha / (n - k + 1)
        adj = raw_p[idx] * (n - k + 1)
        adjusted_p[idx] = min(adj, 1.0)

        if rejected_so_far and raw_p[idx] < threshold:
            reject[idx] = True
        else:
            rejected_so_far = False
            reject[idx] = False

    # Enforce monotonicity: adjusted p-values should be non-decreasing
    # when sorted by raw p-value
    for i in range(1, n):
        idx_curr = sorted_idx[i]
        idx_prev = sorted_idx[i - 1]
        adjusted_p[idx_curr] = max(adjusted_p[idx_curr], adjusted_p[idx_prev])

    if verbose:
        print(f"\n{'─' * 65}")
        print(f"HOLM-BONFERRONI CORRECTION ({n} comparisons, α = {alpha})")
        print(f"{'─' * 65}")
        print(f"  {'Comparison':<30} {'Raw p':>10} {'Adj p':>10} {'Reject?':>10}")
        print(f"  {'─' * 60}")
        for i in range(n):
            stars = _significance_stars(adjusted_p[i])
            r_str = "Yes" if reject[i] else "No"
            print(f"  {comparison_names[i]:<30} {p_values[i]:>10.6f} "
                  f"{adjusted_p[i]:>10.6f} {r_str:>8} {stars}")
        print(f"  Rejected: {int(reject.sum())}/{n}")
        print(f"{'─' * 65}\n")

    return {
        "comparison_names": comparison_names,
        "raw_p_values": p_values,
        "adjusted_p_values": adjusted_p.tolist(),
        "reject": reject.tolist(),
        "n_rejected": int(reject.sum()),
        "alpha": alpha,
    }


def compare_all_methods(
    method_sizes: Dict[str, np.ndarray],
    target_method: str = "umtta",
    n_bootstrap: int = 10000,
    bootstrap_seed: int = 42,
    alpha_correction: float = 0.05,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run paired comparisons of target_method against all other methods,
    with Holm-Bonferroni correction.

    Args:
        method_sizes:     dict mapping method_name -> (n_test,) per-sample sizes.
        target_method:    the method to compare others against (typically 'umtta').
        n_bootstrap:      bootstrap samples for each comparison.
        bootstrap_seed:   seed for reproducibility.
        alpha_correction: family-wise error rate for Holm-Bonferroni.
        verbose:          print all results.

    Returns:
        dict with 'comparisons' (per-baseline reports) and 'correction' (Holm-Bonferroni).
    """
    assert target_method in method_sizes, \
        f"Target method '{target_method}' not in method_sizes"

    target_sizes = method_sizes[target_method]
    baseline_names = [m for m in method_sizes if m != target_method]

    if verbose:
        print(f"\n{'=' * 75}")
        print(f"ALL-METHOD COMPARISON (target: {target_method})")
        print(f"{'=' * 75}")

    comparisons = {}
    p_values = []
    comp_names = []

    for bname in baseline_names:
        comp = PairedMethodComparator(
            sizes_a=method_sizes[bname],
            sizes_b=target_sizes,
            name_a=bname,
            name_b=target_method,
        )
        report = comp.full_report(
            n_bootstrap=n_bootstrap,
            bootstrap_seed=bootstrap_seed,
            verbose=verbose,
        )
        comparisons[bname] = report
        p_values.append(report.bootstrap.p_value)
        comp_names.append(f"{bname} vs {target_method}")

    # Holm-Bonferroni correction
    correction = holm_bonferroni(
        p_values, comp_names,
        alpha=alpha_correction, verbose=verbose,
    )

    return {
        "comparisons": comparisons,
        "correction": correction,
        "target_method": target_method,
    }


def _significance_stars(p_value: float) -> str:
    """Convert p-value to significance stars for tables."""
    if np.isnan(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    elif p_value < 0.01:
        return "**"
    elif p_value < 0.05:
        return "*"
    else:
        return ""


def format_result_row(
    method_name: str,
    mean_size: float,
    ci_lower: float,
    ci_upper: float,
    coverage: float,
    delta: Optional[float] = None,
    p_value: Optional[float] = None,
    cohens_d: Optional[float] = None,
    win_rate: Optional[float] = None,
) -> str:
    """
    Format a single row for the paper's main results table.

    Returns a string suitable for LaTeX or console display.
    """
    parts = [f"{method_name:<15}"]
    parts.append(f"{mean_size:>8.2f} [{ci_lower:.2f}, {ci_upper:.2f}]")
    parts.append(f"{coverage:>8.4f}")

    if delta is not None:
        parts.append(f"{delta:>+8.3f}")
    if p_value is not None:
        stars = _significance_stars(p_value)
        parts.append(f"{p_value:>10.4f} {stars}")
    if cohens_d is not None:
        parts.append(f"{cohens_d:>+7.3f}")
    if win_rate is not None:
        parts.append(f"{win_rate:>7.1%}")

    return "  ".join(parts)
