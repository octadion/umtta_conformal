"""
conditional_coverage.py — Conditional coverage analysis for conformal prediction.
  1. Class-conditional coverage: P(Y ∈ C(X) | Y = c) for each class c
  2. Worst-slab coverage (Angelopoulos et al. 2021): partition by difficulty,
     report worst-slab coverage
  3. Size-stratified coverage: coverage within prediction-set-size bins
  4. Per-class scatter: (mean_set_size, coverage) per class for plotting
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any

@dataclass
class ClassConditionalResult:
    """Output of class-conditional coverage analysis."""
    per_class_coverage: np.ndarray      # (num_classes,) — NaN for classes with 0 samples
    per_class_count: np.ndarray         # (num_classes,) int — samples per class
    per_class_covered: np.ndarray       # (num_classes,) int — covered samples per class
    mean_coverage: float                # mean over classes with ≥ min_count samples
    worst_coverage: float               # min over valid classes
    worst_class: int                    # class index with worst coverage
    best_coverage: float                # max over valid classes
    best_class: int                     # class index with best coverage
    std_coverage: float                 # std over valid classes
    median_coverage: float              # median over valid classes
    num_valid_classes: int              # classes with ≥ min_count samples
    min_count: int                      # threshold used
    target_coverage: float              # 1 - alpha, for reference

    classes_below_target: np.ndarray    # indices of classes with coverage < target
    fraction_below_target: float        # fraction of valid classes below target


@dataclass
class WorstSlabResult:
    """Output of worst-slab coverage analysis."""
    slab_coverages: np.ndarray          # (n_slabs,) coverage per slab
    slab_counts: np.ndarray             # (n_slabs,) int — samples per slab
    slab_edges: List[Tuple[float, float]]  # bin edges for each slab
    slab_labels: List[str]              # human-readable slab names
    worst_slab_coverage: float
    worst_slab_index: int
    worst_slab_label: str
    max_slab_violation: float           # max((1-α) - slab_coverage, 0)
    partition_by: str                   # 'confidence' or 'set_size'


@dataclass
class SizeStratifiedResult:
    """Output of size-stratified coverage analysis."""
    strata_coverages: np.ndarray        # coverage per stratum
    strata_counts: np.ndarray           # int — samples per stratum
    strata_ranges: List[Tuple[int, int]]  # [lo, hi] set size ranges
    strata_labels: List[str]
    worst_stratum_coverage: float
    worst_stratum_index: int
    worst_stratum_label: str
    max_violation: float                # max((1-α) - stratum_coverage, 0)


@dataclass
class CoverageSizeScatterResult:
    """Per-class (coverage, mean_set_size) pairs for scatter plotting."""
    class_indices: np.ndarray           # valid class indices
    class_coverages: np.ndarray         # coverage per class
    class_mean_sizes: np.ndarray        # mean set size per class
    class_counts: np.ndarray            # samples per class
    # Pearson correlation between coverage and mean size
    correlation: float
    correlation_pvalue: float


class ConditionalCoverageAnalyzer:
    """
    Takes per-sample outputs from ConformalEngine.evaluate() and computes
    all conditional coverage metrics needed for EXP-1.
    """

    def __init__(
        self,
        prediction_sets: List[np.ndarray],
        set_sizes: np.ndarray,
        covered: np.ndarray,
        true_labels: np.ndarray,
        num_classes: int,
        alpha: float = 0.05,
    ):
        """
        Args:
            prediction_sets: list of np.ndarray, one per sample.
            set_sizes:       (n,) int array.
            covered:         (n,) bool array.
            true_labels:     (n,) int array.
            num_classes:     total number of classes (e.g. 1000 for ImageNet).
            alpha:           miscoverage level (for target reference).
        """
        self.prediction_sets = prediction_sets
        self.set_sizes = np.asarray(set_sizes)
        self.covered = np.asarray(covered, dtype=bool)
        self.true_labels = np.asarray(true_labels, dtype=int)
        self.num_classes = num_classes
        self.alpha = alpha
        self.target_coverage = 1.0 - alpha
        self.n = len(true_labels)

        assert self.set_sizes.shape == (self.n,)
        assert self.covered.shape == (self.n,)
        assert self.true_labels.shape == (self.n,)


    def class_conditional(self, min_count: int = 1) -> ClassConditionalResult:
        """
        Compute coverage for each class: P(Y ∈ C(X) | Y = c).

        Args:
            min_count: minimum samples in a class to be considered "valid".
                       Classes with fewer samples get NaN coverage.

        Returns:
            ClassConditionalResult with all per-class and summary statistics.
        """
        per_class_count = np.zeros(self.num_classes, dtype=int)
        per_class_covered = np.zeros(self.num_classes, dtype=int)

        for i in range(self.n):
            c = self.true_labels[i]
            per_class_count[c] += 1
            if self.covered[i]:
                per_class_covered[c] += 1

        per_class_coverage = np.full(self.num_classes, np.nan)
        valid = per_class_count >= min_count
        per_class_coverage[valid] = (
            per_class_covered[valid] / per_class_count[valid]
        )

        valid_coverages = per_class_coverage[valid]
        num_valid = int(valid.sum())

        if num_valid == 0:
            return ClassConditionalResult(
                per_class_coverage=per_class_coverage,
                per_class_count=per_class_count,
                per_class_covered=per_class_covered,
                mean_coverage=np.nan,
                worst_coverage=np.nan,
                worst_class=-1,
                best_coverage=np.nan,
                best_class=-1,
                std_coverage=np.nan,
                median_coverage=np.nan,
                num_valid_classes=0,
                min_count=min_count,
                target_coverage=self.target_coverage,
                classes_below_target=np.array([], dtype=int),
                fraction_below_target=np.nan,
            )

        worst_idx = np.nanargmin(per_class_coverage)
        best_idx = np.nanargmax(per_class_coverage)

        below_target = valid & (per_class_coverage < self.target_coverage)
        classes_below = np.where(below_target)[0]

        return ClassConditionalResult(
            per_class_coverage=per_class_coverage,
            per_class_count=per_class_count,
            per_class_covered=per_class_covered,
            mean_coverage=float(np.nanmean(valid_coverages)),
            worst_coverage=float(np.nanmin(valid_coverages)),
            worst_class=int(worst_idx),
            best_coverage=float(np.nanmax(valid_coverages)),
            best_class=int(best_idx),
            std_coverage=float(np.nanstd(valid_coverages)),
            median_coverage=float(np.nanmedian(valid_coverages)),
            num_valid_classes=num_valid,
            min_count=min_count,
            target_coverage=self.target_coverage,
            classes_below_target=classes_below,
            fraction_below_target=float(len(classes_below) / num_valid),
        )

    def worst_slab(
        self,
        confidence_scores: Optional[np.ndarray] = None,
        n_slabs: int = 5,
        partition_by: str = "confidence",
    ) -> WorstSlabResult:
        """
        Worst-slab coverage analysis (Angelopoulos et al. 2021).

        Partition test samples into slabs based on a difficulty proxy,
        compute coverage in each slab, report the worst.

        Args:
            confidence_scores: (n,) float — e.g. max softmax probability.
                               If None and partition_by='confidence', uses
                               1 / set_size as a proxy.
            n_slabs:           number of equal-frequency slabs.
            partition_by:      'confidence' or 'set_size'.

        Returns:
            WorstSlabResult.
        """
        if partition_by == "confidence":
            if confidence_scores is not None:
                scores = np.asarray(confidence_scores)
            else:
                # Proxy: inverse set size (smaller set → higher confidence)
                scores = 1.0 / np.maximum(self.set_sizes, 1).astype(float)
        elif partition_by == "set_size":
            scores = self.set_sizes.astype(float)
        else:
            raise ValueError(f"Unknown partition_by: {partition_by}")

        assert scores.shape == (self.n,), \
            f"Score shape mismatch: {scores.shape} vs n={self.n}"

        # Quantile-based slab edges for equal-frequency bins
        quantile_edges = np.linspace(0, 1, n_slabs + 1)
        edges = np.quantile(scores, quantile_edges)

        edges[0] = scores.min() - 1e-10
        edges[-1] = scores.max() + 1e-10

        slab_coverages = np.zeros(n_slabs)
        slab_counts = np.zeros(n_slabs, dtype=int)
        slab_edges_list = []
        slab_labels = []

        for s in range(n_slabs):
            lo, hi = edges[s], edges[s + 1]
            if s < n_slabs - 1:
                in_slab = (scores >= lo) & (scores < hi)
            else:
                # Last slab is inclusive on both ends
                in_slab = (scores >= lo) & (scores <= hi)

            count = int(in_slab.sum())
            slab_counts[s] = count

            if count > 0:
                slab_coverages[s] = float(self.covered[in_slab].mean())
            else:
                slab_coverages[s] = np.nan

            slab_edges_list.append((float(lo), float(hi)))
            slab_labels.append(f"[{lo:.3f}, {hi:.3f})")

        # Find worst slab (ignoring empty slabs)
        valid_slabs = slab_counts > 0
        if valid_slabs.any():
            valid_coverages = np.where(valid_slabs, slab_coverages, np.inf)
            worst_idx = int(np.argmin(valid_coverages))
            worst_cov = slab_coverages[worst_idx]
            violation = max(self.target_coverage - worst_cov, 0.0)
        else:
            worst_idx = -1
            worst_cov = np.nan
            violation = np.nan

        return WorstSlabResult(
            slab_coverages=slab_coverages,
            slab_counts=slab_counts,
            slab_edges=slab_edges_list,
            slab_labels=slab_labels,
            worst_slab_coverage=float(worst_cov),
            worst_slab_index=worst_idx,
            worst_slab_label=slab_labels[worst_idx] if worst_idx >= 0 else "",
            max_slab_violation=float(violation),
            partition_by=partition_by,
        )

    def size_stratified(
        self,
        strata: Optional[List[Tuple[int, int]]] = None,
    ) -> SizeStratifiedResult:
        """
        Coverage stratified by prediction set size.

        Uses the same strata as the RAPS paper (Angelopoulos et al. 2021)
        and conformal.py's get_violation():
            [1,1], [2,3], [4,6], [7,10], [11,100], [101,1000]

        Args:
            strata: list of (lo, hi) inclusive ranges for set sizes.
                    Defaults to RAPS strata if None.

        Returns:
            SizeStratifiedResult.
        """
        if strata is None:
            strata = [
                (1, 1), (2, 3), (4, 6), (7, 10), (11, 100), (101, 1000),
            ]

        n_strata = len(strata)
        strata_coverages = np.zeros(n_strata)
        strata_counts = np.zeros(n_strata, dtype=int)
        strata_labels = []

        for s_idx, (lo, hi) in enumerate(strata):
            in_stratum = (self.set_sizes >= lo) & (self.set_sizes <= hi)
            count = int(in_stratum.sum())
            strata_counts[s_idx] = count

            if count > 0:
                strata_coverages[s_idx] = float(self.covered[in_stratum].mean())
            else:
                strata_coverages[s_idx] = np.nan

            strata_labels.append(f"[{lo}, {hi}]")

        # Worst stratum (ignoring empty)
        valid = strata_counts > 0
        if valid.any():
            valid_coverages = np.where(valid, strata_coverages, np.inf)
            worst_idx = int(np.argmin(valid_coverages))
            worst_cov = strata_coverages[worst_idx]
            violation = max(self.target_coverage - worst_cov, 0.0)
        else:
            worst_idx = -1
            worst_cov = np.nan
            violation = np.nan

        return SizeStratifiedResult(
            strata_coverages=strata_coverages,
            strata_counts=strata_counts,
            strata_ranges=strata,
            strata_labels=strata_labels,
            worst_stratum_coverage=float(worst_cov),
            worst_stratum_index=worst_idx,
            worst_stratum_label=strata_labels[worst_idx] if worst_idx >= 0 else "",
            max_violation=float(violation),
        )

    def coverage_size_scatter(
        self, min_count: int = 5,
    ) -> CoverageSizeScatterResult:
        """
        Per-class (coverage, mean_set_size) pairs for scatter plots.

        Reviewer request: show that UM-TTA's efficiency gains do NOT
        come from sacrificing coverage on specific classes.

        Args:
            min_count: minimum samples per class to include in scatter.

        Returns:
            CoverageSizeScatterResult with arrays for plotting.
        """
        per_class_count = np.zeros(self.num_classes, dtype=int)
        per_class_covered = np.zeros(self.num_classes, dtype=int)
        per_class_size_sum = np.zeros(self.num_classes, dtype=float)

        for i in range(self.n):
            c = self.true_labels[i]
            per_class_count[c] += 1
            if self.covered[i]:
                per_class_covered[c] += 1
            per_class_size_sum[c] += self.set_sizes[i]

        valid = per_class_count >= min_count
        valid_indices = np.where(valid)[0]

        class_coverages = per_class_covered[valid] / per_class_count[valid]
        class_mean_sizes = per_class_size_sum[valid] / per_class_count[valid]
        class_counts = per_class_count[valid]

        # Correlation
        if len(valid_indices) >= 3:
            from scipy import stats
            corr, pval = stats.pearsonr(class_coverages, class_mean_sizes)
        else:
            corr, pval = np.nan, np.nan

        return CoverageSizeScatterResult(
            class_indices=valid_indices,
            class_coverages=class_coverages,
            class_mean_sizes=class_mean_sizes,
            class_counts=class_counts,
            correlation=float(corr),
            correlation_pvalue=float(pval),
        )

    def full_report(
        self,
        confidence_scores: Optional[np.ndarray] = None,
        n_slabs: int = 5,
        min_class_count: int = 1,
        scatter_min_count: int = 5,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Run all analyses and return a combined results dict.

        Args:
            confidence_scores: (n,) max softmax probs for worst-slab.
                               If None, uses set-size-based proxy.
            n_slabs:           number of slabs for worst-slab analysis.
            min_class_count:   min samples per class for class-conditional.
            scatter_min_count: min samples per class for scatter plot.
            verbose:           print summary.

        Returns:
            dict with keys: 'class_conditional', 'worst_slab',
            'worst_slab_by_size', 'size_stratified', 'scatter'
        """
        # 1. Class-conditional
        cc = self.class_conditional(min_count=min_class_count)

        # 2. Worst-slab by confidence
        ws_conf = self.worst_slab(
            confidence_scores=confidence_scores,
            n_slabs=n_slabs,
            partition_by="confidence",
        )

        # 3. Worst-slab by set size
        ws_size = self.worst_slab(
            n_slabs=n_slabs,
            partition_by="set_size",
        )

        # 4. Size-stratified (RAPS strata)
        ss = self.size_stratified()

        # 5. Scatter
        sc = self.coverage_size_scatter(min_count=scatter_min_count)

        if verbose:
            self._print_report(cc, ws_conf, ws_size, ss, sc)

        return {
            "class_conditional": cc,
            "worst_slab_confidence": ws_conf,
            "worst_slab_size": ws_size,
            "size_stratified": ss,
            "scatter": sc,
        }

    def _print_report(
        self,
        cc: ClassConditionalResult,
        ws_conf: WorstSlabResult,
        ws_size: WorstSlabResult,
        ss: SizeStratifiedResult,
        sc: CoverageSizeScatterResult,
    ):
        target = self.target_coverage

        print("\n" + "=" * 75)
        print("CONDITIONAL COVERAGE ANALYSIS")
        print(f"Target coverage: {target:.3f}  (α = {self.alpha})")
        print(f"Marginal coverage: {self.covered.mean():.4f}")
        print(f"Test samples: {self.n},  Classes: {self.num_classes}")
        print("=" * 75)

        # --- Class-conditional ---
        print(f"\n{'─' * 75}")
        print("1. CLASS-CONDITIONAL COVERAGE")
        print(f"{'─' * 75}")
        print(f"  Valid classes (≥{cc.min_count} samples): {cc.num_valid_classes}")
        print(f"  Mean class coverage:   {cc.mean_coverage:.4f}")
        print(f"  Median class coverage: {cc.median_coverage:.4f}")
        print(f"  Std class coverage:    {cc.std_coverage:.4f}")
        print(f"  Worst class coverage:  {cc.worst_coverage:.4f}  (class {cc.worst_class})")
        print(f"  Best class coverage:   {cc.best_coverage:.4f}  (class {cc.best_class})")
        print(f"  Classes below target:  {len(cc.classes_below_target)}/{cc.num_valid_classes} "
              f"({cc.fraction_below_target:.1%})")

        # --- Worst-slab by confidence ---
        print(f"\n{'─' * 75}")
        print("2. WORST-SLAB COVERAGE (partitioned by confidence)")
        print(f"{'─' * 75}")
        print(f"  {'Slab':<25} {'Count':>8} {'Coverage':>10} {'Violation':>10}")
        print(f"  {'─' * 55}")
        for i in range(len(ws_conf.slab_coverages)):
            cov = ws_conf.slab_coverages[i]
            cnt = ws_conf.slab_counts[i]
            viol = max(target - cov, 0) if not np.isnan(cov) else np.nan
            marker = " ◄ worst" if i == ws_conf.worst_slab_index else ""
            print(f"  {ws_conf.slab_labels[i]:<25} {cnt:>8} {cov:>10.4f} {viol:>10.4f}{marker}")
        print(f"  Max violation: {ws_conf.max_slab_violation:.4f}")

        # --- Worst-slab by set size ---
        print(f"\n{'─' * 75}")
        print("3. WORST-SLAB COVERAGE (partitioned by set size)")
        print(f"{'─' * 75}")
        print(f"  {'Slab':<25} {'Count':>8} {'Coverage':>10} {'Violation':>10}")
        print(f"  {'─' * 55}")
        for i in range(len(ws_size.slab_coverages)):
            cov = ws_size.slab_coverages[i]
            cnt = ws_size.slab_counts[i]
            viol = max(target - cov, 0) if not np.isnan(cov) else np.nan
            marker = " ◄ worst" if i == ws_size.worst_slab_index else ""
            print(f"  {ws_size.slab_labels[i]:<25} {cnt:>8} {cov:>10.4f} {viol:>10.4f}{marker}")
        print(f"  Max violation: {ws_size.max_slab_violation:.4f}")

        # --- Size-stratified (RAPS strata) ---
        print(f"\n{'─' * 75}")
        print("4. SIZE-STRATIFIED COVERAGE (RAPS strata)")
        print(f"{'─' * 75}")
        print(f"  {'Stratum':<15} {'Count':>8} {'Coverage':>10} {'Violation':>10}")
        print(f"  {'─' * 45}")
        for i in range(len(ss.strata_coverages)):
            cov = ss.strata_coverages[i]
            cnt = ss.strata_counts[i]
            viol = max(target - cov, 0) if cnt > 0 and not np.isnan(cov) else np.nan
            marker = " ◄ worst" if i == ss.worst_stratum_index else ""
            cov_str = f"{cov:.4f}" if not np.isnan(cov) else "   N/A"
            viol_str = f"{viol:.4f}" if not np.isnan(viol) else "   N/A"
            print(f"  {ss.strata_labels[i]:<15} {cnt:>8} {cov_str:>10} {viol_str:>10}{marker}")
        print(f"  Max violation: {ss.max_violation:.4f}")

        # --- Scatter summary ---
        print(f"\n{'─' * 75}")
        print("5. PER-CLASS COVERAGE vs SIZE SCATTER")
        print(f"{'─' * 75}")
        print(f"  Classes in scatter: {len(sc.class_indices)}")
        print(f"  Pearson correlation (coverage, mean_size): "
              f"r = {sc.correlation:.4f}, p = {sc.correlation_pvalue:.4f}")
        if sc.correlation > 0.3:
            print(f"  → Positive correlation: larger sets tend to have higher coverage")
            print(f"    (expected behavior — not a sign of unfairness)")
        elif sc.correlation < -0.3:
            print(f"  → Negative correlation: some classes get small sets AND low coverage")
            print(f"    (⚠ potential fairness concern — investigate these classes)")
        else:
            print(f"  → Weak correlation: set size and coverage are largely independent")

        print("=" * 75 + "\n")


def compare_conditional_coverage(
    results_by_method: Dict[str, Dict[str, Any]],
    alpha: float = 0.05,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Compare conditional coverage across methods.

    Produces the summary table that reviewers want to see:
    for each method, show marginal coverage, mean class-conditional,
    worst class, worst slab, and std of class coverage.

    Args:
        results_by_method: dict mapping method_name -> output of
                           ConditionalCoverageAnalyzer.full_report().
        alpha:             miscoverage level.
        verbose:           print comparison table.

    Returns:
        dict with comparison DataFrame-ready data.
    """
    target = 1.0 - alpha
    rows = []

    for method_name, report in results_by_method.items():
        cc = report["class_conditional"]
        ws = report["worst_slab_confidence"]
        ss = report["size_stratified"]

        rows.append({
            "method": method_name,
            "marginal_cov": cc.mean_coverage,
            "mean_class_cov": cc.mean_coverage,
            "worst_class_cov": cc.worst_coverage,
            "worst_class": cc.worst_class,
            "std_class_cov": cc.std_coverage,
            "median_class_cov": cc.median_coverage,
            "frac_below_target": cc.fraction_below_target,
            "worst_slab_cov": ws.worst_slab_coverage,
            "worst_slab_violation": ws.max_slab_violation,
            "worst_size_stratum_cov": ss.worst_stratum_coverage,
            "worst_size_violation": ss.max_violation,
        })

    if verbose:
        print("\n" + "=" * 95)
        print("CROSS-METHOD CONDITIONAL COVERAGE COMPARISON")
        print(f"Target coverage: {target:.3f}  (α = {alpha})")
        print("=" * 95)
        print(f"  {'Method':<15} {'Mean CC':>9} {'Worst CC':>10} {'Std CC':>8} "
              f"{'%<target':>9} {'W-Slab':>8} {'W-Size':>8}")
        print(f"  {'─' * 80}")
        for r in rows:
            print(f"  {r['method']:<15} "
                  f"{r['mean_class_cov']:>9.4f} "
                  f"{r['worst_class_cov']:>10.4f} "
                  f"{r['std_class_cov']:>8.4f} "
                  f"{r['frac_below_target']:>8.1%} "
                  f"{r['worst_slab_cov']:>8.4f} "
                  f"{r['worst_size_stratum_cov']:>8.4f}")

        # Highlight: does UM-TTA degrade conditional coverage vs TTA-Learned?
        method_names = [r["method"] for r in rows]
        if "umtta" in method_names and "tta_learned" in method_names:
            umtta = rows[method_names.index("umtta")]
            learned = rows[method_names.index("tta_learned")]
            delta_worst = umtta["worst_class_cov"] - learned["worst_class_cov"]
            delta_slab = umtta["worst_slab_cov"] - learned["worst_slab_cov"]
            print(f"\n  UM-TTA vs TTA-Learned:")
            print(f"    Worst class coverage:  Δ = {delta_worst:+.4f} "
                  f"({'better' if delta_worst > 0 else 'worse' if delta_worst < 0 else 'same'})")
            print(f"    Worst slab coverage:   Δ = {delta_slab:+.4f} "
                  f"({'better' if delta_slab > 0 else 'worse' if delta_slab < 0 else 'same'})")

        print("=" * 95 + "\n")

    return {"rows": rows, "target": target}


def compute_confidence_scores(
    logits: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    """
    Compute max softmax probability for each sample (used as confidence
    proxy for worst-slab analysis).

    Args:
        logits:      (n, K) logits.
        temperature: Platt temperature.

    Returns:
        (n,) max_prob array.
    """
    from scipy.special import softmax
    probs = softmax(logits / temperature, axis=1)
    return probs.max(axis=1)
