"""
conformal_engine.py — Score-agnostic conformal prediction engine.
  - Per-sample prediction sets, set sizes, and coverage indicators
  - Support for any BaseScoreFunction (THR, APS, RAPS)
  - Temperature handling via extraction from existing ConformalModelLogits
  - Finite-sample coverage guarantee: q̂ at level ⌈(n+1)(1-α)⌉ / n

Usage:
    from score_functions import make_score_function, PredictionResult
    from conformal_engine import ConformalEngine, extract_temperature

    # Get temperature from existing pipeline
    T = extract_temperature(model, cal_loader, alpha=0.05)

    # Build engine
    score_fn = make_score_function('raps', k_reg=5, lambda_reg=0.01)
    engine = ConformalEngine(score_fn, alpha=0.05, temperature=T)

    # Calibrate on cal set, evaluate on test set
    engine.calibrate(cal_logits, cal_labels)
    result = engine.evaluate(test_logits, test_labels)

    # result.prediction_sets  — List[np.ndarray], per-sample
    # result.set_sizes        — np.ndarray (n_test,)
    # result.covered          — np.ndarray (n_test,) bool
"""

import numpy as np
from math import ceil
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Tuple

import torch
import torch.utils.data as tdata
from scipy.special import softmax

from score_functions import BaseScoreFunction, PredictionResult, make_score_function

def extract_temperature(
    model: torch.nn.Module,
    cal_logits_dataset: tdata.TensorDataset,
    alpha: float = 0.05,
    batch_size: int = 32,
) -> float:
    """
    Extract Platt-scaled temperature T from the existing ConformalModelLogits.

    Instantiates a ConformalModelLogits with the given calibration data,
    then reads off the learned temperature.  This ensures our new pipeline
    uses the exact same T as the original code.

    Args:
        model:              the base model (unused for logit-based calibration,
                            but required by ConformalModelLogits API).
        cal_logits_dataset: TensorDataset of (logits, labels) from
                            get_tta_logits_dataset().
        alpha:              coverage level.
        batch_size:         batch size for the calibration loader.

    Returns:
        T: the learned Platt scaling temperature (float).
    """
    from conformal import ConformalModelLogits

    cal_loader = tdata.DataLoader(
        cal_logits_dataset, batch_size=batch_size, shuffle=False, pin_memory=True
    )

    # Build existing conformal model (this runs Platt scaling + RAPS calibration)
    cmodel = ConformalModelLogits(
        model, cal_loader, alpha=alpha,
        randomized=True, allow_zero_sets=False,
    )

    T = cmodel.T.item()
    return T


def extract_temperature_and_qhat(
    model: torch.nn.Module,
    cal_logits_dataset: tdata.TensorDataset,
    alpha: float = 0.05,
    batch_size: int = 32,
) -> Tuple[float, float, np.ndarray]:
    """
    Extract T, Qhat, and penalties from existing ConformalModelLogits.

    Useful for the RAPS consistency check — we need the exact same
    T, Qhat, and penalty array to reproduce the old pipeline's results.

    Returns:
        (T, Qhat, penalties) where penalties has shape (1, K).
    """
    from conformal import ConformalModelLogits

    cal_loader = tdata.DataLoader(
        cal_logits_dataset, batch_size=batch_size, shuffle=False, pin_memory=True
    )

    cmodel = ConformalModelLogits(
        model, cal_loader, alpha=alpha,
        randomized=True, allow_zero_sets=False,
    )

    T = cmodel.T.item()
    Qhat = cmodel.Qhat
    penalties = cmodel.penalties.copy()  # (1, K) numpy array

    return T, Qhat, penalties

@dataclass
class CalibrationInfo:
    """Stores calibration state for inspection / serialization."""
    qhat: float
    n_cal: int
    alpha: float
    temperature: float
    quantile_level: float           # ⌈(n+1)(1-α)⌉ / n
    cal_scores_sorted: np.ndarray   # sorted calibration scores (for diagnostics)


class ConformalEngine:
    """
    Score-agnostic conformal prediction engine.

    Workflow:
        1. engine = ConformalEngine(score_fn, alpha, temperature)
        2. engine.calibrate(cal_logits, cal_labels)
        3. result = engine.evaluate(test_logits, test_labels)

    The engine converts logits → softmax(logits / T) internally,
    then delegates all scoring to the provided BaseScoreFunction.
    """

    def __init__(
        self,
        score_fn: BaseScoreFunction,
        alpha: float,
        temperature: float = 1.0,
    ):
        """
        Args:
            score_fn:    instance of THRScore, APSScore, or RAPSScore.
            alpha:       miscoverage level (e.g. 0.05 for 95% coverage).
            temperature: Platt scaling temperature (from extract_temperature).
        """
        self.score_fn = score_fn
        self.alpha = alpha
        self.temperature = temperature

        # Set after calibrate()
        self._qhat: Optional[float] = None
        self._calibration_info: Optional[CalibrationInfo] = None

    @property
    def qhat(self) -> float:
        if self._qhat is None:
            raise RuntimeError("Must call calibrate() before accessing qhat.")
        return self._qhat

    @property
    def calibration_info(self) -> CalibrationInfo:
        if self._calibration_info is None:
            raise RuntimeError("Must call calibrate() before accessing calibration_info.")
        return self._calibration_info



    def _logits_to_probs(self, logits: np.ndarray) -> np.ndarray:
        """
        Apply temperature scaling and softmax.

        Args:
            logits: (n, K) raw or TTA-aggregated logits.

        Returns:
            probs: (n, K) softmax probabilities.
        """
        return softmax(logits / self.temperature, axis=1)

    def _extract_numpy(
        self, dataset: tdata.TensorDataset
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract all logits and labels from a TensorDataset as numpy arrays.

        Handles both:
          - TensorDataset directly (fast path)
          - Any Dataset via iteration (slow path, for Subsets etc.)
        """
        if isinstance(dataset, tdata.TensorDataset):
            logits = dataset.tensors[0].numpy()
            labels = dataset.tensors[1].numpy().astype(int)
            return logits, labels

        loader = tdata.DataLoader(dataset, batch_size=256, shuffle=False)
        logits_list, labels_list = [], []
        for lg, lb in loader:
            logits_list.append(lg.numpy())
            labels_list.append(lb.numpy())
        return np.concatenate(logits_list), np.concatenate(labels_list).astype(int)


    def calibrate(
        self,
        cal_logits: np.ndarray,
        cal_labels: np.ndarray,
    ) -> float:
        """
        Calibrate q̂ from the calibration set.

        Finite-sample guarantee:
            q̂ = the ⌈(n+1)(1-α)⌉-th smallest calibration score
            which ensures P(Y ∈ C(X)) ≥ 1−α for exchangeable data.

        Args:
            cal_logits: (n_cal, K) logits.
            cal_labels: (n_cal,) int true labels.

        Returns:
            qhat: the calibrated quantile.
        """
        n = len(cal_labels)
        assert cal_logits.shape[0] == n, \
            f"Logit/label mismatch: {cal_logits.shape[0]} vs {n}"

        # Convert logits → probs with temperature
        cal_probs = self._logits_to_probs(cal_logits)

        # Compute calibration scores
        scores = self.score_fn.calibration_scores(cal_probs, cal_labels)

        # Finite-sample quantile level
        # q_level_index is 1-indexed: the ⌈(n+1)(1-α)⌉-th order statistic
        q_level_index = int(ceil((n + 1) * (1 - self.alpha)))
        q_level_index = min(q_level_index, n)  # cap at n

        # Sort and pick the quantile (0-indexed → q_level_index - 1)
        sorted_scores = np.sort(scores)
        self._qhat = sorted_scores[q_level_index - 1]

        # Quantile level as a fraction (for diagnostics)
        quantile_level = q_level_index / n

        self._calibration_info = CalibrationInfo(
            qhat=self._qhat,
            n_cal=n,
            alpha=self.alpha,
            temperature=self.temperature,
            quantile_level=quantile_level,
            cal_scores_sorted=sorted_scores,
        )

        return self._qhat

    def calibrate_from_dataset(
        self,
        cal_dataset: tdata.TensorDataset,
    ) -> float:
        """calibrate directly from a TensorDataset."""
        cal_logits, cal_labels = self._extract_numpy(cal_dataset)
        return self.calibrate(cal_logits, cal_labels)


    def predict(self, test_logits: np.ndarray) -> PredictionResult:
        """
        Form prediction sets for test samples.

        Args:
            test_logits: (n_test, K) logits.

        Returns:
            PredictionResult with prediction_sets and set_sizes.
            The `covered` field is NOT filled (all zeros).
        """
        test_probs = self._logits_to_probs(test_logits)
        return self.score_fn.predict(test_probs, self.qhat)

    def evaluate(
        self,
        test_logits: np.ndarray,
        test_labels: np.ndarray,
    ) -> PredictionResult:
        """
        Form prediction sets and compute per-sample coverage.

        Args:
            test_logits: (n_test, K) logits.
            test_labels: (n_test,) int true labels.

        Returns:
            PredictionResult with all fields filled, including `covered`.
        """
        test_probs = self._logits_to_probs(test_logits)
        return self.score_fn.evaluate(test_probs, test_labels, self.qhat)

    def evaluate_from_dataset(
        self,
        test_dataset: tdata.TensorDataset,
    ) -> PredictionResult:
        """Convenience: evaluate directly from a TensorDataset."""
        test_logits, test_labels = self._extract_numpy(test_dataset)
        return self.evaluate(test_logits, test_labels)


    def summary(self, result: PredictionResult) -> Dict[str, Any]:
        """
        Compute summary statistics from an evaluation result.

        Returns dict with:
            marginal_coverage, mean_set_size, median_set_size,
            std_set_size, min_set_size, max_set_size, qhat, alpha,
            temperature, score_function, n_test
        """
        return {
            "score_function": self.score_fn.name,
            "alpha": self.alpha,
            "temperature": self.temperature,
            "qhat": self.qhat,
            "n_test": len(result.set_sizes),
            "marginal_coverage": float(result.covered.mean()),
            "mean_set_size": float(result.set_sizes.mean()),
            "median_set_size": float(np.median(result.set_sizes)),
            "std_set_size": float(result.set_sizes.std()),
            "min_set_size": int(result.set_sizes.min()),
            "max_set_size": int(result.set_sizes.max()),
        }


def evaluate_all_scores(
    cal_logits: np.ndarray,
    cal_labels: np.ndarray,
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    alpha: float,
    temperature: float,
    score_names: list = ("thr", "aps", "raps"),
    k_reg: int = 5,
    lambda_reg: float = 0.01,
    randomized: bool = True,
    allow_zero_sets: bool = False,
) -> Dict[str, Tuple[PredictionResult, Dict[str, Any]]]:
    """
    Run calibration + evaluation for multiple score functions on the
    same logits.  Shared probs computation, separate scoring.

    Returns:
        dict mapping score_name -> (PredictionResult, summary_dict)
    """
    results = {}

    for name in score_names:
        score_fn = make_score_function(
            name,
            randomized=randomized,
            allow_zero_sets=allow_zero_sets,
            k_reg=k_reg,
            lambda_reg=lambda_reg,
        )
        engine = ConformalEngine(score_fn, alpha=alpha, temperature=temperature)
        engine.calibrate(cal_logits, cal_labels)
        result = engine.evaluate(test_logits, test_labels)
        summary = engine.summary(result)

        results[name] = (result, summary)

    return results


def raps_consistency_check(
    model: torch.nn.Module,
    cal_logits_dataset: tdata.TensorDataset,
    test_logits_dataset: tdata.TensorDataset,
    alpha: float = 0.05,
    batch_size: int = 32,
    tolerance: float = 0.02,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Args:
        model:               base model (needed by ConformalModelLogits API).
        cal_logits_dataset:  TensorDataset (logits, labels) for calibration.
        test_logits_dataset: TensorDataset (logits, labels) for testing.
        alpha:               miscoverage level.
        batch_size:          batch size for loaders.
        tolerance:           maximum allowed difference in coverage and set size.
        verbose:             print detailed comparison.

    Returns:
        dict with:
            'match':              bool — True if both metrics within tolerance.
            'old_coverage':       float
            'new_coverage':       float
            'old_mean_size':      float
            'new_mean_size':      float
            'coverage_diff':      float (absolute)
            'size_diff':          float (absolute)
            'old_T':              float
            'new_T':              float (same, by construction)
            'old_Qhat':           float
            'new_qhat':           float
            'old_penalties_kreg': int  — inferred k_reg from old penalties
    """
    from conformal import ConformalModelLogits
    from utils import validate

    if verbose:
        print("=" * 70)
        print("RAPS CONSISTENCY CHECK")
        print("=" * 70)
        print("\n[OLD] Running existing ConformalModelLogits pipeline...")

    cal_loader = tdata.DataLoader(
        cal_logits_dataset, batch_size=batch_size, shuffle=False, pin_memory=True
    )
    test_loader = tdata.DataLoader(
        test_logits_dataset, batch_size=batch_size, shuffle=False, pin_memory=True
    )

    cmodel_old = ConformalModelLogits(
        model, cal_loader, alpha=alpha,
        randomized=False,           # deterministic for comparison
        allow_zero_sets=False,
    )

    old_T = cmodel_old.T.item()
    old_Qhat = cmodel_old.Qhat
    old_penalties = cmodel_old.penalties.copy()   # (1, K)

    # Infer k_reg and lambda from old penalties
    nonzero = np.where(old_penalties[0] > 0)[0]
    if len(nonzero) > 0:
        old_kreg = int(nonzero[0])
        old_lambda = float(old_penalties[0, nonzero[0]])
    else:
        old_kreg = old_penalties.shape[1]
        old_lambda = 0.0

    if verbose:
        print(f"  T = {old_T:.6f}")
        print(f"  Qhat = {old_Qhat:.6f}")
        print(f"  k_reg = {old_kreg}, lambda = {old_lambda:.6f}")

    # Re-create loaders (ConformalModelLogits may have consumed them)
    test_loader = tdata.DataLoader(
        test_logits_dataset, batch_size=batch_size, shuffle=False, pin_memory=True
    )

    top1, top5, old_coverage, old_size = validate(
        test_loader, cmodel_old, print_bool=False
    )

    if verbose:
        print(f"  Coverage = {old_coverage:.6f}")
        print(f"  Mean set size = {old_size:.6f}")

    if verbose:
        print(f"\n[NEW] Running ConformalEngine pipeline...")

    score_fn = make_score_function(
        "raps",
        randomized=False,           # deterministic for comparison
        allow_zero_sets=False,
        k_reg=old_kreg,
        lambda_reg=old_lambda,
    )

    engine = ConformalEngine(score_fn, alpha=alpha, temperature=old_T)

    # Extract numpy arrays
    cal_logits = cal_logits_dataset.tensors[0].numpy()
    cal_labels = cal_logits_dataset.tensors[1].numpy().astype(int)
    test_logits = test_logits_dataset.tensors[0].numpy()
    test_labels = test_logits_dataset.tensors[1].numpy().astype(int)

    new_qhat = engine.calibrate(cal_logits, cal_labels)
    result = engine.evaluate(test_logits, test_labels)

    new_coverage = float(result.covered.mean())
    new_size = float(result.set_sizes.mean())

    if verbose:
        print(f"  T = {engine.temperature:.6f}")
        print(f"  qhat = {new_qhat:.6f}")
        print(f"  Coverage = {new_coverage:.6f}")
        print(f"  Mean set size = {new_size:.6f}")

    coverage_diff = abs(old_coverage - new_coverage)
    size_diff = abs(old_size - new_size)
    qhat_diff = abs(old_Qhat - new_qhat)

    coverage_ok = coverage_diff <= tolerance
    size_ok = size_diff <= tolerance
    match = coverage_ok and size_ok

    if verbose:
        print(f"\n{'=' * 70}")
        print("COMPARISON")
        print(f"{'=' * 70}")
        print(f"  {'Metric':<20} {'Old':>12} {'New':>12} {'Diff':>12} {'OK?':>6}")
        print(f"  {'-' * 62}")
        print(f"  {'Qhat':<20} {old_Qhat:>12.6f} {new_qhat:>12.6f} "
              f"{qhat_diff:>12.6f} {'✓' if qhat_diff < 0.01 else '✗':>6}")
        print(f"  {'Coverage':<20} {old_coverage:>12.6f} {new_coverage:>12.6f} "
              f"{coverage_diff:>12.6f} {'✓' if coverage_ok else '✗':>6}")
        print(f"  {'Mean set size':<20} {old_size:>12.6f} {new_size:>12.6f} "
              f"{size_diff:>12.6f} {'✓' if size_ok else '✗':>6}")
        print(f"\n  Overall: {'✓ PASS' if match else '✗ FAIL'} (tolerance={tolerance})")

        if not match:
            print(f"\n  ⚠ Mismatch detected. Possible causes:")
            if qhat_diff >= 0.01:
                print(f"    - Qhat differs by {qhat_diff:.6f}.")
                print(f"      Old pipeline uses interpolation='higher', check that new")
                print(f"      pipeline's ceil((n+1)(1-alpha)) gives the same index.")
                print(f"      Also: old pipeline may use pct_paramtune split (30%)")
                print(f"      for RAPS parameter tuning, reducing effective cal set.")
            if coverage_diff > tolerance or size_diff > tolerance:
                print(f"    - Randomization mismatch (both set to randomized=False)")
                print(f"    - Different RAPS params: old k_reg={old_kreg}, λ={old_lambda}")
                print(f"    - Old pipeline's pct_paramtune reduces calibration set size")
                print(f"      by ~30%, which changes both Qhat and final coverage.")

        print(f"{'=' * 70}\n")

        if not match:
            print("  NOTE: Small differences are EXPECTED because:")
            print("    1. ConformalModelLogits uses pct_paramtune=0.3, splitting off 30%")
            print("       of the calibration data for RAPS parameter tuning (k_reg, λ).")
            print("       Our new pipeline uses ALL calibration data with fixed k_reg=5,")
            print("       λ=0.01, so the effective calibration set sizes differ.")
            print("    2. The quantile index formula may give different results at")
            print("       different n (old n ≈ 0.7 * n_cal, new n = n_cal).")
            print()
            print("  If Qhat differs but the direction is consistent, this is fine.")
            print("  Run raps_consistency_check_strict() to bypass parameter tuning.\n")

    return {
        "match": match,
        "old_coverage": old_coverage,
        "new_coverage": new_coverage,
        "old_mean_size": old_size,
        "new_mean_size": new_size,
        "coverage_diff": coverage_diff,
        "size_diff": size_diff,
        "old_T": old_T,
        "new_T": engine.temperature,
        "old_Qhat": old_Qhat,
        "new_qhat": new_qhat,
        "qhat_diff": qhat_diff,
        "old_penalties_kreg": old_kreg,
        "old_penalties_lambda": old_lambda,
    }


def raps_consistency_check_strict(
    cal_logits_dataset: tdata.TensorDataset,
    test_logits_dataset: tdata.TensorDataset,
    temperature: float,
    qhat: float,
    k_reg: int,
    lambda_reg: float,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Strict consistency check: given EXACT T, Qhat, k_reg, lambda from the
    old pipeline, verify that the new pipeline produces identical prediction
    sets (in non-randomized mode).

    This bypasses all parameter-tuning differences. If this fails,
    there is a genuine bug in score_functions.py or conformal_engine.py.

    Usage:
        # First extract old params:
        T, Qhat, penalties = extract_temperature_and_qhat(model, cal_dataset, alpha)
        # Then run strict check with those exact params:
        result = raps_consistency_check_strict(
            cal_dataset, test_dataset,
            temperature=T, qhat=Qhat,
            k_reg=..., lambda_reg=...
        )

    Args:
        cal_logits_dataset:  calibration TensorDataset (logits, labels).
        test_logits_dataset: test TensorDataset (logits, labels).
        temperature:         exact T from old pipeline.
        qhat:                exact Qhat from old pipeline.
        k_reg:               exact k_reg from old pipeline.
        lambda_reg:          exact lambda from old pipeline.
        verbose:             print results.

    Returns:
        dict with match status and per-sample comparison.
    """
    from conformal import gcq
    from utils import sort_sum

    # Extract test data
    test_logits = test_logits_dataset.tensors[0].numpy()
    test_labels = test_logits_dataset.tensors[1].numpy().astype(int)
    n_test, K = test_logits.shape

    probs = softmax(test_logits / temperature, axis=1)

    penalties_old = np.zeros((1, K))
    if k_reg < K:
        penalties_old[0, k_reg:] = lambda_reg

    I, ordered, cumsum = sort_sum(probs)
    old_sets = gcq(
        probs, qhat, I=I, ordered=ordered, cumsum=cumsum,
        penalties=penalties_old, randomized=False, allow_zero_sets=False
    )
    old_sizes = np.array([len(s) for s in old_sets])

    score_fn = make_score_function(
        "raps", randomized=False, allow_zero_sets=False,
        k_reg=k_reg, lambda_reg=lambda_reg,
    )
    engine = ConformalEngine(score_fn, alpha=0.05, temperature=temperature)
    engine._qhat = qhat
    result = engine.predict(test_logits)

    new_sizes = result.set_sizes

    size_match = np.array_equal(old_sizes, new_sizes)
    mismatches = np.where(old_sizes != new_sizes)[0]
    n_mismatch = len(mismatches)

    content_mismatches = []
    for idx in mismatches[:10]:
        old_s = set(old_sets[idx].tolist())
        new_s = set(result.prediction_sets[idx].tolist())
        content_mismatches.append({
            "index": int(idx),
            "old_size": int(old_sizes[idx]),
            "new_size": int(new_sizes[idx]),
            "old_only": sorted(old_s - new_s),
            "new_only": sorted(new_s - old_s),
        })

    if verbose:
        print("=" * 70)
        print("STRICT RAPS CONSISTENCY CHECK (same T, Qhat, k_reg, λ)")
        print("=" * 70)
        print(f"  Test samples:  {n_test}")
        print(f"  T = {temperature:.6f}, Qhat = {qhat:.6f}")
        print(f"  k_reg = {k_reg}, λ = {lambda_reg}")
        print(f"  Size matches:  {n_test - n_mismatch}/{n_test}")
        print(f"  Mismatches:    {n_mismatch}")

        if n_mismatch > 0:
            print(f"\n  First {min(10, n_mismatch)} mismatches:")
            for m in content_mismatches:
                print(f"    Sample {m['index']}: "
                      f"old_size={m['old_size']}, new_size={m['new_size']}, "
                      f"old_only={m['old_only']}, new_only={m['new_only']}")

        print(f"\n  Result: {'✓ PASS' if size_match else '✗ FAIL'}")
        print("=" * 70 + "\n")

    return {
        "match": size_match,
        "n_test": n_test,
        "n_mismatch": n_mismatch,
        "mismatch_indices": mismatches,
        "content_mismatches": content_mismatches,
        "old_sizes": old_sizes,
        "new_sizes": new_sizes,
    }
