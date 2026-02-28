"""
score_functions.py — Non-conformity score functions for conformal prediction.

  - THR (Threshold / LAC): s(x,y) = 1 - p(y|x)
  - APS (Adaptive Prediction Sets): cumulative sorted softmax until true class
  - RAPS (Regularized APS): APS + λ·max(0, rank - k_reg) penalty

All functions operate on numpy arrays of softmax probabilities.
Temperature scaling is handled externally (by ConformalEngine).

Mathematical references:
  - THR: Sadinle, Lei, Wasserman (2019)
  - APS: Romano, Sesia, Candès (2020)
  - RAPS: Angelopoulos, Bates, Malik, Jordan (2021)
"""

import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class PredictionResult:
    """Per-sample prediction output from a score function."""
    prediction_sets: List[np.ndarray]   # list of 1-D arrays of class indices
    set_sizes: np.ndarray               # (n,) int array
    covered: np.ndarray                 # (n,) bool array — filled by evaluate()

    # Optional: raw scores used during calibration (useful for diagnostics)
    calibration_scores: Optional[np.ndarray] = field(default=None, repr=False)


class BaseScoreFunction(ABC):
    """
    Abstract base for non-conformity score functions.

    Every subclass must implement:
      - calibration_scores(probs, labels) -> (n,) float array
      - predict(probs, qhat)              -> PredictionResult

    Convention:
      - Lower scores = more conforming (true label is "easy" for the model).
      - Prediction set: include class c if score(x, c) <= qhat.
      - Calibration uses randomized scores (tie-breaking) when self.randomized=True.
      - Prediction uses randomized set construction when self.randomized=True.
    """

    def __init__(self, randomized: bool = True, allow_zero_sets: bool = False):
        self.randomized = randomized
        self.allow_zero_sets = allow_zero_sets


    @abstractmethod
    def calibration_scores(self, probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """
        Compute non-conformity scores for calibration samples.

        Args:
            probs:  softmax probabilities, shape (n, K).
            labels: true class indices, shape (n,) int.

        Returns:
            scores: shape (n,) float — one score per sample.
        """

    @abstractmethod
    def predict(self, probs: np.ndarray, qhat: float) -> PredictionResult:
        """
        Form prediction sets given the calibrated quantile q̂.

        Args:
            probs: softmax probabilities, shape (n, K).
            qhat:  calibrated quantile threshold.

        Returns:
            PredictionResult (covered array left as zeros; fill via evaluate()).
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier string, e.g. 'thr', 'aps', 'raps'."""


    def evaluate(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        qhat: float,
    ) -> PredictionResult:
        """Predict, then fill the `covered` field from true labels."""
        result = self.predict(probs, qhat)
        n = len(labels)
        covered = np.zeros(n, dtype=bool)
        for i in range(n):
            covered[i] = labels[i] in result.prediction_sets[i]
        result.covered = covered
        return result

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"randomized={self.randomized}, "
            f"allow_zero_sets={self.allow_zero_sets})"
        )


class THRScore(BaseScoreFunction):
    """
    Threshold score (a.k.a. LAC).

    Calibration score:
        s(x, y) = 1 − p(y | x)

    Prediction set:
        C(x) = { y : p(y | x) ≥ 1 − q̂ }

    This is the simplest score — no sorting, no accumulation.
    Randomization is not applicable (scores are continuous in practice),
    but we include an optional uniform perturbation for consistency.
    """

    @property
    def name(self) -> str:
        return "thr"

    def calibration_scores(self, probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
        n = probs.shape[0]
        scores = 1.0 - probs[np.arange(n), labels]

        if self.randomized:
            # Add small uniform noise to break ties (rare for softmax outputs)
            # s_rand = s - U * p(y|x)  is one convention, but for THR the
            # standard practice is no randomization.  We keep a tiny jitter
            # only to be safe against exact-tie pathologies.
            scores = scores - np.random.uniform(0, 1, size=n) * 1e-8

        return scores

    def predict(self, probs: np.ndarray, qhat: float) -> PredictionResult:
        """Include class c if 1 - p(c|x) <= qhat, i.e. p(c|x) >= 1 - qhat."""
        n, K = probs.shape
        threshold = 1.0 - qhat  # minimum probability for inclusion

        prediction_sets: List[np.ndarray] = []
        set_sizes = np.zeros(n, dtype=int)

        for i in range(n):
            included = np.where(probs[i] >= threshold)[0]
            if not self.allow_zero_sets and len(included) == 0:
                # Fallback: include the argmax class
                included = np.array([np.argmax(probs[i])])
            prediction_sets.append(included)
            set_sizes[i] = len(included)

        return PredictionResult(
            prediction_sets=prediction_sets,
            set_sizes=set_sizes,
            covered=np.zeros(n, dtype=bool),  # filled by evaluate()
        )

class APSScore(BaseScoreFunction):
    """
    Adaptive Prediction Sets score (Romano, Sesia, Candès 2020).

    Calibration score (randomized):
        Sort p(·|x) descending as π₁ ≥ π₂ ≥ … ≥ π_K.
        Let r = rank of true label y (0-indexed in the sorted order).
        s(x, y) = Σ_{j=0}^{r−1} π_j  +  U · π_r       (r > 0)
        s(x, y) = U · π₀                                 (r = 0, allow_zero_sets)
        s(x, y) = π₀                                     (r = 0, !allow_zero_sets)

    Calibration score (non-randomized):
        s(x, y) = Σ_{j=0}^{r} π_j

    Prediction set:
        Greedily include classes in descending probability order until
        the cumulative score exceeds q̂.  Randomization may shrink the
        set by 1 at the boundary.
    """

    @property
    def name(self) -> str:
        return "aps"

    def _compute_sorted_order(self, probs: np.ndarray):
        """
        Pre-compute sorted indices, sorted probs, cumsum, and rank matrix.

        Returns:
            sorted_indices: (n, K) int — class index at each rank position
            sorted_probs:   (n, K) float — probabilities in descending order
            cumsum:         (n, K) float — cumulative sum of sorted probs
            rank_of_class:  (n, K) int — rank_of_class[i, c] = rank of class c
                            in sample i's sorted order (0-indexed)
        """
        # Sort descending
        sorted_indices = np.argsort(-probs, axis=1)                 # (n, K)
        sorted_probs = np.take_along_axis(probs, sorted_indices, axis=1)  # (n, K)
        cumsum = np.cumsum(sorted_probs, axis=1)                    # (n, K)

        # Inverse permutation: rank_of_class[i, c] = position of class c
        # in sample i's descending sort.
        rank_of_class = np.argsort(sorted_indices, axis=1)          # (n, K)

        return sorted_indices, sorted_probs, cumsum, rank_of_class

    def _penalty_cumsum(self, n: int, K: int) -> np.ndarray:
        """
        Cumulative penalty array. For base APS this is all zeros.
        Overridden by RAPSScore to add regularization.

        Returns:
            penalties_cumsum: (1, K) or (n, K) float array.
        """
        return np.zeros((1, K), dtype=np.float64)

    def calibration_scores(self, probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
        n, K = probs.shape
        sorted_indices, sorted_probs, cumsum, rank_of_class = \
            self._compute_sorted_order(probs)

        # Rank of the true label for each sample (0-indexed)
        true_ranks = rank_of_class[np.arange(n), labels]       # (n,)

        # Penalty contribution (zero for APS, non-zero for RAPS)
        pen_cumsum = self._penalty_cumsum(n, K)                 # (1, K) or (n, K)
        # Broadcast-safe: index into the rank dimension
        if pen_cumsum.shape[0] == 1:
            penalties_at_rank = pen_cumsum[0, true_ranks]       # (n,)
        else:
            penalties_at_rank = pen_cumsum[np.arange(n), true_ranks]

        if self.randomized:
            U = np.random.uniform(0, 1, size=n)
            scores = np.empty(n, dtype=np.float64)

            # Case 1: true label is at rank 0 (top prediction)
            at_rank0 = true_ranks == 0
            if self.allow_zero_sets:
                scores[at_rank0] = (
                    U[at_rank0] * sorted_probs[at_rank0, 0]
                    + penalties_at_rank[at_rank0]
                )
            else:
                # No randomization when rank=0 and we forbid empty sets,
                # because randomizing could make the score < any q̂ and
                # result in the true label being excluded.
                scores[at_rank0] = (
                    sorted_probs[at_rank0, 0]
                    + penalties_at_rank[at_rank0]
                )

            # Case 2: true label at rank > 0
            at_rankgt0 = ~at_rank0
            r = true_ranks[at_rankgt0]
            idx = np.where(at_rankgt0)[0]

            # cumsum up to rank r-1 (i.e. sum of probs above the true label)
            prev_cumsum = cumsum[idx, r - 1]
            # Probability at the true label's rank
            prob_at_rank = sorted_probs[idx, r]

            scores[at_rankgt0] = (
                prev_cumsum
                + U[at_rankgt0] * prob_at_rank
                + penalties_at_rank[at_rankgt0]
            )
        else:
            # Non-randomized: full cumsum up to and including the true label
            scores = cumsum[np.arange(n), true_ranks] + penalties_at_rank

        return scores


    def predict(self, probs: np.ndarray, qhat: float) -> PredictionResult:
        n, K = probs.shape
        sorted_indices, sorted_probs, cumsum, _ = self._compute_sorted_order(probs)
        pen_cumsum = self._penalty_cumsum(n, K)                 # (1, K) or (n, K)

        # Effective cumulative score at each rank position
        # effective[i, r] = cumsum[i, r] + penalty_cumsum[r]
        if pen_cumsum.shape[0] == 1:
            effective = cumsum + pen_cumsum                     # broadcast (n, K)
        else:
            effective = cumsum + pen_cumsum

        # Base set size: smallest L such that effective[:, L-1] > qhat
        # Equivalently: count how many positions satisfy effective <= qhat, then +1.
        sizes_base = (effective <= qhat).sum(axis=1) + 1        # (n,) — values in [1, K+1]
        sizes_base = np.minimum(sizes_base, K)                  # cap at K

        if self.randomized:
            # Compute the probability V of including the marginal (last) class.
            # V_i = (qhat - effective_before_last - penalty_at_last) / prob_at_last
            #     = (qhat - cumsum[L-2] - pen[L-1]) / sorted_probs[L-1]
            #
            # Using the identity from gcq in conformal.py:
            # V = (qhat - (cumsum[L-1] - ordered[L-1]) - pen[L-1]) / ordered[L-1]
            #   = (qhat - cumsum[L-2] - pen[L-1]) / ordered[L-1]    (for L >= 2)
            V = np.zeros(n, dtype=np.float64)
            for i in range(n):
                L = sizes_base[i]           # 1-based size -> last included rank = L-1 (0-indexed)
                r = L - 1                   # 0-indexed rank of the marginal class
                prob_r = sorted_probs[i, r]
                pen_r = pen_cumsum[0, r] if pen_cumsum.shape[0] == 1 else pen_cumsum[i, r]

                if prob_r > 0:
                    # cumsum[r] - prob_r = cumsum[r-1] (or 0 if r==0)
                    V[i] = (qhat - (cumsum[i, r] - prob_r) - pen_r) / prob_r
                    V[i] = np.clip(V[i], 0.0, 1.0)
                else:
                    V[i] = 0.0  # zero-prob class: never randomly exclude

            # With probability (1 - V), exclude the marginal class
            exclude = np.random.uniform(0, 1, size=n) >= V
            sizes = sizes_base - exclude.astype(int)
        else:
            sizes = sizes_base.copy()

        # Handle qhat == 1.0 edge case (alpha=0 → predict everything)
        if qhat >= 1.0:
            sizes[:] = K

        # Enforce no-empty-set constraint
        if not self.allow_zero_sets:
            sizes = np.maximum(sizes, 1)

        # Build prediction sets from sorted indices
        prediction_sets: List[np.ndarray] = []
        for i in range(n):
            s = int(sizes[i])
            prediction_sets.append(sorted_indices[i, :s].copy())

        return PredictionResult(
            prediction_sets=prediction_sets,
            set_sizes=sizes.astype(int),
            covered=np.zeros(n, dtype=bool),
        )


class RAPSScore(APSScore):
    """
    RAPS score (Angelopoulos, Bates, Malik, Jordan 2021).

    Same as APS but adds a regularization penalty that discourages
    large prediction sets:

        s(x, y) = s_APS(x, y)  +  λ · max(0, rank(y) − k_reg)

    where rank(y) is the 1-indexed rank of y in descending probability order.

    In terms of 0-indexed rank r:
        penalty_cumsum[r] = λ · max(0, r − k_reg + 1)

    Parameters:
        k_reg:      regularization starts after the k_reg-th most probable class.
        lambda_reg: regularization strength.
    """

    def __init__(
        self,
        k_reg: int = 5,
        lambda_reg: float = 0.01,
        randomized: bool = True,
        allow_zero_sets: bool = False,
    ):
        super().__init__(randomized=randomized, allow_zero_sets=allow_zero_sets)
        self.k_reg = k_reg
        self.lambda_reg = lambda_reg

    @property
    def name(self) -> str:
        return "raps"

    def _penalty_cumsum(self, n: int, K: int) -> np.ndarray:
        """
        Build the cumulative penalty array for RAPS.

        penalties[r] = λ  if r >= k_reg  else 0     (0-indexed)
        penalties_cumsum[r] = λ · max(0, r - k_reg + 1)

        Returns:
            Shape (1, K) — same for all samples, broadcast over batch.
        """
        penalties = np.zeros(K, dtype=np.float64)
        if self.k_reg < K:
            penalties[self.k_reg:] = self.lambda_reg
        return np.cumsum(penalties).reshape(1, K)

    def __repr__(self) -> str:
        return (
            f"RAPSScore(k_reg={self.k_reg}, lambda_reg={self.lambda_reg}, "
            f"randomized={self.randomized}, allow_zero_sets={self.allow_zero_sets})"
        )

def make_score_function(
    name: str,
    randomized: bool = True,
    allow_zero_sets: bool = False,
    k_reg: int = 5,
    lambda_reg: float = 0.01,
) -> BaseScoreFunction:
    """
    Create a score function by name.

    Args:
        name: one of 'thr', 'aps', 'raps' (case-insensitive).
        randomized: use randomized tie-breaking.
        allow_zero_sets: allow empty prediction sets.
        k_reg: RAPS regularization start rank (only used for 'raps').
        lambda_reg: RAPS regularization strength (only used for 'raps').

    Returns:
        An instance of the corresponding score function class.
    """
    name_lower = name.strip().lower()

    if name_lower == "thr":
        return THRScore(randomized=randomized, allow_zero_sets=allow_zero_sets)
    elif name_lower == "aps":
        return APSScore(randomized=randomized, allow_zero_sets=allow_zero_sets)
    elif name_lower == "raps":
        return RAPSScore(
            k_reg=k_reg,
            lambda_reg=lambda_reg,
            randomized=randomized,
            allow_zero_sets=allow_zero_sets,
        )
    else:
        raise ValueError(
            f"Unknown score function: '{name}'. Choose from: thr, aps, raps."
        )


def scores_all_classes(
    probs: np.ndarray,
    score_fn: BaseScoreFunction,
) -> np.ndarray:
    """
    Compute the non-conformity score for EVERY class as if it were the
    true label.  Useful for understanding score distributions.

    Args:
        probs:    (n, K) softmax probabilities.
        score_fn: a score function instance.

    Returns:
        scores: (n, K) — scores[i, c] = score if class c were the true label
                for sample i.  Computed WITHOUT randomization.

    Note:
        This is intentionally non-randomized so the output is deterministic
        and interpretable.  For calibration, always use score_fn.calibration_scores().
    """
    n, K = probs.shape
    scores = np.empty((n, K), dtype=np.float64)

    if isinstance(score_fn, THRScore):
        # s(x, c) = 1 - p(c|x)
        scores = 1.0 - probs

    elif isinstance(score_fn, (APSScore, RAPSScore)):
        sorted_indices = np.argsort(-probs, axis=1)
        sorted_probs = np.take_along_axis(probs, sorted_indices, axis=1)
        cumsum = np.cumsum(sorted_probs, axis=1)
        rank_of_class = np.argsort(sorted_indices, axis=1)

        # Penalty cumsum
        pen_cumsum = score_fn._penalty_cumsum(n, K)  # (1, K) or (n, K)

        for i in range(n):
            for c in range(K):
                r = rank_of_class[i, c]
                pen = pen_cumsum[0, r] if pen_cumsum.shape[0] == 1 else pen_cumsum[i, r]
                scores[i, c] = cumsum[i, r] + pen
    else:
        raise TypeError(f"Unsupported score function type: {type(score_fn)}")

    return scores
