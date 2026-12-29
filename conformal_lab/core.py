"""Core split conformal prediction routines.

Implements the finite-sample corrected conformal quantile, split conformal
regression (plain and sigma-normalized), conformal classification with LAC
and APS scores, a Mondrian (class-conditional) classifier, and evaluation
metrics. Pure standard library, no third-party dependencies.

Probability rows are validated leniently: every entry must lie in [0, 1]
and each row must sum to 1 within an absolute tolerance of 1e-3.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

PROB_SUM_TOLERANCE = 1e-3

Interval = Tuple[float, float]


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError(f"alpha must be a number in (0, 1), got {alpha!r}")
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    return float(alpha)


def _as_float_list(values: Iterable[float], name: str) -> List[float]:
    out = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{name} must contain only numbers, got {v!r}")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{name} must contain only finite values, got {v!r}")
        out.append(fv)
    return out


def _validate_paired(a: Sequence, b: Sequence, name_a: str, name_b: str) -> None:
    if len(a) != len(b):
        raise ValueError(
            f"{name_a} and {name_b} have mismatched lengths: "
            f"{len(a)} != {len(b)}"
        )
    if len(a) == 0:
        raise ValueError(f"{name_a} and {name_b} must be non-empty")


def validate_prob_rows(prob_rows: Sequence[Sequence[float]]) -> List[List[float]]:
    """Validate probability rows and return them as lists of floats.

    Each row must be non-empty, all rows must share the same length, every
    entry must lie in [0, 1], and each row must sum to 1 within
    ``PROB_SUM_TOLERANCE`` (1e-3).
    """
    rows = [list(row) for row in prob_rows]
    if not rows:
        raise ValueError("prob_rows must be non-empty")
    width = len(rows[0])
    if width == 0:
        raise ValueError("probability rows must be non-empty")
    cleaned: List[List[float]] = []
    for i, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(
                f"probability row {i} has length {len(row)}, expected {width}"
            )
        vals = _as_float_list(row, f"prob_rows[{i}]")
        for v in vals:
            if v < 0.0 or v > 1.0:
                raise ValueError(
                    f"probabilities must lie in [0, 1], got {v} in row {i}"
                )
        total = sum(vals)
        if abs(total - 1.0) > PROB_SUM_TOLERANCE:
            raise ValueError(
                f"probability row {i} sums to {total}, expected 1 "
                f"within tolerance {PROB_SUM_TOLERANCE}"
            )
        cleaned.append(vals)
    return cleaned


def _validate_labels(labels: Sequence[int], n_rows: int, n_classes: int) -> List[int]:
    labels = list(labels)
    if len(labels) != n_rows:
        raise ValueError(
            f"labels and prob_rows have mismatched lengths: "
            f"{len(labels)} != {n_rows}"
        )
    for lab in labels:
        if isinstance(lab, bool) or not isinstance(lab, int):
            raise ValueError(f"labels must be integer class indices, got {lab!r}")
        if not 0 <= lab < n_classes:
            raise ValueError(
                f"label {lab} out of range for {n_classes} classes"
            )
    return labels


# ---------------------------------------------------------------------------
# Conformal quantile
# ---------------------------------------------------------------------------

def conformal_rank(n: int, alpha: float) -> int:
    """Finite-sample corrected rank: ceil((n + 1) * (1 - alpha)), capped at n."""
    alpha = _validate_alpha(alpha)
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    rank = math.ceil((n + 1) * (1.0 - alpha))
    return max(1, min(rank, n))


def conformal_quantile(scores: Iterable[float], alpha: float) -> float:
    """Return the split-conformal quantile of calibration ``scores``.

    The quantile is the ``ceil((n + 1) * (1 - alpha))``-th smallest score
    (1-indexed), with the rank capped at ``n`` so a value is always returned
    even for very small calibration sets.
    """
    alpha = _validate_alpha(alpha)
    vals = _as_float_list(scores, "scores")
    if not vals:
        raise ValueError("scores must be non-empty")
    vals.sort()
    return vals[conformal_rank(len(vals), alpha) - 1]


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------

class SplitConformalRegressor:
    """Split conformal regressor based on absolute residuals.

    ``calibrate`` stores the conformal quantile ``qhat_`` of the absolute
    residuals; ``predict_interval`` returns ``y_pred +/- qhat_``.

    A sigma-normalized variant (``calibrate_normalized`` /
    ``predict_interval_normalized``) divides residuals by per-point scale
    estimates ``sigma`` so interval width adapts to heteroscedastic noise.
    """

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = _validate_alpha(alpha)
        self.qhat_: float | None = None
        self.qhat_normalized_: float | None = None
        self.n_calibration_: int = 0
        self.n_calibration_normalized_: int = 0

    def calibrate(
        self, y_true: Sequence[float], y_pred: Sequence[float]
    ) -> "SplitConformalRegressor":
        _validate_paired(y_true, y_pred, "y_true", "y_pred")
        yt = _as_float_list(y_true, "y_true")
        yp = _as_float_list(y_pred, "y_pred")
        residuals = [abs(a - b) for a, b in zip(yt, yp)]
        self.qhat_ = conformal_quantile(residuals, self.alpha)
        self.n_calibration_ = len(residuals)
        return self

    def predict_interval(self, y_pred: Sequence[float]) -> List[Interval]:
        if self.qhat_ is None:
            raise RuntimeError("call calibrate() before predict_interval()")
        yp = _as_float_list(y_pred, "y_pred")
        q = self.qhat_
        return [(p - q, p + q) for p in yp]

    def calibrate_normalized(
        self,
        y_true: Sequence[float],
        y_pred: Sequence[float],
        sigma: Sequence[float],
    ) -> "SplitConformalRegressor":
        _validate_paired(y_true, y_pred, "y_true", "y_pred")
        _validate_paired(y_true, sigma, "y_true", "sigma")
        yt = _as_float_list(y_true, "y_true")
        yp = _as_float_list(y_pred, "y_pred")
        sig = _as_float_list(sigma, "sigma")
        for s in sig:
            if s <= 0.0:
                raise ValueError(f"sigma values must be positive, got {s}")
        scores = [abs(a - b) / s for a, b, s in zip(yt, yp, sig)]
        self.qhat_normalized_ = conformal_quantile(scores, self.alpha)
        self.n_calibration_normalized_ = len(scores)
        return self

    def predict_interval_normalized(
        self, y_pred: Sequence[float], sigma: Sequence[float]
    ) -> List[Interval]:
        if self.qhat_normalized_ is None:
            raise RuntimeError(
                "call calibrate_normalized() before predict_interval_normalized()"
            )
        _validate_paired(y_pred, sigma, "y_pred", "sigma")
        yp = _as_float_list(y_pred, "y_pred")
        sig = _as_float_list(sigma, "sigma")
        for s in sig:
            if s <= 0.0:
                raise ValueError(f"sigma values must be positive, got {s}")
        q = self.qhat_normalized_
        return [(p - q * s, p + q * s) for p, s in zip(yp, sig)]


# ---------------------------------------------------------------------------
# Classification scores
# ---------------------------------------------------------------------------

def lac_score(prob_row: Sequence[float], label: int) -> float:
    """Least-ambiguous classifier score: ``1 - p_true``."""
    return 1.0 - prob_row[label]


def aps_score(prob_row: Sequence[float], label: int) -> float:
    """Adaptive prediction set score (deterministic, no randomization).

    Sum of the sorted-descending probabilities up to and including the true
    class. Ties are broken by class index for determinism.
    """
    order = sorted(range(len(prob_row)), key=lambda c: (-prob_row[c], c))
    total = 0.0
    for c in order:
        total += prob_row[c]
        if c == label:
            return total
    raise ValueError(f"label {label} out of range")  # pragma: no cover


def _score_fn(score: str):
    if score == "lac":
        return lac_score
    if score == "aps":
        return aps_score
    raise ValueError(f"score must be 'lac' or 'aps', got {score!r}")


def _prediction_set(prob_row: List[float], qhat: float, score: str) -> List[int]:
    if score == "lac":
        chosen = [c for c, p in enumerate(prob_row) if p >= 1.0 - qhat]
    else:  # aps: include class if its cumulative sorted mass <= qhat
        order = sorted(range(len(prob_row)), key=lambda c: (-prob_row[c], c))
        chosen = []
        total = 0.0
        for c in order:
            total += prob_row[c]
            if total <= qhat:
                chosen.append(c)
            else:
                break
        chosen.sort()
    if not chosen:
        # Guarantee a non-empty set: fall back to the most probable class.
        chosen = [max(range(len(prob_row)), key=lambda c: (prob_row[c], -c))]
    return chosen


class ConformalClassifier:
    """Split conformal classifier with LAC or APS scores.

    ``score="lac"`` uses ``1 - p_true``; a class enters the prediction set
    when ``p >= 1 - qhat_``. ``score="aps"`` uses the cumulative sorted
    probability up to and including the true class (deterministic variant,
    no randomization); a class enters when its cumulative sorted mass is
    ``<= qhat_``. Either way, an empty set is replaced by the single most
    probable class so prediction sets are never empty.
    """

    def __init__(self, alpha: float = 0.1, score: str = "lac") -> None:
        self.alpha = _validate_alpha(alpha)
        _score_fn(score)  # validate
        self.score = score
        self.qhat_: float | None = None
        self.n_calibration_: int = 0
        self.n_classes_: int = 0

    def calibrate(
        self, prob_rows: Sequence[Sequence[float]], labels: Sequence[int]
    ) -> "ConformalClassifier":
        rows = validate_prob_rows(prob_rows)
        labs = _validate_labels(labels, len(rows), len(rows[0]))
        fn = _score_fn(self.score)
        scores = [fn(row, lab) for row, lab in zip(rows, labs)]
        self.qhat_ = conformal_quantile(scores, self.alpha)
        self.n_calibration_ = len(scores)
        self.n_classes_ = len(rows[0])
        return self

    def predict_sets(
        self, prob_rows: Sequence[Sequence[float]]
    ) -> List[List[int]]:
        if self.qhat_ is None:
            raise RuntimeError("call calibrate() before predict_sets()")
        rows = validate_prob_rows(prob_rows)
        if len(rows[0]) != self.n_classes_:
            raise ValueError(
                f"expected {self.n_classes_} classes, got {len(rows[0])}"
            )
        return [_prediction_set(row, self.qhat_, self.score) for row in rows]


class MondrianConformalClassifier:
    """Class-conditional (Mondrian) conformal classifier.

    A separate quantile ``qhats_[c]`` is calibrated from the examples whose
    true label is ``c``, and class ``c`` enters a prediction set based on
    its own threshold. A class with no calibration examples gets
    ``qhats_[c] = 1.0``, which always includes that class (for LAC the
    threshold ``p >= 0`` always holds; for APS cumulative mass never
    exceeds 1). Empty sets fall back to the most probable class, as in
    :class:`ConformalClassifier`.
    """

    def __init__(self, alpha: float = 0.1, score: str = "lac") -> None:
        self.alpha = _validate_alpha(alpha)
        _score_fn(score)
        self.score = score
        self.qhats_: dict[int, float] = {}
        self.class_counts_: dict[int, int] = {}
        self.n_calibration_: int = 0
        self.n_classes_: int = 0

    def calibrate(
        self, prob_rows: Sequence[Sequence[float]], labels: Sequence[int]
    ) -> "MondrianConformalClassifier":
        rows = validate_prob_rows(prob_rows)
        n_classes = len(rows[0])
        labs = _validate_labels(labels, len(rows), n_classes)
        fn = _score_fn(self.score)
        per_class: dict[int, List[float]] = {c: [] for c in range(n_classes)}
        for row, lab in zip(rows, labs):
            per_class[lab].append(fn(row, lab))
        self.qhats_ = {
            c: (conformal_quantile(s, self.alpha) if s else 1.0)
            for c, s in per_class.items()
        }
        self.class_counts_ = {c: len(s) for c, s in per_class.items()}
        self.n_calibration_ = len(rows)
        self.n_classes_ = n_classes
        return self

    def predict_sets(
        self, prob_rows: Sequence[Sequence[float]]
    ) -> List[List[int]]:
        if not self.qhats_:
            raise RuntimeError("call calibrate() before predict_sets()")
        rows = validate_prob_rows(prob_rows)
        if len(rows[0]) != self.n_classes_:
            raise ValueError(
                f"expected {self.n_classes_} classes, got {len(rows[0])}"
            )
        out: List[List[int]] = []
        for row in rows:
            chosen = []
            for c in range(self.n_classes_):
                if self.score == "lac":
                    if row[c] >= 1.0 - self.qhats_[c]:
                        chosen.append(c)
                else:
                    if aps_score(row, c) <= self.qhats_[c]:
                        chosen.append(c)
            if not chosen:
                chosen = [max(range(len(row)), key=lambda c: (row[c], -c))]
            out.append(chosen)
        return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def interval_coverage(
    y_true: Sequence[float], intervals: Sequence[Interval]
) -> float:
    """Fraction of true values inside their (inclusive) intervals."""
    _validate_paired(y_true, intervals, "y_true", "intervals")
    yt = _as_float_list(y_true, "y_true")
    hits = 0
    for y, (lo, hi) in zip(yt, intervals):
        if lo > hi:
            raise ValueError(f"interval lower bound {lo} exceeds upper {hi}")
        if lo <= y <= hi:
            hits += 1
    return hits / len(yt)


def mean_interval_width(intervals: Sequence[Interval]) -> float:
    if not intervals:
        raise ValueError("intervals must be non-empty")
    widths = []
    for lo, hi in intervals:
        if lo > hi:
            raise ValueError(f"interval lower bound {lo} exceeds upper {hi}")
        widths.append(hi - lo)
    return sum(widths) / len(widths)


def set_coverage(labels: Sequence[int], sets: Sequence[Sequence[int]]) -> float:
    """Fraction of true labels contained in their prediction sets."""
    _validate_paired(labels, sets, "labels", "sets")
    hits = sum(1 for lab, s in zip(labels, sets) if lab in s)
    return hits / len(labels)


def mean_set_size(sets: Sequence[Sequence[int]]) -> float:
    if not sets:
        raise ValueError("sets must be non-empty")
    return sum(len(s) for s in sets) / len(sets)


def singleton_rate(sets: Sequence[Sequence[int]]) -> float:
    """Fraction of prediction sets containing exactly one label."""
    if not sets:
        raise ValueError("sets must be non-empty")
    return sum(1 for s in sets if len(s) == 1) / len(sets)


def empty_rate(sets: Sequence[Sequence[int]]) -> float:
    """Fraction of prediction sets containing no labels."""
    if not sets:
        raise ValueError("sets must be non-empty")
    return sum(1 for s in sets if len(s) == 0) / len(sets)
