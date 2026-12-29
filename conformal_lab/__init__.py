"""conformal-lab: split conformal prediction in pure Python."""

from .core import (
    ConformalClassifier,
    MondrianConformalClassifier,
    SplitConformalRegressor,
    aps_score,
    conformal_quantile,
    conformal_rank,
    empty_rate,
    interval_coverage,
    lac_score,
    mean_interval_width,
    mean_set_size,
    set_coverage,
    singleton_rate,
    validate_prob_rows,
)
from .synthetic import (
    ClassificationData,
    RegressionData,
    make_classification,
    make_regression,
)

__version__ = "0.1.0"

__all__ = [
    "ConformalClassifier",
    "MondrianConformalClassifier",
    "SplitConformalRegressor",
    "ClassificationData",
    "RegressionData",
    "aps_score",
    "conformal_quantile",
    "conformal_rank",
    "empty_rate",
    "interval_coverage",
    "lac_score",
    "make_classification",
    "make_regression",
    "mean_interval_width",
    "mean_set_size",
    "set_coverage",
    "singleton_rate",
    "validate_prob_rows",
    "__version__",
]
