"""Seeded synthetic data generators for demos and tests.

All data is synthetic and deterministic given a seed. No real data.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List


@dataclass
class RegressionData:
    x_cal: List[float]
    y_cal: List[float]
    pred_cal: List[float]
    sigma_cal: List[float]
    x_test: List[float]
    y_test: List[float]
    pred_test: List[float]
    sigma_test: List[float]


@dataclass
class ClassificationData:
    prob_cal: List[List[float]]
    labels_cal: List[int]
    prob_test: List[List[float]]
    labels_test: List[int]


def _mean_fn(x: float) -> float:
    return math.sin(2.0 * x) + 0.5 * x


def _sigma_fn(x: float, noise: float) -> float:
    # Heteroscedastic: noise grows away from the centre.
    return noise * (0.2 + 0.3 * abs(x) / 3.0)


def make_regression(
    n_cal: int = 500,
    n_test: int = 500,
    seed: int = 42,
    noise: float = 1.0,
) -> RegressionData:
    """Heteroscedastic regression data with a slightly biased model.

    ``x`` is uniform on [-3, 3], the mean function is ``sin(2x) + 0.5x``,
    observation noise scales with ``|x|``, and the model prediction is the
    mean function plus a small smooth bias. ``sigma`` is the true noise
    scale, usable for normalized conformal intervals.
    """
    if n_cal < 1 or n_test < 1:
        raise ValueError("n_cal and n_test must be positive")
    if noise <= 0:
        raise ValueError("noise must be positive")
    rng = random.Random(seed)

    def gen(n: int):
        xs, ys, preds, sigmas = [], [], [], []
        for _ in range(n):
            x = rng.uniform(-3.0, 3.0)
            sigma = _sigma_fn(x, noise)
            y = _mean_fn(x) + rng.gauss(0.0, sigma)
            pred = _mean_fn(x) + 0.1 * math.cos(3.0 * x)
            xs.append(x)
            ys.append(y)
            preds.append(pred)
            sigmas.append(sigma)
        return xs, ys, preds, sigmas

    x_cal, y_cal, pred_cal, sigma_cal = gen(n_cal)
    x_test, y_test, pred_test, sigma_test = gen(n_test)
    return RegressionData(
        x_cal, y_cal, pred_cal, sigma_cal,
        x_test, y_test, pred_test, sigma_test,
    )


def make_classification(
    n_cal: int = 500,
    n_test: int = 500,
    n_classes: int = 5,
    seed: int = 42,
    temperature: float = 1.0,
) -> ClassificationData:
    """Synthetic classifier probabilities.

    True labels are uniform over classes. Class weights are drawn from a
    Gamma(1, 1) distribution (Dirichlet-style), the true class weight is
    multiplied by ``exp(1 / temperature)``, and weights are normalized.
    Lower temperature makes the classifier sharper and more accurate;
    higher temperature makes the task harder.
    """
    if n_cal < 1 or n_test < 1:
        raise ValueError("n_cal and n_test must be positive")
    if n_classes < 2:
        raise ValueError("n_classes must be at least 2")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    rng = random.Random(seed)
    boost = math.exp(1.0 / temperature)

    def gen(n: int):
        probs: List[List[float]] = []
        labels: List[int] = []
        for _ in range(n):
            label = rng.randrange(n_classes)
            weights = [rng.gammavariate(1.0, 1.0) for _ in range(n_classes)]
            weights[label] *= boost
            total = sum(weights)
            probs.append([w / total for w in weights])
            labels.append(label)
        return probs, labels

    prob_cal, labels_cal = gen(n_cal)
    prob_test, labels_test = gen(n_test)
    return ClassificationData(prob_cal, labels_cal, prob_test, labels_test)
