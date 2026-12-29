# conformal-lab

![Python](https://img.shields.io/badge/python-%3E%3D3.10-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Zero dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen)

Split conformal prediction in pure Python — distribution-free prediction
intervals and prediction sets with finite-sample coverage guarantees, built
only on the standard library.

Conformal prediction wraps any existing model: calibrate on a held-out set,
take the finite-sample corrected quantile of the nonconformity scores, and
you get intervals (regression) or label sets (classification) that contain
the truth at least `1 - alpha` of the time, without distributional
assumptions. `conformal-lab` implements the core building blocks in a small,
readable, dependency-free package, with seeded synthetic data generators so
every example is reproducible.

## Features

- **Finite-sample corrected quantile** — rank `ceil((n + 1) * (1 - alpha))`,
  capped at `n`, exactly as in the split conformal literature.
- **Conformal regression** — absolute-residual intervals, plus a
  sigma-normalized variant whose width adapts to heteroscedastic noise.
- **Conformal classification** — LAC score (`1 - p_true`) and deterministic
  APS score (cumulative sorted probability up to the true class, no
  randomization). Prediction sets are guaranteed non-empty via an argmax
  fallback.
- **Mondrian (class-conditional) calibration** — a separate quantile per
  class; classes unseen during calibration are always included.
- **Metrics** — interval/set coverage, mean interval width, mean set size,
  singleton rate, empty rate.
- **Seeded synthetic generators** — heteroscedastic regression data and
  Dirichlet-style classifier probabilities, deterministic given a seed.
- **CLI** — `demo`, `quantile`, `regression`, and `classification`
  subcommands, all with `--json` output.
- **Zero dependencies** — Python 3.10+ standard library only.

## Installation

```bash
git clone https://github.com/zhengas2o3/conformal-lab.git
cd conformal-lab
pip install .
```

Or just run it in place — there is nothing to install:

```bash
python3 -m conformal_lab demo
```

## Quickstart

### Command line

```bash
$ python3 -m conformal_lab demo
conformal-lab demo (synthetic data, seed=42)

[regression]
alpha=0.1  n_cal=500  n_test=500
qhat=0.6140
coverage=0.8980  mean_width=1.2280
normalized: qhat=1.7399  coverage=0.9060  mean_width=1.1938

[classification]
alpha=0.1  score=lac  classes=5  n_cal=500  n_test=500
qhat=0.921902
coverage=0.8900  mean_set_size=3.4880  singleton_rate=0.0100  empty_rate=0.0000
```

At `alpha=0.1` the target coverage is 90%; both tasks land close to it on
500 held-out synthetic points, and the sigma-normalized intervals are
slightly narrower at similar coverage.

Other subcommands:

```bash
python3 -m conformal_lab quantile --scores "0.1,0.4,0.2,0.9,0.3" --alpha 0.2
python3 -m conformal_lab regression --n-cal 1000 --n-test 1000 --alpha 0.05 --json
python3 -m conformal_lab classification --score aps --mondrian --classes 10
```

### Library

```python
from conformal_lab import (
    SplitConformalRegressor,
    ConformalClassifier,
    interval_coverage,
    make_regression,
    make_classification,
    set_coverage,
)

# Regression: calibrate absolute residuals, predict intervals
data = make_regression(n_cal=500, n_test=500, seed=42)
model = SplitConformalRegressor(alpha=0.1)
model.calibrate(data.y_cal, data.pred_cal)
intervals = model.predict_interval(data.pred_test)
print(model.qhat_, interval_coverage(data.y_test, intervals))

# Sigma-normalized variant: width adapts to per-point scale estimates
model.calibrate_normalized(data.y_cal, data.pred_cal, data.sigma_cal)
intervals = model.predict_interval_normalized(data.pred_test, data.sigma_test)

# Classification: LAC or APS prediction sets
clf_data = make_classification(n_cal=500, n_test=500, n_classes=5, seed=42)
clf = ConformalClassifier(alpha=0.1, score="aps")
clf.calibrate(clf_data.prob_cal, clf_data.labels_cal)
sets = clf.predict_sets(clf_data.prob_test)
print(set_coverage(clf_data.labels_test, sets))
```

Probability rows are validated leniently: entries must lie in `[0, 1]` and
each row must sum to 1 within an absolute tolerance of `1e-3`.

## Project structure

```
conformal-lab/
├── conformal_lab/
│   ├── __init__.py      # public API exports
│   ├── __main__.py      # python -m conformal_lab
│   ├── core.py          # quantile, regressor, classifiers, metrics
│   ├── synthetic.py     # seeded synthetic data generators
│   └── cli.py           # argparse CLI (demo/quantile/regression/classification)
├── tests/
│   └── test_conformal.py
├── pyproject.toml
├── LICENSE
└── README.md
```

## Running tests

```bash
python3 -m unittest discover -s tests
```

## Roadmap

- [ ] Conformalized quantile regression (CQR) scores
- [ ] Jackknife+ / cross-conformal calibration
- [ ] Randomized APS and RAPS scores
- [ ] Coverage diagnostics by subgroup and predicted width
- [ ] CSV input for calibration/test files in the CLI

## License

MIT — see [LICENSE](LICENSE).
