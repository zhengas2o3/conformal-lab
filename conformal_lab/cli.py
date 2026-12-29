"""Command-line interface for conformal-lab.

Subcommands: ``demo``, ``quantile``, ``regression``, ``classification``.
All support ``--json``. Exit code 0 on success, 2 on invalid input.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .core import (
    ConformalClassifier,
    MondrianConformalClassifier,
    SplitConformalRegressor,
    conformal_quantile,
    conformal_rank,
    empty_rate,
    interval_coverage,
    mean_interval_width,
    mean_set_size,
    set_coverage,
    singleton_rate,
)
from .synthetic import make_classification, make_regression


def _regression_result(n_cal, n_test, alpha, seed, noise) -> dict:
    data = make_regression(n_cal=n_cal, n_test=n_test, seed=seed, noise=noise)
    model = SplitConformalRegressor(alpha=alpha)
    model.calibrate(data.y_cal, data.pred_cal)
    intervals = model.predict_interval(data.pred_test)
    model.calibrate_normalized(data.y_cal, data.pred_cal, data.sigma_cal)
    norm_intervals = model.predict_interval_normalized(
        data.pred_test, data.sigma_test
    )
    return {
        "alpha": alpha,
        "seed": seed,
        "n_calibration": n_cal,
        "n_test": n_test,
        "noise": noise,
        "qhat": round(model.qhat_, 6),
        "coverage": round(interval_coverage(data.y_test, intervals), 6),
        "mean_width": round(mean_interval_width(intervals), 6),
        "qhat_normalized": round(model.qhat_normalized_, 6),
        "coverage_normalized": round(
            interval_coverage(data.y_test, norm_intervals), 6
        ),
        "mean_width_normalized": round(mean_interval_width(norm_intervals), 6),
    }


def _classification_result(
    n_cal, n_test, n_classes, alpha, seed, score, mondrian, temperature
) -> dict:
    data = make_classification(
        n_cal=n_cal,
        n_test=n_test,
        n_classes=n_classes,
        seed=seed,
        temperature=temperature,
    )
    if mondrian:
        model = MondrianConformalClassifier(alpha=alpha, score=score)
        model.calibrate(data.prob_cal, data.labels_cal)
        qhat = {str(c): round(q, 6) for c, q in sorted(model.qhats_.items())}
    else:
        model = ConformalClassifier(alpha=alpha, score=score)
        model.calibrate(data.prob_cal, data.labels_cal)
        qhat = round(model.qhat_, 6)
    sets = model.predict_sets(data.prob_test)
    return {
        "alpha": alpha,
        "seed": seed,
        "n_calibration": n_cal,
        "n_test": n_test,
        "n_classes": n_classes,
        "score": score,
        "mondrian": mondrian,
        "temperature": temperature,
        "qhat": qhat,
        "coverage": round(set_coverage(data.labels_test, sets), 6),
        "mean_set_size": round(mean_set_size(sets), 6),
        "singleton_rate": round(singleton_rate(sets), 6),
        "empty_rate": round(empty_rate(sets), 6),
    }


def _print_regression(r: dict) -> None:
    print(f"alpha={r['alpha']}  n_cal={r['n_calibration']}  n_test={r['n_test']}")
    print(f"qhat={r['qhat']:.4f}")
    print(f"coverage={r['coverage']:.4f}  mean_width={r['mean_width']:.4f}")
    print(
        f"normalized: qhat={r['qhat_normalized']:.4f}  "
        f"coverage={r['coverage_normalized']:.4f}  "
        f"mean_width={r['mean_width_normalized']:.4f}"
    )


def _print_classification(r: dict) -> None:
    kind = "mondrian " if r["mondrian"] else ""
    print(
        f"alpha={r['alpha']}  score={kind}{r['score']}  "
        f"classes={r['n_classes']}  n_cal={r['n_calibration']}  "
        f"n_test={r['n_test']}"
    )
    print(f"qhat={r['qhat']}")
    print(
        f"coverage={r['coverage']:.4f}  mean_set_size={r['mean_set_size']:.4f}  "
        f"singleton_rate={r['singleton_rate']:.4f}  "
        f"empty_rate={r['empty_rate']:.4f}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="conformal-lab",
        description="Split conformal prediction toolkit (pure Python).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="run regression + classification demo")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("quantile", help="conformal quantile of given scores")
    p.add_argument("--scores", required=True,
                   help='comma-separated scores, e.g. "0.1,0.4,0.9"')
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("regression", help="synthetic conformal regression")
    p.add_argument("--n-cal", type=int, default=500)
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise", type=float, default=1.0)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("classification",
                       help="synthetic conformal classification")
    p.add_argument("--n-cal", type=int, default=500)
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--classes", type=int, default=5)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--score", choices=["lac", "aps"], default="lac")
    p.add_argument("--mondrian", action="store_true")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--json", action="store_true")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            reg = _regression_result(500, 500, args.alpha, args.seed, 1.0)
            clf = _classification_result(
                500, 500, 5, args.alpha, args.seed, "lac", False, 1.0
            )
            if args.json:
                print(json.dumps({"regression": reg, "classification": clf},
                                 indent=2))
            else:
                print("conformal-lab demo (synthetic data, seed=%d)" % args.seed)
                print()
                print("[regression]")
                _print_regression(reg)
                print()
                print("[classification]")
                _print_classification(clf)
        elif args.command == "quantile":
            try:
                scores = [float(s) for s in args.scores.split(",") if s.strip()]
            except ValueError:
                parser.error(f"invalid --scores value: {args.scores!r}")
            qhat = conformal_quantile(scores, args.alpha)
            rank = conformal_rank(len(scores), args.alpha)
            result = {
                "alpha": args.alpha,
                "n": len(scores),
                "rank": rank,
                "qhat": qhat,
            }
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                print(
                    f"n={result['n']}  alpha={args.alpha}  "
                    f"rank={rank}/{result['n']}  qhat={qhat}"
                )
        elif args.command == "regression":
            result = _regression_result(
                args.n_cal, args.n_test, args.alpha, args.seed, args.noise
            )
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                _print_regression(result)
        elif args.command == "classification":
            result = _classification_result(
                args.n_cal, args.n_test, args.classes, args.alpha,
                args.seed, args.score, args.mondrian, args.temperature,
            )
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                _print_classification(result)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
