import contextlib
import io
import json
import unittest

from conformal_lab import (
    ConformalClassifier,
    MondrianConformalClassifier,
    SplitConformalRegressor,
    aps_score,
    conformal_quantile,
    conformal_rank,
    empty_rate,
    interval_coverage,
    lac_score,
    make_classification,
    make_regression,
    mean_interval_width,
    mean_set_size,
    set_coverage,
    singleton_rate,
)
from conformal_lab.cli import main


class TestQuantile(unittest.TestCase):
    def test_alpha_01_scores_1_to_9(self):
        # rank = ceil(10 * 0.9) = 9 -> 9th smallest of 1..9
        self.assertEqual(conformal_quantile(list(range(1, 10)), 0.1), 9)

    def test_alpha_05_scores_1_to_9(self):
        # rank = ceil(10 * 0.5) = 5
        self.assertEqual(conformal_quantile(list(range(1, 10)), 0.5), 5)

    def test_rank_values(self):
        self.assertEqual(conformal_rank(9, 0.1), 9)
        self.assertEqual(conformal_rank(99, 0.1), 90)  # ceil(100*0.9)
        self.assertEqual(conformal_rank(99, 0.05), 95)  # ceil(100*0.95)

    def test_small_n_rank_capped(self):
        # ceil(4 * 0.9) = 4, capped at n=3 -> maximum score
        self.assertEqual(conformal_quantile([10.0, 20.0, 30.0], 0.1), 30.0)
        self.assertEqual(conformal_rank(3, 0.1), 3)

    def test_large_alpha_gives_minimum(self):
        # ceil(4 * 0.1) = 1 -> smallest score
        self.assertEqual(conformal_quantile([10.0, 20.0, 30.0], 0.9), 10.0)

    def test_unsorted_input(self):
        self.assertEqual(conformal_quantile([9, 1, 5, 3, 7, 2, 8, 4, 6], 0.5), 5)

    def test_single_score(self):
        self.assertEqual(conformal_quantile([2.5], 0.1), 2.5)

    def test_invalid_alpha(self):
        for alpha in (0.0, 1.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                conformal_quantile([1.0, 2.0], alpha)

    def test_empty_scores_raise(self):
        with self.assertRaises(ValueError):
            conformal_quantile([], 0.1)

    def test_non_finite_scores_raise(self):
        with self.assertRaises(ValueError):
            conformal_quantile([1.0, float("inf")], 0.1)
        with self.assertRaises(ValueError):
            conformal_quantile([float("nan")], 0.1)


class TestRegressor(unittest.TestCase):
    def test_known_qhat_and_interval(self):
        # residuals 1..9, alpha=0.1 -> qhat = 9
        model = SplitConformalRegressor(alpha=0.1)
        model.calibrate(list(range(1, 10)), [0] * 9)
        self.assertEqual(model.qhat_, 9)
        self.assertEqual(model.n_calibration_, 9)
        self.assertEqual(model.predict_interval([10.0]), [(1.0, 19.0)])

    def test_alpha_half_interval(self):
        model = SplitConformalRegressor(alpha=0.5)
        model.calibrate(list(range(1, 10)), [0] * 9)
        self.assertEqual(model.qhat_, 5)
        self.assertEqual(model.predict_interval([0.0, 100.0]),
                         [(-5.0, 5.0), (95.0, 105.0)])

    def test_absolute_residuals(self):
        # residuals |y - pred| = 2, 2 -> alpha=0.5, rank=ceil(3*0.5)=2
        model = SplitConformalRegressor(alpha=0.5)
        model.calibrate([3.0, -1.0], [1.0, 1.0])
        self.assertEqual(model.qhat_, 2.0)

    def test_normalized_scales_with_sigma(self):
        # normalized scores 2/1=2, 4/2=2 -> qhat = 2 at alpha=0.5
        model = SplitConformalRegressor(alpha=0.5)
        model.calibrate_normalized([2.0, 4.0], [0.0, 0.0], [1.0, 2.0])
        self.assertEqual(model.qhat_normalized_, 2.0)
        self.assertEqual(
            model.predict_interval_normalized([10.0, 10.0], [0.5, 2.0]),
            [(9.0, 11.0), (6.0, 14.0)],
        )

    def test_predict_before_calibrate_raises(self):
        with self.assertRaises(RuntimeError):
            SplitConformalRegressor().predict_interval([1.0])
        with self.assertRaises(RuntimeError):
            SplitConformalRegressor().predict_interval_normalized([1.0], [1.0])

    def test_mismatched_lengths_raise(self):
        with self.assertRaises(ValueError):
            SplitConformalRegressor().calibrate([1.0, 2.0], [1.0])

    def test_non_positive_sigma_raises(self):
        with self.assertRaises(ValueError):
            SplitConformalRegressor().calibrate_normalized(
                [1.0], [0.0], [0.0]
            )

    def test_invalid_alpha_raises(self):
        with self.assertRaises(ValueError):
            SplitConformalRegressor(alpha=1.0)


class TestClassifierScores(unittest.TestCase):
    def test_lac_score(self):
        self.assertAlmostEqual(lac_score([0.7, 0.3], 0), 0.3)
        self.assertAlmostEqual(lac_score([0.7, 0.3], 1), 0.7)

    def test_aps_score_hand_example(self):
        row = [0.5, 0.3, 0.2]
        self.assertAlmostEqual(aps_score(row, 0), 0.5)
        self.assertAlmostEqual(aps_score(row, 1), 0.8)
        self.assertAlmostEqual(aps_score(row, 2), 1.0)

    def test_aps_score_unsorted_row(self):
        # sorted: 0.6 (class 2), 0.3 (class 0), 0.1 (class 1)
        row = [0.3, 0.1, 0.6]
        self.assertAlmostEqual(aps_score(row, 2), 0.6)
        self.assertAlmostEqual(aps_score(row, 0), 0.9)
        self.assertAlmostEqual(aps_score(row, 1), 1.0)


class TestClassifier(unittest.TestCase):
    def test_lac_known_qhat_and_sets(self):
        # p_true = 0.9, 0.8, ..., 0.1 -> scores 0.1..0.9, alpha=0.1 -> qhat=0.9
        rows = [[p / 10, 1 - p / 10] for p in range(9, 0, -1)]
        clf = ConformalClassifier(alpha=0.1, score="lac")
        clf.calibrate(rows, [0] * 9)
        self.assertAlmostEqual(clf.qhat_, 0.9)
        # threshold p >= 0.1
        self.assertEqual(clf.predict_sets([[0.05, 0.95]]), [[1]])
        self.assertEqual(clf.predict_sets([[0.5, 0.5]]), [[0, 1]])

    def test_lac_empty_set_fallback_argmax(self):
        # perfect calibration -> qhat = 0, threshold p >= 1
        clf = ConformalClassifier(alpha=0.1, score="lac")
        clf.calibrate([[1.0, 0.0]] * 9, [0] * 9)
        self.assertEqual(clf.qhat_, 0.0)
        self.assertEqual(clf.predict_sets([[0.6, 0.4]]), [[0]])
        self.assertEqual(clf.predict_sets([[0.4, 0.6]]), [[1]])

    def test_aps_known_qhat_and_set(self):
        # scores 0.5, 0.8, 1.0; alpha=0.5 -> rank ceil(4*0.5)=2 -> qhat=0.8
        clf = ConformalClassifier(alpha=0.5, score="aps")
        clf.calibrate([[0.5, 0.3, 0.2]] * 3, [0, 1, 2])
        self.assertAlmostEqual(clf.qhat_, 0.8)
        # cumulative masses 0.5, 0.8, 1.0 -> include first two classes
        self.assertEqual(clf.predict_sets([[0.5, 0.3, 0.2]]), [[0, 1]])

    def test_aps_empty_set_fallback_argmax(self):
        # calibration score 0.6 -> qhat=0.6; test row top mass 0.9 > 0.6
        clf = ConformalClassifier(alpha=0.1, score="aps")
        clf.calibrate([[0.6, 0.4]] * 9, [0] * 9)
        self.assertAlmostEqual(clf.qhat_, 0.6)
        self.assertEqual(clf.predict_sets([[0.9, 0.1]]), [[0]])

    def test_invalid_score_raises(self):
        with self.assertRaises(ValueError):
            ConformalClassifier(score="raps")

    def test_predict_before_calibrate_raises(self):
        with self.assertRaises(RuntimeError):
            ConformalClassifier().predict_sets([[0.5, 0.5]])

    def test_negative_probability_raises(self):
        with self.assertRaises(ValueError):
            ConformalClassifier().calibrate([[1.1, -0.1]], [0])

    def test_probabilities_not_summing_to_one_raise(self):
        with self.assertRaises(ValueError):
            ConformalClassifier().calibrate([[0.5, 0.4]], [0])

    def test_probability_sum_within_tolerance_ok(self):
        clf = ConformalClassifier(alpha=0.5)
        clf.calibrate([[0.5004, 0.5004]], [0])  # sums to 1.0008 < 1 + 1e-3
        self.assertIsNotNone(clf.qhat_)

    def test_label_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            ConformalClassifier().calibrate([[0.5, 0.5]], [2])

    def test_mismatched_labels_raise(self):
        with self.assertRaises(ValueError):
            ConformalClassifier().calibrate([[0.5, 0.5]] * 2, [0])

    def test_wrong_class_count_at_predict_raises(self):
        clf = ConformalClassifier(alpha=0.5)
        clf.calibrate([[0.5, 0.5]], [0])
        with self.assertRaises(ValueError):
            clf.predict_sets([[0.4, 0.3, 0.3]])


class TestMondrian(unittest.TestCase):
    def _calibrated(self):
        # class 0 easy (score 0.05), class 1 harder (score 0.4),
        # class 2 never seen in calibration
        rows = [[0.95, 0.03, 0.02]] * 9 + [[0.3, 0.6, 0.1]] * 9
        labels = [0] * 9 + [1] * 9
        clf = MondrianConformalClassifier(alpha=0.1, score="lac")
        clf.calibrate(rows, labels)
        return clf

    def test_per_class_thresholds_differ(self):
        clf = self._calibrated()
        self.assertAlmostEqual(clf.qhats_[0], 0.05)
        self.assertAlmostEqual(clf.qhats_[1], 0.4)
        self.assertEqual(clf.class_counts_, {0: 9, 1: 9, 2: 0})

    def test_missing_class_always_included(self):
        clf = self._calibrated()
        self.assertEqual(clf.qhats_[2], 1.0)
        # class 0 passes its threshold (0.96 >= 0.95), class 2 always in
        self.assertEqual(clf.predict_sets([[0.96, 0.02, 0.02]]), [[0, 2]])

    def test_class_conditional_inclusion(self):
        clf = self._calibrated()
        # p1 = 0.7 >= 1 - 0.4 = 0.6 -> class 1 in; class 2 always in
        self.assertEqual(clf.predict_sets([[0.2, 0.7, 0.1]]), [[1, 2]])
        # p0 = 0.5 < 0.95 and p1 = 0.45 < 0.6 -> only class 2
        self.assertEqual(clf.predict_sets([[0.5, 0.45, 0.05]]), [[2]])

    def test_mondrian_aps(self):
        clf = MondrianConformalClassifier(alpha=0.5, score="aps")
        clf.calibrate([[0.6, 0.4]] * 3 + [[0.4, 0.6]] * 3,
                      [0, 0, 0, 1, 1, 1])
        self.assertAlmostEqual(clf.qhats_[0], 0.6)
        self.assertAlmostEqual(clf.qhats_[1], 0.6)
        self.assertEqual(clf.predict_sets([[0.6, 0.4]]), [[0]])


class TestMetrics(unittest.TestCase):
    def test_interval_coverage_exact(self):
        intervals = [(0.0, 1.0), (0.0, 1.0), (2.0, 3.0), (0.0, 0.5)]
        self.assertEqual(
            interval_coverage([0.5, 1.0, 1.5, 0.25], intervals), 0.75
        )

    def test_mean_interval_width_exact(self):
        self.assertEqual(
            mean_interval_width([(0.0, 2.0), (1.0, 4.0)]), 2.5
        )

    def test_set_metrics_exact(self):
        labels = [0, 1, 2, 1]
        sets = [[0], [1, 2], [0, 1], []]
        self.assertEqual(set_coverage(labels, sets), 0.5)
        self.assertEqual(mean_set_size(sets), 1.25)
        self.assertEqual(singleton_rate(sets), 0.25)
        self.assertEqual(empty_rate(sets), 0.25)

    def test_metrics_empty_raise(self):
        with self.assertRaises(ValueError):
            mean_set_size([])
        with self.assertRaises(ValueError):
            mean_interval_width([])

    def test_inverted_interval_raises(self):
        with self.assertRaises(ValueError):
            interval_coverage([0.5], [(1.0, 0.0)])


class TestSynthetic(unittest.TestCase):
    def test_regression_determinism(self):
        a = make_regression(n_cal=50, n_test=40, seed=7)
        b = make_regression(n_cal=50, n_test=40, seed=7)
        self.assertEqual(a.y_cal, b.y_cal)
        self.assertEqual(a.pred_test, b.pred_test)
        c = make_regression(n_cal=50, n_test=40, seed=8)
        self.assertNotEqual(a.y_cal, c.y_cal)

    def test_regression_shapes_and_sigma(self):
        data = make_regression(n_cal=30, n_test=20, seed=1)
        self.assertEqual(len(data.y_cal), 30)
        self.assertEqual(len(data.y_test), 20)
        self.assertTrue(all(s > 0 for s in data.sigma_cal + data.sigma_test))
        self.assertTrue(all(-3.0 <= x <= 3.0 for x in data.x_cal))

    def test_classification_determinism_and_row_sums(self):
        a = make_classification(n_cal=50, n_test=40, n_classes=4, seed=3)
        b = make_classification(n_cal=50, n_test=40, n_classes=4, seed=3)
        self.assertEqual(a.prob_cal, b.prob_cal)
        self.assertEqual(a.labels_test, b.labels_test)
        for row in a.prob_cal + a.prob_test:
            self.assertEqual(len(row), 4)
            self.assertAlmostEqual(sum(row), 1.0, places=9)
        self.assertTrue(all(0 <= lab < 4 for lab in a.labels_cal))

    def test_lower_temperature_sharper_on_true_class(self):
        sharp = make_classification(n_cal=100, n_test=1, seed=5,
                                    temperature=0.5)
        flat = make_classification(n_cal=100, n_test=1, seed=5,
                                   temperature=2.0)
        mean_sharp = sum(r[l] for r, l in zip(sharp.prob_cal,
                                              sharp.labels_cal)) / 100
        mean_flat = sum(r[l] for r, l in zip(flat.prob_cal,
                                             flat.labels_cal)) / 100
        self.assertGreater(mean_sharp, mean_flat)

    def test_invalid_generator_args_raise(self):
        with self.assertRaises(ValueError):
            make_regression(n_cal=0)
        with self.assertRaises(ValueError):
            make_classification(n_classes=1)
        with self.assertRaises(ValueError):
            make_classification(temperature=0)


class TestEmpiricalCoverage(unittest.TestCase):
    def test_regression_coverage_sanity(self):
        data = make_regression(n_cal=2000, n_test=2000, seed=42)
        model = SplitConformalRegressor(alpha=0.1)
        model.calibrate(data.y_cal, data.pred_cal)
        coverage = interval_coverage(
            data.y_test, model.predict_interval(data.pred_test)
        )
        self.assertGreaterEqual(coverage, 0.85)

    def test_normalized_regression_coverage_sanity(self):
        data = make_regression(n_cal=2000, n_test=2000, seed=42)
        model = SplitConformalRegressor(alpha=0.1)
        model.calibrate_normalized(data.y_cal, data.pred_cal, data.sigma_cal)
        coverage = interval_coverage(
            data.y_test,
            model.predict_interval_normalized(data.pred_test,
                                              data.sigma_test),
        )
        self.assertGreaterEqual(coverage, 0.85)

    def test_classification_coverage_sanity(self):
        for score in ("lac", "aps"):
            data = make_classification(n_cal=2000, n_test=2000, seed=42)
            clf = ConformalClassifier(alpha=0.1, score=score)
            clf.calibrate(data.prob_cal, data.labels_cal)
            sets = clf.predict_sets(data.prob_test)
            self.assertGreaterEqual(set_coverage(data.labels_test, sets),
                                    0.85)
            self.assertEqual(empty_rate(sets), 0.0)


class TestCLI(unittest.TestCase):
    def run_cli(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(argv)
        return code, buf.getvalue()

    def test_demo(self):
        code, out = self.run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("[regression]", out)
        self.assertIn("[classification]", out)
        self.assertIn("coverage=", out)

    def test_demo_deterministic(self):
        _, out1 = self.run_cli(["demo", "--seed", "42"])
        _, out2 = self.run_cli(["demo", "--seed", "42"])
        self.assertEqual(out1, out2)

    def test_quantile(self):
        code, out = self.run_cli(
            ["quantile", "--scores", "1,2,3,4,5,6,7,8,9", "--alpha", "0.1"]
        )
        self.assertEqual(code, 0)
        self.assertIn("rank=9/9", out)
        self.assertIn("qhat=9.0", out)

    def test_quantile_json(self):
        code, out = self.run_cli(
            ["quantile", "--scores", "1,2,3,4,5,6,7,8,9",
             "--alpha", "0.5", "--json"]
        )
        self.assertEqual(code, 0)
        result = json.loads(out)
        self.assertEqual(result["qhat"], 5.0)
        self.assertEqual(result["rank"], 5)
        self.assertEqual(result["n"], 9)

    def test_regression_json(self):
        code, out = self.run_cli(["regression", "--json"])
        self.assertEqual(code, 0)
        result = json.loads(out)
        self.assertEqual(result["n_calibration"], 500)
        self.assertGreaterEqual(result["coverage"], 0.8)
        self.assertGreater(result["mean_width"], 0)

    def test_classification_json_aps_mondrian(self):
        code, out = self.run_cli(
            ["classification", "--score", "aps", "--mondrian", "--json"]
        )
        self.assertEqual(code, 0)
        result = json.loads(out)
        self.assertTrue(result["mondrian"])
        self.assertIsInstance(result["qhat"], dict)
        self.assertEqual(result["empty_rate"], 0.0)

    def test_invalid_alpha_exit_code_2(self):
        with contextlib.redirect_stderr(io.StringIO()):
            code, _ = self.run_cli(["regression", "--alpha", "1.5"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
