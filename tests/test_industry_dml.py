"""Public synthetic tests for industry cross-fitting and fold-local model selection."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from market import dml, nuisance
from market.experiments import Results, compare_dml
from market.inference import InsufficientData


class IndustryFitTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        self.x = rng.normal(size=(150, 5))
        self.d = np.arange(150) % 2
        self.y = 1.25 * self.d + self.x[:, 1] + rng.normal(size=150)
        self.groups = np.repeat(np.arange(15), 10)
        self.cfg = dml.Settings(seed=321, trees=3)

    def test_matches_independent_group_predictions_and_cluster_sandwich(self):
        kfold = GroupKFold(n_splits=5, shuffle=True, random_state=self.cfg.seed)
        splits = list(kfold.split(self.x, groups=self.groups))
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10))
        logistic = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        yh = cross_val_predict(ridge, self.x, self.y, cv=splits)
        ph = cross_val_predict(logistic, self.x, self.d, cv=splits, method="predict_proba")[:, 1]
        fit = dml.fit(self.x, self.y, self.d, True, dml.RIDGE, self.cfg, clusters=self.groups)
        np.testing.assert_allclose(fit.u, self.y - yh)
        np.testing.assert_allclose(fit.v, self.d - ph)
        expected = sm.OLS(self.y - yh, self.d - ph).fit(
            cov_type="cluster", cov_kwds={"groups": self.groups, "use_correction": True}, use_t=True
        )
        actual = fit.estimate()
        np.testing.assert_allclose([actual.value, actual.se], [expected.params[0], expected.bse[0]])
        np.testing.assert_allclose([actual.low, actual.high], expected.conf_int()[0])

    def test_group_refit_runs_for_both_kinds_of_exposure(self):
        for name, target in [("业务阶段", self.d), ("BGE语义强度", self.x[:, 2] + self.d)]:
            for learner in dml.LEARNERS:
                result = Results()
                with patch("market.dml.fit", wraps=dml.fit) as spy:
                    compare_dml(
                        result,
                        {"研究": name, "口径": "主窗口"},
                        self.y,
                        target,
                        pd.DataFrame(self.x),
                        self.cfg,
                        learner,
                        self.groups,
                    )
                self.assertEqual(spy.call_count, 2)
                self.assertIsNone(spy.call_args_list[0].kwargs["clusters"])
                np.testing.assert_array_equal(spy.call_args_list[1].kwargs["clusters"], self.groups)
                self.assertEqual([row["口径"] for row in result.models], ["主窗口", "行业整折聚类"])
                self.assertNotEqual(result.models[0]["估计值"], result.models[1]["估计值"])
                self.assertEqual(len(result.diagnostics), 2)

    def test_invalid_clusters_do_not_fall_back_to_individual_splits(self):
        for groups in [
            self.groups % 9,
            np.full(len(self.groups), " "),
            np.full(len(self.groups), np.nan),
        ]:
            with self.assertRaises(InsufficientData):
                dml.folds(self.d, True, self.cfg, clusters=groups)
        with self.assertRaisesRegex(ValueError, "长度"):
            dml.folds(self.d, True, self.cfg, clusters=self.groups[:-1])
        result = Results()
        compare_dml(
            result,
            {"研究": "业务阶段", "口径": "主窗口"},
            self.y,
            self.d,
            pd.DataFrame(self.x),
            self.cfg,
            dml.RIDGE,
            self.groups % 7,
        )
        self.assertEqual([m["口径"] for m in result.models], ["主窗口"])
        self.assertEqual(result.limits[0]["口径"], "行业整折聚类")

    def test_inner_selection_never_observes_outer_targets(self):
        folds = dml.folds(self.d, True, self.cfg, clusters=self.groups)
        held = folds[0][1]
        frame = pd.DataFrame(self.x, columns=list("abcde"))
        fitted, log = nuisance.cross_fit(frame, self.y, self.d, self.groups, folds, self.cfg)
        y, d = self.y.copy(), self.d.copy()
        y[held] += 20
        d[held] = 1 - d[held]
        altered, records = nuisance.cross_fit(frame, y, d, self.groups, folds, self.cfg)
        self.assertEqual(log[:4], records[:4])
        for method in (nuisance.SPARSE, nuisance.ADAPTIVE):
            np.testing.assert_allclose(fitted[method][:, held], altered[method][:, held])
        for train, test in folds:
            self.assertFalse(set(self.groups[train]) & set(self.groups[test]))
            for i, j in dml.industry_folds(self.groups[train], 3, self.cfg.seed):
                self.assertFalse(set(self.groups[train[i]]) & set(self.groups[train[j]]))

    def test_block_selection_refits_only_on_training_industries(self):
        folds = dml.folds(self.d, True, self.cfg, clusters=self.groups)
        train, test = folds[0]
        frames = {"original": pd.DataFrame(self.x[:, :1]), "extended": pd.DataFrame(self.x)}
        predictions, log = nuisance.cross_fit_blocks(
            frames, self.y, self.d, self.groups, folds, self.cfg
        )
        inner = dml.industry_folds(self.groups[train], 3, self.cfg.seed + 1)
        for j, target in enumerate((self.y, self.d)):
            losses = {}
            for key, frame in frames.items():
                model = dml.learner(dml.RIDGE, bool(j), self.cfg)
                method = "predict_proba" if j else "predict"
                fitted = cross_val_predict(
                    model, frame.iloc[train], target[train], cv=inner, method=method
                )
                losses[key] = np.mean((target[train] - (fitted[:, 1] if j else fitted)) ** 2)
            winner = min(losses, key=losses.get)
            self.assertEqual(log[j]["控制项"], winner)
            self.assertAlmostEqual(log[j]["内层均方误差"], losses[winner])
            model.fit(frames[winner].iloc[train], target[train])
            expected = getattr(model, method)(frames[winner].iloc[test])
            np.testing.assert_allclose(predictions[j, test], expected[:, 1] if j else expected)

    def test_unequal_inner_folds_weight_companies_by_count(self):
        groups = np.repeat(np.arange(6), [2, 4, 6, 8, 10, 120])
        split = dml.industry_folds(groups, 3, 2)
        winners, losses = nuisance.select(self.x, self.y, split, "收益", self.cfg)
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10))
        predicted = cross_val_predict(ridge, self.x, self.y, cv=split)
        self.assertAlmostEqual(
            losses[nuisance.Candidate("L2", 10)], np.mean((self.y - predicted) ** 2)
        )
        self.assertEqual(winners[nuisance.SPARSE].family, "L1")
        self.assertEqual(losses[winners[nuisance.ADAPTIVE]], min(losses.values()))

    def test_reject_crossed_industries_and_invalid_probabilities(self):
        splits = dml.folds(self.d, True, self.cfg)
        with self.assertRaisesRegex(ValueError, "重叠"):
            nuisance.cross_fit(pd.DataFrame(self.x), self.y, self.d, self.groups, splits, self.cfg)
        with self.assertRaisesRegex(ValueError, "越界"):
            dml.from_predictions(self.x, self.y, self.d, self.y, self.d + 0.1, True, 5)
